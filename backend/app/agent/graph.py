"""Single-turn, internal agent. No checkpointer, tools supplied by a model or HTTP route."""

import asyncio
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from ..config import load_currency_settings
from ..language import Language, inferred_language
from ..schemas import ExpiryResult, RoutingMetadata
from ..services import currency, detection, expiry, ocr
from ..services.document_understanding import classify_reading_mode
from ..services.hybrid_visual import evaluate_contextual_scene
from ..services.product_ocr import requested_product_section
from ..services.query_intents import plan_route
from ..services.targeted_ocr import TargetedReadingOutcome, read_targeted_label, should_enhance_reading
from ..services.visual_memory import VisualMemory
from ..services.visual_query import classify_visual_query, is_safety_critical_refusal
from ..services.vlm_provider import load_vlm_provider
from .config import AgentSettings
from .execution_models import (
    CurrencyObservation, DetectionObservation, ExecutionResult, ExpiryObservation, OCRObservation, StepExecution,
)
from .executor import ExecutionEngine
from .image_context import TrustedImageContext
from .planner import plan_request
from .providers.base import PlannerProvider, validate_proposal
from .responses import Evidence, Quality, Response, Status, aggregate, compose
from .schemas import AgentPlan, ClarificationCode, Goal, PlannerContext, PlanResult, PlanStep
from .tools import vision as vision_tools
from .tools.registry import EXECUTABLE_TOOLS
from .workers import WorkerPool

TURN_SECONDS = 25.0


def loaded_models() -> dict[str, bool]:
    """Advisory cache snapshot only. No model loading or worker health probe."""
    return {"ocr_reader": ocr.is_loaded(), "yolo": detection.is_loaded()}


@dataclass(frozen=True, repr=False)
class Turn:
    request: PlannerContext
    image: TrustedImageContext | None
    settings: AgentSettings
    provider: PlannerProvider | None
    deadline: float
    route: RoutingMetadata
    # The graph can be interrupted between nodes. Keep completed steps locally
    # for the terminal metadata even if LangGraph discards the node's return.
    progress: list[StepExecution]
    saved: tuple[StepExecution, ...]
    workers: WorkerPool | None = None
    conversation_history: tuple[tuple[str, str], ...] = ()
    visual_memory: VisualMemory | None = None


class State(TypedDict, total=False):
    language: Language
    quality: tuple[Quality, ...]
    clipped: bool
    local: bool
    proposal: PlanResult
    plan: AgentPlan
    goal: Goal
    execution: ExecutionResult
    evidence: tuple[Evidence, ...]
    status: Status
    clarification: ClarificationCode
    error: str
    response: Response
    context_image: object


async def _validate(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    if not turn.settings.enabled:
        return {"status": "unavailable", "error": "agent_disabled"}
    return {}


async def _evaluate(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    request = turn.request
    decision = turn.route
    update: State = {}
    if decision.selected_service == "currency":
        if not load_currency_settings().enabled:
            return {**update, "status": "unsupported", "goal": "recognize_currency", "error": "tool_unavailable"}
        if not turn.image:
            return {**update, "status": "image_required", "goal": "recognize_currency", "clarification": "missing_image"}
    if decision.intent == "unsupported" or is_safety_critical_refusal(request.query):
        return {**update, "status": "unsupported", "clarification": "unsupported_request"}
    if request.mode == "auto" and not request.query.strip():
        return {**update, "status": "clarification_required", "clarification": "missing_query"}
    if turn.image:
        image = turn.image.acquire_image()
        try:
            codes = tuple(w.code for w in image.quality.warnings)
            mb = image.quality.mean_brightness
            lv = image.quality.laplacian_variance
            # Intercept pitch-dark / covered-lens and clipped-white / severely overexposed
            # featureless frames (accounting for IEEE-754 float precision and JPEG compression)
            # without blocking useful white documents, white objects, or moderately dim scenes.
            clipped = bool(
                codes
                and (
                    (lv <= 1.0 and (mb <= 10.0 or mb >= 248.0))
                    or (lv < 8.0 and mb >= 250.0)
                )
            )
            # Prefer reporting blur on genuinely blurry non-clipped photos (L3.1 q04), while keeping solid-white clipped as too_bright.
            update["quality"] = tuple(sorted(codes, key=lambda c: c == "blurry" if clipped else c != "blurry"))
            update["clipped"] = clipped
            q_cat = classify_visual_query(request.query).category
            # Never pass image to VLM for explicit currency queries; classifier abstention must stand.
            if decision.selected_service != "currency" and (
                load_vlm_provider().enabled
                or decision.selected_service in {"ocr", "expiry"}
                or q_cat in {
                    "held_object", "referenced_object", "color_appearance",
                    "counting", "spatial_relation",
                    "general_visual_qa", "temporal_comparison", "object_location",
                    "ocr_text", "product_identification",
                }
            ):
                update["context_image"] = image.original.copy()
        finally:
            turn.image.release_image()
    elif turn.saved:
        update["quality"] = tuple(w.code for w in turn.saved[0].observation.quality.warnings)
    return update


async def _strategy(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    return {
        "local": (
            turn.settings.provider == "deterministic"
            or turn.request.mode != "auto"
            or turn.route.selected_service == "currency"
        )
    }


async def _plan(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    if turn.route.selected_service == "currency" and load_currency_settings().enabled:
        plan = AgentPlan(
            goal="recognize_currency",
            action="execute",
            steps=(PlanStep(id="s1", tool="recognize_currency"),),
        )
        return {"proposal": PlanResult(status="ok", provider="deterministic", plan=plan)}
    settings = turn.settings.model_copy(update={"provider": "deterministic"}) if state["local"] else turn.settings
    proposal = await plan_request(turn.request, settings, allowed_tools=EXECUTABLE_TOOLS,
                                  provider=turn.provider, deadline=turn.deadline, paired_requests=True,
                                  rule_version="a22")
    return {"proposal": proposal}


async def _authorize(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    result = state["proposal"]
    if result.status != "ok" or result.plan is None:
        status = {"timeout": "timeout", "invalid_output": "error"}.get(result.status, "unavailable")
        return {"status": status, "error": result.error_code}
    if (
        result.provider == "deterministic"
        and result.plan.goal == "recognize_currency"
        and result.plan.action == "execute"
        and len(result.plan.steps) == 1
        and result.plan.steps[0].tool == "recognize_currency"
        and load_currency_settings().enabled
    ):
        if state.get("clipped"):
            return {"status": "recapture_required", "goal": result.plan.goal}
        return {"plan": result.plan, "goal": result.plan.goal}
    checked = validate_proposal(result.plan.model_dump_json(warnings=False), turn.request, EXECUTABLE_TOOLS,
                                provider=result.provider, max_steps=turn.settings.max_plan_steps)
    plan = checked.plan
    if plan is None:
        return {"status": "error", "error": checked.error_code}
    if plan.action != "execute":
        return {"status": {"clarify": "clarification_required", "request_image": "image_required",
                           "unsupported": "unsupported"}[plan.action],
                "goal": plan.goal, "clarification": plan.clarification_code}
    # Only intercept completely featureless, clipped frames. A blur warning alone
    # must never prevent reading a useful sign or detecting an object.
    if state.get("clipped"):
        return {"status": "recapture_required", "goal": plan.goal}
    return {"plan": plan, "goal": plan.goal}


async def _execute(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    plan = state["plan"]
    if plan.goal == "recognize_currency" and load_currency_settings().enabled:
        step_started = monotonic()
        step = plan.steps[0]
        if turn.image is None:
            outcome_res = ExecutionResult(
                status="image_required",
                error_code="image_required",
                processing_time_ms=(monotonic() - step_started) * 1000,
            )
            return {"execution": outcome_res}
        def _run_currency():
            prep = turn.image.acquire_image()
            try:
                return vision_tools.invoke(vision_tools.recognize_currency, prep, step.arguments, None)
            finally:
                turn.image.release_image()
        try:
            remaining = max(0.05, min(5.0, turn.deadline - monotonic()))
            async with asyncio.timeout(remaining):
                outcome = await asyncio.to_thread(_run_currency)
        except TimeoutError:
            from .execution_models import ToolOutcome
            outcome = ToolOutcome(status="timeout", error_code="tool_timeout")
        except asyncio.CancelledError:
            from .execution_models import ToolOutcome
            outcome = ToolOutcome(status="cancelled", error_code="cancelled")
        finally:
            turn.image.close()
        step_exec = StepExecution(
            step_id=step.id,
            tool=step.tool,
            status=outcome.status,
            observation=outcome.observation,
            error_code=outcome.error_code,
            processing_time_ms=(monotonic() - step_started) * 1000,
        )
        turn.progress.append(step_exec)
        exec_status = outcome.status if outcome.status in {"ok", "no_result", "clarification_required", "unavailable", "timeout", "cancelled", "error"} else "error"
        return {
            "execution": ExecutionResult(
                status=exec_status,
                steps=(step_exec,),
                error_code=outcome.error_code,
                processing_time_ms=step_exec.processing_time_ms,
            )
        }
    engine = ExecutionEngine(turn.settings, workers=turn.workers) if turn.workers is not None else ExecutionEngine(turn.settings)
    execution = await engine._execute_claimed(
        plan, turn.image, deadline=turn.deadline, on_step=turn.progress.append, saved=turn.saved)
    return {"execution": execution}


async def _aggregate(state: State, runtime: Runtime[Turn]):
    result = state["execution"]
    status = {"ok": "completed", "partial_success": "partial"}.get(result.status, result.status)
    if result.error_code == "cancelled":
        status = "cancelled"
    # OCR is only an intermediate step when the user asked solely for expiry.
    elif state["goal"] == "check_expiry" and result.steps and result.steps[-1].status != "dependency_failed":
        last = result.steps[-1]
        if last.status != "ok":
            status = last.status
    return {"evidence": aggregate(result.steps), "status": status, "error": result.error_code}


async def _compose(state: State, runtime: Runtime[Turn]):
    turn = runtime.context
    proposal = state.get("proposal")
    evidence = state.get("evidence", ())
    contextual = None
    targeted_reading: TargetedReadingOutcome | None = None
    det_obs = next(
        (item.step.observation for item in evidence if isinstance(item.step.observation, DetectionObservation)),
        None,
    )
    ocr_obs = next(
        (item.step.observation for item in evidence if isinstance(item.step.observation, OCRObservation)),
        None,
    )
    exp_idx = next(
        (idx for idx, item in enumerate(evidence) if isinstance(item.step.observation, ExpiryObservation)),
        None,
    )
    compose_status = state["status"]
    pil_img = state.get("context_image")
    try:
        # Phase A41: Integrate bounded rotated/enhanced expiry OCR fallback into LangGraph's
        # check_expiry path whenever single-pass OCR returns `not_found`, preserving all date safety guards.
        if (
            exp_idx is not None
            and pil_img is not None
            and state.get("goal") in {"check_expiry", "read_text_and_check_expiry"}
        ):
            exp_item = evidence[exp_idx]
            exp_obs = exp_item.step.observation
            if isinstance(exp_obs, ExpiryObservation) and exp_obs.data.status == "not_found":
                fb_deadline = min(turn.deadline - 0.3, monotonic() + 3.5)
                recovered = await asyncio.to_thread(
                    expiry.analyze_multipass_fallback,
                    pil_img,
                    exp_obs.quality,
                    languages=turn.request.ocr_languages,
                    deadline=fb_deadline,
                )
                if recovered is not None and recovered.status == "ok" and isinstance(recovered.result, dict):
                    rec_data = ExpiryResult.model_validate(recovered.result)
                    if rec_data.status != "not_found":
                        new_step_status = (
                            "clarification_required" if rec_data.status in {"unknown", "ambiguous"} else "ok"
                        )
                        new_obs = ExpiryObservation(
                            data=rec_data,
                            confidence=recovered.confidence,
                            warnings=tuple(recovered.warnings),
                            quality=exp_obs.quality,
                        )
                        new_step = exp_item.step.model_copy(update={"status": new_step_status, "observation": new_obs})
                        new_steps = tuple(
                            new_step if i == exp_idx else item.step
                            for i, item in enumerate(evidence)
                        )
                        evidence = aggregate(new_steps)
                        if compose_status in {"no_result", "recapture_required"}:
                            compose_status = "completed" if new_step_status == "ok" else "clarification_required"
        if det_obs is not None and turn.request.query.strip():
            prev_objects = []
            for saved_step in turn.saved:
                if isinstance(saved_step.observation, DetectionObservation):
                    prev_objects.extend(saved_step.observation.data.objects)
            vlm_budget = max(1.5, min(20.0, turn.deadline - monotonic() - 0.5))
            contextual = await asyncio.to_thread(
                evaluate_contextual_scene,
                turn.request.query,
                det_obs.data,
                state["language"],
                image=pil_img,
                previous_objects=prev_objects,
                conversation_history=turn.conversation_history,
                visual_memory=turn.visual_memory,
                ocr_text=ocr_obs.data.text if ocr_obs is not None else None,
                quality_notes=state.get("quality", ()),
                mirrored=turn.request.mirrored,
                vlm_timeout_seconds=vlm_budget,
            )
        elif (
            ocr_obs is not None
            and state.get("goal") == "read_text"
            and pil_img is not None
            and turn.request.query.strip()
            and (
                load_vlm_provider().enabled
                or requested_product_section(turn.request.query) is not None
                or classify_reading_mode(turn.request.query) != "read_all"
            )
        ):
            base_text = ocr_obs.data.text or ""
            confs = [r.confidence for r in ocr_obs.data.regions] or [0.0]
            avg_conf = sum(confs) / len(confs)
            if should_enhance_reading(turn.request.query, base_text, avg_conf):
                vlm_budget = max(1.5, min(18.0, turn.deadline - monotonic() - 0.5))
                ocr_langs = turn.request.ocr_languages or ("en",)
                prev_dets = []
                for saved_step in turn.saved:
                    if isinstance(saved_step.observation, DetectionObservation):
                        prev_dets.extend(saved_step.observation.data.objects)
                targeted_reading = await asyncio.to_thread(
                    read_targeted_label,
                    pil_img,
                    turn.request.query,
                    state["language"],
                    base_ocr_text=base_text,
                    ocr_confidence=avg_conf,
                    ocr_languages=ocr_langs,
                    detections=prev_dets or None,
                    quality_notes=state.get("quality", ()),
                    conversation_history=turn.conversation_history,
                    mirrored=turn.request.mirrored,
                    vlm_timeout_seconds=vlm_budget,
                )
    finally:
        if pil_img is not None:
            try:
                pil_img.close()
            except Exception:
                pass
    response = compose(state["language"], compose_status, goal=state.get("goal"),
                       error=state.get("error"), quality=state.get("quality", ()),
                       evidence=evidence, clarification=state.get("clarification"),
                       contextual=contextual, targeted_reading=targeted_reading)
    if proposal:
        response = response.model_copy(update={"planner": proposal.provider,
                                               "fallback_reason": proposal.fallback_error_code})
    return {"response": response}


def _build():
    builder = StateGraph(State, context_schema=Turn)
    stages = (("validate", _validate), ("evaluate", _evaluate), ("strategy", _strategy),
              ("plan_request", _plan), ("authorize", _authorize), ("execute", _execute),
              ("aggregate", _aggregate), ("compose", _compose))
    builder.add_edge(START, "validate")
    for index, (name, node) in enumerate(stages):
        builder.add_node(name, node)
        if name == "compose":
            builder.add_edge(name, END)
        else:
            following = stages[index + 1][0]
            if name in {"validate", "evaluate", "authorize"}:
                builder.add_conditional_edges(name, _route, {"stop": "compose", "continue": following})
            else:
                builder.add_edge(name, following)
    return builder.compile()


def _route(state: State):
    return "stop" if "status" in state else "continue"


_GRAPH = _build()


async def run_agent(request: PlannerContext, image: TrustedImageContext | None = None, *,
                    settings: AgentSettings | None = None, provider: PlannerProvider | None = None,
                    deadline: float | None = None, workers: WorkerPool | None = None) -> Response:
    """Consume a trusted image once. Only trusted application code supplies settings and adapters."""
    return await _run_agent(request, image, settings=settings, provider=provider,
                            deadline=deadline, workers=workers)


async def _run_agent(request: PlannerContext, image: TrustedImageContext | None, *,
                     settings: AgentSettings | None, deadline: float | None,
                     provider: PlannerProvider | None = None, saved: tuple[StepExecution, ...] = (),
                     workers: WorkerPool | None = None,
                     conversation_history: tuple[tuple[str, str], ...] = (),
                     visual_memory: VisualMemory | None = None) -> Response:
    """Only the authorized session boundary supplies previously validated evidence."""
    started = monotonic()
    end = started + TURN_SECONDS
    owned = None
    language = "en"
    progress: list[StepExecution] = []

    def finish(response):
        return response.model_copy(update={"processing_time_ms": (monotonic() - started) * 1000})

    def fail(status, code):
        return finish(compose(language, status, error=code, evidence=aggregate(tuple(progress))))

    try:
        if image is not None:
            if not isinstance(image, TrustedImageContext):
                return fail("error", "invalid_image")
            if not image.claim():
                return fail("error", "context_consumed")
            owned = image
        if not isinstance(request, PlannerContext):
            return fail("error", "invalid_request")
        # Revalidate even constructed models. The approval and key are excluded
        # from dumps, so carry them only in the private invocation context.
        request = PlannerContext.model_validate({**request.model_dump(warnings=False),
                                                 "image_available": owned is not None or bool(saved),
                                                 "approved_cloud_query": request.approved_cloud_query})
        route = plan_route(request.mode, request.query, rule_version="a22")
        language = request.language or inferred_language(route.language)
        if settings is None:
            settings = AgentSettings()
        settings = AgentSettings.model_validate({**settings.model_dump(warnings=False), "api_key": settings.api_key})
        if deadline is not None:
            if not isfinite(deadline):
                return fail("error", "invalid_deadline")
            end = min(end, deadline)
        remaining = end - monotonic()
        if remaining <= 0:
            return fail("timeout", "turn_timeout")
        turn = Turn(request, owned, settings, provider, end, route, progress, saved, workers, conversation_history, visual_memory)
        with tracing_context(enabled=False):
            async with asyncio.timeout(remaining):
                output = await _GRAPH.ainvoke({"language": language}, context=turn,
                                              config={"callbacks": [], "recursion_limit": 12})
        if monotonic() >= end:
            return fail("timeout", "turn_timeout")
        return finish(output["response"])
    except TimeoutError:
        return fail("timeout", "turn_timeout")
    except asyncio.CancelledError:
        return fail("cancelled", "cancelled")
    except Exception:
        return fail("error", "agent_error")
    finally:
        if owned is not None:
            owned.close()
