"""Internal bounded executor for validated proposals; no graph or public route."""

import asyncio
from collections.abc import Callable
from math import isfinite
from time import monotonic

from pydantic import ValidationError

from .config import AgentSettings
from .execution_models import (
    COMPLETED_STATUSES, DependencyOutcome, ExecutionLimits, ExecutionResult,
    OCRObservation, StepExecution, ToolOutcome,
)
from .image_context import TrustedImageContext
from .schemas import GOAL_TO_TOOLS, AgentPlan, ToolIdentifier
from .tools.registry import get_tool
from .workers import SHARED_WORKERS, WorkerPool


class ExecutionEngine:
    def __init__(
        self, settings: AgentSettings, *, limits: ExecutionLimits | None = None,
        disabled_tools: frozenset[ToolIdentifier] = frozenset(), workers: WorkerPool | None = None,
    ):
        self.settings = AgentSettings.model_validate(settings.model_dump(warnings=False), strict=True)
        self.limits = ExecutionLimits.model_validate((limits or ExecutionLimits()).model_dump(warnings=False), strict=True)
        self.disabled_tools = frozenset(disabled_tools)
        # Injection is a trusted lifecycle/test seam, never a planner field.
        self.workers = workers if workers is not None else SHARED_WORKERS

    async def execute(
        self, plan: AgentPlan, context: TrustedImageContext | None, *, deadline: float | None = None,
    ) -> ExecutionResult:
        if context is not None:
            if not isinstance(context, TrustedImageContext):
                return ExecutionResult(status="error", error_code="invalid_image", processing_time_ms=0)
            if not context.claim():
                return ExecutionResult(status="error", error_code="context_consumed", processing_time_ms=0)
        return await self._execute_claimed(plan, context, deadline=deadline)

    async def _execute_claimed(
        self, plan: AgentPlan, context: TrustedImageContext | None, *, deadline: float | None,
        on_step: Callable[[StepExecution], None] | None = None,
        saved: tuple[StepExecution, ...] = (),
    ) -> ExecutionResult:
        """Internal handoff from execute or a turn that claimed the image before planning."""
        started = monotonic()

        def result(status, **kwargs):
            return ExecutionResult(status=status, processing_time_ms=(monotonic() - started) * 1000, **kwargs)

        try:
            if not self.settings.enabled:
                return result("unavailable", error_code="agent_disabled")
            try:
                if not isinstance(plan, AgentPlan):
                    raise ValueError("Expected AgentPlan")
                plan = AgentPlan.model_validate(plan.model_dump(warnings=False), strict=True, extra="forbid")
                if len(plan.steps) > self.settings.max_plan_steps:
                    return result("error", error_code="budget_exceeded")
            except (ValidationError, ValueError, TypeError, AttributeError):
                return result("error", error_code="invalid_plan")
            if any(get_tool(tool, self.disabled_tools) is None for tool in GOAL_TO_TOOLS.get(plan.goal, ())):
                return result("unavailable", error_code="tool_unavailable")
            if plan.action != "execute":
                status = {"clarify": "clarification_required", "request_image": "image_required",
                          "unsupported": "unavailable"}[plan.action]
                return result(status, clarification_code=plan.clarification_code)

            # Validate the entire plan before starting any work. Resource checks
            # remain in each worker so independent tools can still return evidence.
            prepared = []
            for step in plan.steps:
                tool = get_tool(step.tool, self.disabled_tools)
                if tool is None:
                    return result("unavailable", error_code="tool_unavailable")
                try:
                    arguments = tool.argument_schema.model_validate(step.arguments.model_dump(warnings=False), strict=True)
                except (ValidationError, ValueError):
                    return result("error", error_code="invalid_arguments")
                prepared.append((step, tool, arguments))
            if sum(tool.inference_cost for _, tool, _ in prepared) > self.limits.max_inferences:
                return result("error", error_code="budget_exceeded")
            cached = {s.tool: s for s in saved if s.status == "ok" and s.tool in {"read_text", "detect_objects"}}
            if context is None and not cached:
                return result("image_required", error_code="image_required")
            if context is None:
                for step, tool, args in prepared:
                    if step.tool == "check_expiry":
                        continue  # Always recalculate against today's date.
                    source = cached.get(step.tool)
                    if (not source or not isinstance(source.observation, tool.result_schema)
                            or (args.ocr_languages and args.ocr_languages != source.observation.data.languages)):
                        return result("image_required", error_code="image_required")
            end = started + self.limits.overall_timeout
            if deadline is not None:
                if not isinstance(deadline, (int, float)) or not isfinite(deadline):
                    return result("error", error_code="invalid_arguments")
                end = min(end, deadline)
            completed: dict[str, StepExecution] = {}
            cancelled = False
            task = asyncio.current_task()
            cancellations = task.cancelling()
            for step, tool, arguments in prepared:
                step_started = monotonic()
                dependencies = tuple(DependencyOutcome(
                    step_id=identifier,
                    status="satisfied" if completed[identifier].status in COMPLETED_STATUSES else "failed",
                ) for identifier in step.depends_on)
                if any(dependency.status == "failed" for dependency in dependencies):
                    outcome = ToolOutcome(status="dependency_failed", error_code="dependency_failed")
                elif cancelled:
                    outcome = ToolOutcome(status="cancelled", error_code="cancelled")
                elif monotonic() >= end:
                    outcome = ToolOutcome(status="timeout", error_code="execution_timeout")
                elif context is None and step.tool in cached:
                    outcome = ToolOutcome(status="ok", observation=cached[step.tool].observation)
                else:
                    recognized = None
                    worker_input = context
                    if arguments.ocr_step_id is not None:
                        evidence = completed[arguments.ocr_step_id].observation
                        if not isinstance(evidence, OCRObservation):
                            outcome = ToolOutcome(status="dependency_failed", error_code="dependency_failed")
                            completed[step.id] = self._step(step, outcome, step_started, dependencies)
                            continue
                        if context is None:
                            worker_input = evidence
                        recognized = evidence.data.model_copy(deep=True)
                    timeout = min(tool.timeout_seconds, {
                        "read_text": self.limits.ocr_timeout,
                        "detect_objects": self.limits.detection_timeout,
                        "check_expiry": self.limits.expiry_timeout,
                    }[step.tool])
                    step_end = min(end, step_started + timeout)
                    timeout_code = "execution_timeout" if step_end == end else "tool_timeout"
                    handle = None
                    try:
                        if monotonic() >= step_end:
                            raise TimeoutError
                        handle = self.workers.submit(worker_input, tool.handler, arguments, recognized)
                        if handle is None:
                            code = "agent_disabled" if self.workers.closed else "execution_busy"
                            outcome = ToolOutcome(status="unavailable", error_code=code)
                        else:
                            outcome = await handle.wait(max(0.0, step_end - monotonic()))
                            # A ready future may win the event loop timeout race.
                            if monotonic() >= step_end:
                                raise TimeoutError
                            outcome = ToolOutcome.model_validate(outcome.model_dump(warnings=False), strict=True,
                                                                 extra="forbid")
                            if outcome.observation is not None and not isinstance(outcome.observation, tool.result_schema):
                                outcome = ToolOutcome(status="error", error_code="invalid_service_result")
                    except TimeoutError:
                        outcome = ToolOutcome(status="timeout", error_code=timeout_code)
                    except asyncio.CancelledError:
                        cancelled = True
                        outcome = ToolOutcome(status="cancelled", error_code="cancelled")
                    except Exception:
                        outcome = ToolOutcome(status="error", error_code="service_failed")
                    finally:
                        if handle is not None:
                            # Also prevents a late result from being retained after response completion.
                            handle.abandoned.set()
                completed[step.id] = self._step(step, outcome, step_started, dependencies)
                if on_step is not None:
                    on_step(completed[step.id])
                # A ready worker result can win a wait_for cancellation race.
                # Keep its evidence, but never submit another tool or report success.
                if task.cancelling() > cancellations:
                    cancelled = True
            steps = tuple(completed.values())
            successes = [step for step in steps if step.status in COMPLETED_STATUSES]
            failures = [step for step in steps if step.status not in COMPLETED_STATUSES]
            if failures:
                status = "partial_success" if successes else (
                    "cancelled" if cancelled else "timeout" if any(step.status == "timeout" for step in failures)
                    else "unavailable" if all(step.status in {"unavailable", "dependency_failed"} for step in failures)
                    else "error"
                )
                error = "cancelled" if cancelled else failures[0].error_code
                return result(status, steps=steps, error_code=error)
            if cancelled:
                return result("cancelled", steps=steps, error_code="cancelled")
            status = ("clarification_required" if any(step.status == "clarification_required" for step in steps)
                      else "no_result" if all(step.status == "no_result" for step in steps) else "ok")
            return result(status, steps=steps)
        finally:
            if context is not None:
                context.close()

    @staticmethod
    def _step(step, outcome, started, dependencies):
        return StepExecution(step_id=step.id, tool=step.tool, status=outcome.status,
                             observation=outcome.observation, error_code=outcome.error_code,
                             processing_time_ms=(monotonic() - started) * 1000, dependencies=dependencies)
