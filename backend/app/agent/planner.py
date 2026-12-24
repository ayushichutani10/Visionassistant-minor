"""One planning attempt with deterministic fallback. This module executes no tools."""

import asyncio
from time import monotonic

from pydantic import ValidationError

from ..services.query_intents import RuleVersion
from .config import AgentSettings
from .providers.base import PlannerProvider, remaining_time, validate_proposal
from .providers.fake import FakeProvider
from .providers.fallback import DeterministicPlanner
from .providers.gemini import GeminiProvider
from .providers.groq import GroqProvider
from .providers.groq_routes import align_fallback
from .schemas import AVAILABLE_TOOLS, PlanResult, PlannerContext, ToolIdentifier


async def plan_request(
    context: PlannerContext, settings: AgentSettings, *,
    allowed_tools: tuple[ToolIdentifier, ...] = AVAILABLE_TOOLS,
    provider: PlannerProvider | None = None, deadline: float | None = None,
    paired_requests: bool = False,
    rule_version: RuleVersion = "g2.2",
) -> PlanResult:
    if settings.enabled is not True:
        return PlanResult(status="unavailable", provider="deterministic", error_code="agent_disabled")
    # Reserve time for the local fallback after the provider's bounded attempt.
    deadline = monotonic() + settings.provider_timeout + 1 if deadline is None else deadline
    fallback = DeterministicPlanner(paired_requests=paired_requests, rule_version=rule_version)
    permitted = (GroqProvider.permitted_tools(allowed_tools) if settings.provider == "groq"
                 else tuple(tool for tool in AVAILABLE_TOOLS if tool in allowed_tools))
    if settings.provider == "deterministic" or context.mode != "auto":
        result = await fallback.plan(context, permitted, deadline)
    else:
        hosted = {"gemini": GeminiProvider, "groq": GroqProvider}.get(settings.provider)
        configured = hosted(settings) if hosted else FakeProvider()
        selected = provider if provider is not None else configured
        attempt_end = min(deadline, monotonic() + settings.provider_timeout)
        timeout = min(remaining_time(deadline), remaining_time(attempt_end))
        task = asyncio.current_task()
        cancellations = task.cancelling()
        try:
            if timeout <= 0:
                raise TimeoutError
            permission_error = configured.permission_error(context) if hosted else None
            # A trusted test adapter must not switch an authorized request to another host.
            if isinstance(selected, (GeminiProvider, GroqProvider)) and type(selected) is not hosted:
                permission_error = "provider_not_configured"
            if permission_error:
                result = PlanResult(status="unavailable", provider=settings.provider, error_code=permission_error)
            else:
                result = await asyncio.wait_for(selected.plan(context, permitted, deadline), timeout)
            # Revalidate even injected providers. A model_construct result is not trusted.
            result = PlanResult.model_validate_json(result.model_dump_json())
            if result.provider != settings.provider or (result.model is not None and result.model != settings.model):
                result = PlanResult(status="invalid_output", provider=settings.provider,
                                    error_code="invalid_provider_output")
            if result.status == "ok":
                if settings.provider == "groq":
                    permitted = GroqProvider.permitted_tools(permitted)
                result = validate_proposal(result.plan.model_dump_json(), context, permitted,
                                           provider=result.provider, model=result.model,
                                           max_steps=settings.max_plan_steps)
        except TimeoutError:
            result = PlanResult(status="timeout", provider=settings.provider, error_code="provider_timeout")
        except (ValidationError, AttributeError):
            result = PlanResult(status="invalid_output", provider=settings.provider,
                                error_code="invalid_provider_output")
        except Exception:
            result = PlanResult(status="unavailable", provider=settings.provider, error_code="provider_unavailable")
        # Python 3.11 wait_for can return a ready result concurrently with cancellation.
        if task.cancelling() > cancellations:
            raise asyncio.CancelledError
        now = monotonic()
        if now >= attempt_end:
            result = PlanResult(status="timeout", provider=settings.provider, error_code="provider_timeout")
        if now >= deadline:
            return result
        if result.status != "ok":
            failed = result
            if settings.provider == "groq":
                # Availability can shrink during the hosted attempt. Never widen the original grant.
                permitted = GroqProvider.permitted_tools(permitted)
            result = await fallback.plan(context, permitted, deadline)
            if settings.provider == "groq" and paired_requests and result.plan is not None:
                result = result.model_copy(update={"plan": align_fallback(result.plan, context.query)})
            result = result.model_copy(update={"fallback_from": failed.status,
                                               "fallback_error_code": failed.error_code})
    if result.status == "ok":
        checked = validate_proposal(result.plan.model_dump_json(), context, permitted,
                                    provider=result.provider, model=result.model, max_steps=settings.max_plan_steps)
        result = checked.model_copy(update={"fallback_from": result.fallback_from,
                                            "fallback_error_code": result.fallback_error_code})
    if monotonic() >= deadline:
        return PlanResult(status="timeout", provider=result.provider, error_code="provider_timeout",
                          fallback_from=result.fallback_from, fallback_error_code=result.fallback_error_code)
    return result
