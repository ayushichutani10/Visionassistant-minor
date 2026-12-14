"""One planning attempt with deterministic fallback. This module executes no tools."""

import asyncio
from time import monotonic

from pydantic import ValidationError

from .config import AgentSettings
from .providers.base import PlannerProvider, remaining_time, validate_proposal
from .providers.fake import FakeProvider
from .providers.fallback import DeterministicPlanner
from .providers.gemini import GeminiProvider
from .schemas import AVAILABLE_TOOLS, PlanResult, PlannerContext, ToolIdentifier


async def plan_request(
    context: PlannerContext, settings: AgentSettings, *,
    allowed_tools: tuple[ToolIdentifier, ...] = AVAILABLE_TOOLS,
    provider: PlannerProvider | None = None, deadline: float | None = None,
    paired_requests: bool = False,
) -> PlanResult:
    if not settings.enabled:
        return PlanResult(status="unavailable", provider="deterministic", error_code="agent_disabled")
    # Reserve time for the local fallback after the provider's bounded attempt.
    deadline = monotonic() + settings.provider_timeout + 1 if deadline is None else deadline
    fallback = DeterministicPlanner(paired_requests=paired_requests)
    permitted = tuple(tool for tool in AVAILABLE_TOOLS if tool in allowed_tools)
    if settings.provider == "deterministic" or context.mode != "auto":
        result = await fallback.plan(context, permitted, deadline)
    else:
        selected = provider
        if selected is None:
            selected = GeminiProvider(settings) if settings.provider == "gemini" else FakeProvider()
        timeout = min(settings.provider_timeout, remaining_time(deadline))
        task = asyncio.current_task()
        cancellations = task.cancelling()
        try:
            if timeout <= 0:
                raise TimeoutError
            permission_error = None
            if settings.provider == "gemini" or isinstance(selected, GeminiProvider):
                permission_error = GeminiProvider(settings).permission_error(context)
            if permission_error:
                result = PlanResult(status="unavailable", provider="gemini", error_code=permission_error)
            else:
                result = await asyncio.wait_for(selected.plan(context, permitted, deadline), timeout)
            # Revalidate even injected providers. A model_construct result is not trusted.
            result = PlanResult.model_validate_json(result.model_dump_json())
            if result.status == "ok":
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
        if result.status != "ok":
            failed = result
            result = await fallback.plan(context, permitted, deadline)
            result = result.model_copy(update={"fallback_from": failed.status,
                                               "fallback_error_code": failed.error_code})
    if result.status == "ok":
        checked = validate_proposal(result.plan.model_dump_json(), context, permitted,
                                    provider=result.provider, model=result.model, max_steps=settings.max_plan_steps)
        result = checked.model_copy(update={"fallback_from": result.fallback_from,
                                            "fallback_error_code": result.fallback_error_code})
    return result
