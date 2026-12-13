"""Provider contract and common validation. Deadlines use time.monotonic()."""

from math import isfinite
from time import monotonic
from typing import Protocol

from pydantic import ValidationError

from ..schemas import AVAILABLE_TOOLS, GOAL_TO_TOOLS, AgentPlan, PlanResult, PlannerContext, ToolIdentifier


class PlannerProvider(Protocol):
    async def plan(
        self, planner_context: PlannerContext, allowed_tools: tuple[ToolIdentifier, ...], deadline: float
    ) -> PlanResult: ...


def remaining_time(deadline: float) -> float:
    if not isfinite(deadline):
        return 0.0
    return max(0.0, deadline - monotonic())


def validate_proposal(
    raw: str, context: PlannerContext, allowed_tools: tuple[ToolIdentifier, ...], *,
    provider, model: str | None = None, max_steps: int = 4,
) -> PlanResult:
    error = None
    try:
        plan = AgentPlan.model_validate_json(raw)
    except (ValidationError, ValueError):
        return PlanResult(status="invalid_output", provider=provider, model=model,
                          error_code="invalid_provider_output")
    permitted = set(allowed_tools) & set(AVAILABLE_TOOLS)
    required = GOAL_TO_TOOLS.get(plan.goal, set())
    if not required <= permitted or any(step.tool not in permitted for step in plan.steps):
        error = "unauthorized_tool"
    elif len(plan.steps) > max_steps:
        error = "plan_limit_exceeded"
    elif plan.steps and not context.image_available:
        error = "image_unavailable"
    elif context.ocr_languages is not None and any(
        step.tool == "read_text" and step.arguments.ocr_languages != context.ocr_languages
        for step in plan.steps
    ):
        error = "invalid_provider_output"
    if error:
        return PlanResult(status="invalid_output", provider=provider, model=model, error_code=error)
    return PlanResult(status="ok", provider=provider, model=model, plan=plan)
