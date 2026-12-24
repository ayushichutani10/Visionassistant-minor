"""Reuse the existing offline router without loading or calling ML services."""

import re

from ...services.query_intents import RuleVersion, plan_route
from ...services.visual_query import classify_visual_query, is_open_visual_question
from ...services.vlm_provider import load_vlm_provider
from ..schemas import (
    AVAILABLE_TOOLS, AgentPlan, PlannerContext, PlanResult, PlanStep, ToolArguments, ToolIdentifier,
)
from .base import remaining_time

SERVICE_TO_TOOL = {"detection": "detect_objects", "ocr": "read_text",
                   "expiry": "check_expiry", "currency": "recognize_currency"}
GOALS = {"detection": "describe_scene", "ocr": "read_text",
         "expiry": "check_expiry", "currency": "recognize_currency"}


class DeterministicPlanner:
    def __init__(self, *, paired_requests: bool = False, rule_version: RuleVersion = "g2.2"):
        self.paired_requests = paired_requests
        self.rule_version: RuleVersion = rule_version

    async def plan(
        self, planner_context: PlannerContext, allowed_tools: tuple[ToolIdentifier, ...], deadline: float
    ) -> PlanResult:
        if remaining_time(deadline) == 0:
            return PlanResult(status="timeout", provider="deterministic", error_code="provider_timeout")
        decision = plan_route(planner_context.mode, planner_context.query, rule_version=self.rule_version)
        service = decision.selected_service
        paired = False
        if self.paired_requests and decision.reason == "conflicting_intents":
            # Only two explicit, additive clauses. Alternatives still need clarification.
            clauses = re.split(r"\s+(?:and then|and|और|மற்றும்)\s+", planner_context.query, flags=re.I)
            if len(clauses) == 2:
                routes = [plan_route("auto", clause, rule_version=self.rule_version) for clause in clauses]
                services = {route.selected_service for route in routes}
                if services in ({"ocr", "expiry"}, {"ocr", "detection"}):
                    paired = True
                    service = "expiry" if "expiry" in services else "detection"
                    decision = next(route for route in routes if route.selected_service == "ocr")
        if service is None:
            if (
                decision.intent != "unsupported"
                and decision.reason not in {"missing_query", "help"}
                and is_open_visual_question(planner_context.query)
                and load_vlm_provider().enabled
            ):
                q_cat = classify_visual_query(planner_context.query).category
                service = "ocr" if q_cat in {"ocr_text", "product_identification"} else "detection"
        if service is None:
            if decision.intent == "unsupported":
                plan = AgentPlan(goal="unsupported_request", action="unsupported",
                                 clarification_code="unsupported_request")
            else:
                reason = {"missing_query": "missing_query", "conflicting_intents": "conflicting_intents",
                          "help": "help"}.get(decision.reason, "ambiguous_query")
                plan = AgentPlan(goal="clarify_request", action="clarify", clarification_code=reason)
        else:
            tool = SERVICE_TO_TOOL[service]
            permitted = set(allowed_tools) & set(AVAILABLE_TOOLS)
            goal = "read_text_and_" + GOALS[service] if paired else GOALS[service]
            required = {tool} | ({"read_text"} if service == "expiry" or paired else set())
            if not required <= permitted:
                plan = AgentPlan(goal="unsupported_request", action="unsupported",
                                 clarification_code="tool_unavailable")
            elif not planner_context.image_available:
                plan = AgentPlan(goal=goal, action="request_image", clarification_code="missing_image")
            else:
                profile = planner_context.ocr_languages
                if profile is None and decision.preferred_ocr_language:
                    profile = (decision.preferred_ocr_language,)
                first_tool = "read_text" if service == "expiry" or paired else tool
                args = ToolArguments(ocr_languages=profile) if first_tool == "read_text" else ToolArguments()
                steps = (PlanStep(id="s1", tool=first_tool, arguments=args),)
                if service == "expiry":
                    steps += (PlanStep(id="s2", tool="check_expiry", depends_on=("s1",),
                                       arguments=ToolArguments(ocr_step_id="s1")),)
                elif paired:
                    steps += (PlanStep(id="s2", tool="detect_objects"),)
                plan = AgentPlan(goal=goal, action="execute", steps=steps)
        return PlanResult(status="ok", provider="deterministic", plan=plan)
