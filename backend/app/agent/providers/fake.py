"""Deterministic, network-free provider scenarios for development and tests."""

import json
from typing import Literal

from ..schemas import PlannerContext, PlanResult, ToolIdentifier
from .base import remaining_time, validate_proposal

FakeScenario = Literal[
    "single", "multi", "clarify", "missing_image", "unavailable", "timeout",
    "invalid_output", "refused", "unauthorized", "currency"
]


class FakeProvider:
    def __init__(self, scenario: FakeScenario = "single", *, raw_response: str | None = None):
        self.scenario = scenario
        self.raw_response = raw_response

    async def plan(
        self, planner_context: PlannerContext, allowed_tools: tuple[ToolIdentifier, ...], deadline: float
    ) -> PlanResult:
        if self.scenario == "timeout" or remaining_time(deadline) == 0:
            return PlanResult(status="timeout", provider="fake", error_code="provider_timeout")
        if self.scenario in {"unavailable", "refused"}:
            return PlanResult(status=self.scenario, provider="fake", error_code=f"provider_{self.scenario}")
        if self.raw_response is not None:
            raw = self.raw_response
        elif self.scenario == "invalid_output":
            raw = "not json"
        else:
            data = {"goal": "read_text", "action": "execute", "steps": [
                {"id": "s1", "tool": "read_text",
                 "arguments": {"ocr_languages": planner_context.ocr_languages}}
            ]}
            if self.scenario == "multi":
                data["goal"] = "read_text_and_check_expiry"
                data["steps"].append({"id": "s2", "tool": "check_expiry", "depends_on": ["s1"],
                                      "arguments": {"ocr_step_id": "s1"}})
            elif self.scenario == "clarify":
                data = {"goal": "clarify_request", "action": "clarify", "clarification_code": "ambiguous_query"}
            elif self.scenario == "missing_image":
                data = {"goal": "read_text", "action": "request_image", "clarification_code": "missing_image"}
            elif self.scenario == "unauthorized":
                data = {"goal": "describe_scene", "action": "execute",
                        "steps": [{"id": "s1", "tool": "detect_objects"}]}
            elif self.scenario == "currency":
                data = {"goal": "recognize_currency", "action": "execute",
                        "steps": [{"id": "s1", "tool": "recognize_currency"}]}
            raw = json.dumps(data)
        return validate_proposal(raw, planner_context, allowed_tools, provider="fake")
