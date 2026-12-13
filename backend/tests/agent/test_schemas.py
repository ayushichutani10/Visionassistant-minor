import copy
import json

import pytest
from pydantic import ValidationError

from backend.app.agent.schemas import AgentPlan, PlannerContext, PlanResult


def reading_plan():
    return {"schema_version": "1", "goal": "read_text", "action": "execute",
            "steps": [{"id": "s1", "tool": "read_text"}]}


def test_valid_plan_roundtrip_and_immutable_state():
    plan = AgentPlan.model_validate_json(json.dumps(reading_plan()))
    assert plan.steps[0].arguments.image == "current"
    assert AgentPlan.model_validate_json(plan.model_dump_json()) == plan
    with pytest.raises(ValidationError):
        plan.goal = "describe_scene"


@pytest.mark.parametrize("change", [
    {"schema_version": "2"}, {"goal": "I can see a bottle"}, {"observations": ["bottle"]},
    {"action": "run_code"}, {"steps": []}, {"clarification_code": "missing_image"},
])
def test_invalid_plan_fields(change):
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps({**reading_plan(), **change}))


@pytest.mark.parametrize("arguments", [
    {"image": "https://example.org/private.jpg"}, {"image": "/private/camera.png"},
    {"code": "import os"}, {"command": "rm -rf /"}, {"CURRENCY_ENABLED": True},
    {"ocr_languages": ["fr"]}, {"ocr_step_id": "s1"}, {"image": 1},
])
def test_reject_unsafe_or_invalid_arguments(arguments):
    data = reading_plan()
    data["steps"][0]["arguments"] = arguments
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("tool", ["shell", "browse", "load_model", "read_text; exec(code)"])
def test_unknown_tools(tool):
    data = reading_plan()
    data["steps"][0]["tool"] = tool
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("dependencies", [["s1"], ["s2"], ["s4"], ["s2", "s2"]])
def test_invalid_dependency_edges(dependencies):
    data = reading_plan()
    data["steps"][0]["depends_on"] = dependencies
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps(data))


def test_cycle_and_incorrect_expiry_source():
    data = {"goal": "read_text_and_check_expiry", "action": "execute", "steps": [
        {"id": "s1", "tool": "read_text", "depends_on": ["s2"]},
        {"id": "s2", "tool": "check_expiry", "depends_on": ["s1"], "arguments": {"ocr_step_id": "s1"}},
    ]}
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps(data))
    data["steps"][0].pop("depends_on")
    assert len(AgentPlan.model_validate_json(json.dumps(data)).steps) == 2
    data["steps"][1]["arguments"]["ocr_step_id"] = "s3"
    with pytest.raises(ValidationError):
        AgentPlan.model_validate_json(json.dumps(data))


def test_excessive_steps_and_duplicate_steps():
    data = reading_plan()
    first = copy.deepcopy(data["steps"][0])
    for count in (2, 5):
        data["steps"] = [first] * count
        with pytest.raises(ValidationError):
            AgentPlan.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("field", ["image", "ocr_text", "session_token", "history", "dataset"])
def test_context_has_no_private_artifact_fields(field):
    with pytest.raises(ValidationError):
        PlannerContext(**{field: "private-content"})


def test_result_rejects_fabricated_success_or_failure_payload():
    with pytest.raises(ValidationError):
        PlanResult(status="ok", provider="fake")
    with pytest.raises(ValidationError):
        PlanResult(status="timeout", provider="fake", error_code="provider_timeout",
                   plan=AgentPlan.model_validate_json(json.dumps(reading_plan())))
