import asyncio
from time import monotonic
from unittest.mock import AsyncMock

import pytest

from backend.app.agent.config import AgentSettings, load_agent_settings
from backend.app.agent.planner import plan_request
from backend.app.agent.providers.fake import FakeProvider
from backend.app.agent.providers.fallback import DeterministicPlanner
from backend.app.agent.schemas import AVAILABLE_TOOLS, PlannerContext

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(("query", "tool"), [
    ("What objects are in front of me?", "detect_objects"),
    ("क्या लिखा है?", "read_text"), ("தமிழ் எழுத்தைப் படி", "read_text"),
    ("இந்தப் பொருளின் காலாவதி தேதி என்ன?", "check_expiry"),
])
async def test_multilingual_fallback(query, tool):
    result = await DeterministicPlanner().plan(PlannerContext(query=query, image_available=True),
                                             AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "ok" and result.plan.steps[-1].tool == tool
    if "தமிழ்" in query:
        assert result.plan.steps[0].arguments.ocr_languages == ("ta",)


@pytest.mark.parametrize(("query", "action", "reason"), [
    ("", "clarify", "missing_query"), ("this one", "clarify", "ambiguous_query"),
    ("Read this sign and identify the objects", "clarify", "conflicting_intents"),
    ("Tell me a joke", "unsupported", "unsupported_request"),
    ("Read this sign", "request_image", "missing_image"),
    ("How many rupees is this note?", "unsupported", "tool_unavailable"),
])
async def test_safe_guidance(query, action, reason):
    result = await DeterministicPlanner().plan(PlannerContext(query=query), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.plan.action == action and result.plan.clarification_code == reason
    assert not result.plan.steps


async def test_explicit_mode_and_document_profile_preserved():
    provider = AsyncMock()
    context = PlannerContext(query="Do not read", mode="ocr", language="ta-IN", image_available=True,
                             ocr_languages=("hi",))
    result = await plan_request(context, AgentSettings(enabled=True, provider="fake"), provider=provider)
    assert result.plan.steps[0].tool == "read_text"
    assert result.plan.steps[0].arguments.ocr_languages == ("hi",)
    assert context.language == "ta"
    provider.plan.assert_not_called()


@pytest.mark.parametrize(("scenario", "status"), [
    ("single", "ok"), ("multi", "ok"), ("clarify", "ok"), ("missing_image", "ok"),
    ("unavailable", "unavailable"), ("timeout", "timeout"), ("invalid_output", "invalid_output"),
    ("refused", "refused"), ("currency", "invalid_output"),
])
async def test_fake_scenarios(scenario, status):
    result = await FakeProvider(scenario).plan(PlannerContext(image_available=True),
                                             AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == status
    if scenario == "multi":
        assert result.plan.steps[1].depends_on == ("s1",)


async def test_unauthorized_and_currency_rejected_even_if_caller_allows_currency():
    context = PlannerContext(image_available=True)
    result = await FakeProvider("unauthorized").plan(context, ("read_text",), monotonic() + 1)
    assert result.error_code == "unauthorized_tool"
    result = await FakeProvider("currency").plan(context, ("recognize_currency",), monotonic() + 1)
    assert result.error_code == "unauthorized_tool"


@pytest.mark.parametrize("scenario", ["unavailable", "timeout", "invalid_output", "refused", "currency"])
async def test_provider_failures_fall_back(scenario):
    result = await plan_request(PlannerContext(query="Read this sign", image_available=True),
                                AgentSettings(enabled=True, provider="fake"), provider=FakeProvider(scenario))
    assert result.status == "ok" and result.provider == "deterministic"
    assert result.plan.steps[0].tool == "read_text" and result.fallback_from is not None


async def test_actual_deadline_and_sanitized_exception(caplog):
    async def slow(*args):
        await asyncio.sleep(1)

    provider = AsyncMock()
    provider.plan.side_effect = slow
    context = PlannerContext(query="Read this sign", image_available=True)
    settings = AgentSettings(enabled=True, provider="fake", provider_timeout=0.01)
    result = await plan_request(context, settings, provider=provider)
    assert result.fallback_from == "timeout"
    assert provider.plan.await_count == 1
    provider.plan.side_effect = RuntimeError("secret-key /private/name sensitive text")
    result = await plan_request(context, settings, provider=provider)
    assert result.fallback_error_code == "provider_unavailable"
    assert "secret-key" not in result.model_dump_json() + caplog.text


async def test_disabled_and_expired_requests_do_not_call_provider():
    provider = AsyncMock()
    result = await plan_request(PlannerContext(), AgentSettings(), provider=provider)
    assert result.error_code == "agent_disabled"
    result = await plan_request(PlannerContext(), AgentSettings(enabled=True, provider="fake"),
                                provider=provider, deadline=monotonic() - 1)
    assert result.status == "timeout"
    provider.plan.assert_not_called()


async def test_plan_step_limit_enforced_on_fallback():
    result = await plan_request(PlannerContext(query="Check the expiry date", image_available=True),
                                AgentSettings(enabled=True, max_plan_steps=1))
    assert result.error_code == "plan_limit_exceeded" and result.plan is None


async def test_defaults_and_startup_without_credentials(monkeypatch):
    monkeypatch.setattr("backend.app.agent.config.load_dotenv", lambda: None)
    import os
    for name in tuple(os.environ):
        if name.startswith("AGENT_") or name == "GEMINI_API_KEY":
            monkeypatch.delenv(name)
    settings = load_agent_settings()
    assert not settings.enabled and not settings.cloud_allowed and not settings.privacy_approved
    assert settings.api_key is None and settings.tracing_disabled
    from backend.app.main import app
    assert not any(path.startswith('/api/v1/agent') for path in app.openapi()['paths'])


@pytest.mark.parametrize(("name", "value"), [
    ("AGENT_ENABLED", "perhaps"), ("AGENT_TRACING_DISABLED", "false"),
    ("AGENT_MAX_PLANNING_CALLS", "2"), ("AGENT_MAX_PLAN_STEPS", "5"),
    ("AGENT_PROVIDER_TIMEOUT", "nan"), ("AGENT_MODEL", "../../private"),
])
async def test_invalid_config_sanitized(monkeypatch, name, value):
    monkeypatch.setattr("backend.app.agent.config.load_dotenv", lambda: None)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="^Invalid agent configuration$"):
        load_agent_settings()


async def test_cloud_permission_applies_even_to_injected_provider():
    provider = AsyncMock()
    result = await plan_request(PlannerContext(query="Read this sign", image_available=True),
                                AgentSettings(enabled=True, provider="gemini"), provider=provider)
    assert result.provider == "deterministic" and result.status == "ok"
    assert result.fallback_error_code == "provider_not_configured"
    provider.plan.assert_not_called()


async def test_untrusted_provider_output_is_revalidated():
    from backend.app.agent.schemas import AgentPlan, PlanResult, PlanStep
    provider = AsyncMock()
    plan = AgentPlan.model_construct(goal="recognize_currency", action="execute", steps=(
        PlanStep(id="s1", tool="recognize_currency"),
    ))
    provider.plan.return_value = PlanResult.model_construct(status="ok", provider="fake", plan=plan)
    result = await plan_request(PlannerContext(query="Read this sign", image_available=True),
                                AgentSettings(enabled=True, provider="fake"), provider=provider)
    assert result.fallback_error_code == "unauthorized_tool"
    provider.plan.return_value = "not a PlanResult"
    result = await plan_request(PlannerContext(query="Read this sign", image_available=True),
                                AgentSettings(enabled=True, provider="fake"), provider=provider)
    assert result.fallback_error_code == "invalid_provider_output"


async def test_planning_never_executes_ml_tools(monkeypatch):
    from unittest.mock import Mock
    from backend.app.services.router import SERVICE_REGISTRY
    execute = Mock(side_effect=AssertionError("B2 must not execute ML tools"))
    for name in SERVICE_REGISTRY:
        monkeypatch.setitem(SERVICE_REGISTRY, name, execute)
    result = await plan_request(PlannerContext(query="Check the expiry date", image_available=True),
                                AgentSettings(enabled=True))
    assert [step.tool for step in result.plan.steps] == ["read_text", "check_expiry"]
    execute.assert_not_called()


async def test_disabled_currency_cannot_request_a_photo():
    raw = '{"goal":"recognize_currency","action":"request_image","clarification_code":"missing_image"}'
    result = await FakeProvider(raw_response=raw).plan(PlannerContext(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.error_code == "unauthorized_tool"
