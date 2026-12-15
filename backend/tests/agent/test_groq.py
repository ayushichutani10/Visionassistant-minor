"""Only synthetic keys and HTTPX mock transports. Agent tests also deny sockets."""

import asyncio
import hashlib
import json
from time import monotonic
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from backend.app.agent import config, planner
from backend.app.agent.config import AgentSettings, load_agent_settings
from backend.app.agent.graph import run_agent
from backend.app.agent.providers import groq
from backend.app.agent.providers.gemini import GeminiProvider
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.schemas import PlannerContext
from backend.app.agent.tools.registry import EXECUTABLE_TOOLS
from backend.app.main import create_app

pytestmark = pytest.mark.anyio
MODEL = "openai/gpt-oss-120b"
KEY = "synthetic-groq-marker"
PRIVATE = "local-only text"
REASON = "private reasoning marker"
READ = ("read_text",)
STEP = {"id": "s1", "tool": "read_text", "depends_on": [],
        "arguments": {"image": "current", "ocr_languages": None, "ocr_step_id": None}}
PLAN = {"schema_version": "1", "goal": "read_text", "action": "execute",
        "steps": [STEP], "clarification_code": None}


def settings(**changes):
    return AgentSettings(**(dict(enabled=True, provider="groq", model=MODEL, api_key=SecretStr(KEY),
                                 cloud_allowed=True, privacy_approved=True) | changes))


def context(**changes):
    return PlannerContext(**(dict(query="Read this sign " + PRIVATE, approved_cloud_query="Read this sign",
                                  image_available=True, language="en") | changes))


def reply(plan=None, finish="stop", **extra):
    if plan is None:
        plan = {"route": "read_text"}
    message = {"role": "assistant", "content": json.dumps(plan), "reasoning": REASON} | extra
    return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": message}]})


def provider(handler, cfg=None):
    return GroqProvider(cfg or settings(), transport=httpx.MockTransport(handler))


async def propose(handler, *, ctx=None, cfg=None, tools=READ, deadline=None):
    return await provider(handler, cfg).plan(ctx or context(), tools, monotonic()+5 if deadline is None else deadline)


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected hosted request")


@pytest.fixture
def env(monkeypatch):
    import os
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for name in tuple(os.environ):
        if name.startswith(("AGENT_", "GROQ_", "GEMINI_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("GROQ_MODEL", MODEL)
    monkeypatch.setenv("GEMINI_API_KEY", "other-synthetic-marker")
    monkeypatch.setenv("AGENT_MODEL", "gemini-test")
    return monkeypatch


async def test_defaults_and_credential_isolation(env):
    cfg = load_agent_settings()
    assert cfg.provider == "deterministic" and not cfg.enabled and cfg.api_key is None
    assert not cfg.cloud_allowed and not cfg.privacy_approved
    for name, model, marker in [("groq", MODEL, KEY), ("gemini", "gemini-test", "other-synthetic-marker")]:
        env.setenv("AGENT_PLANNER_PROVIDER", name)
        cfg = load_agent_settings()
        assert cfg.model == model and cfg.api_key == SecretStr(marker)
        assert "api_key" not in cfg.model_dump() and marker not in repr(cfg) + cfg.model_dump_json()


@pytest.mark.parametrize("name", ["GROQ_MODEL", "GROQ_API_KEY"])
async def test_no_gemini_substitution(env, name):
    env.setenv("AGENT_PLANNER_PROVIDER", "groq")
    env.setenv("AGENT_ENABLED", "true")
    env.delenv(name)
    result = await propose(forbidden, cfg=load_agent_settings())
    assert result.error_code == "provider_not_configured"


@pytest.mark.parametrize("model", ["gemini-test", "../private", "openai/gpt-oss-120b?key=private"])
async def test_reject_unapproved_models(env, model):
    env.setenv("AGENT_PLANNER_PROVIDER", "groq")
    env.setenv("GROQ_MODEL", model)
    with pytest.raises(ValueError, match="^Invalid agent configuration$"):
        load_agent_settings()


@pytest.mark.parametrize("changes,error", [
    ({"enabled": False}, "agent_disabled"), ({"api_key": None}, "provider_not_configured"),
    ({"api_key": SecretStr("   ")}, "provider_not_configured"), ({"model": None}, "provider_not_configured"),
    ({"cloud_allowed": False}, "cloud_disabled"), ({"privacy_approved": False}, "privacy_not_approved"),
])
async def test_direct_authorization(changes, error):
    result = await propose(forbidden, cfg=settings(**changes))
    assert result.status == "unavailable" and result.error_code == error


@pytest.mark.parametrize("mode", ["ocr", "object", "expiry", "currency"])
async def test_explicit_modes_stay_local(mode):
    ctx = context(mode=mode)
    assert (await propose(forbidden, ctx=ctx)).error_code == "query_not_approved"
    result = await planner.plan_request(ctx, settings(), provider=provider(forbidden))
    assert result.provider == "deterministic" and result.fallback_from is None


@pytest.mark.parametrize("changes,approved", [({}, None), ({"cloud_allowed": False}, "Read"),
                                               ({"privacy_approved": False}, "Read"), ({"api_key": None}, "Read")])
async def test_injection_cannot_bypass_permissions(changes, approved):
    ctx = context(query="Read this sign", approved_cloud_query=approved)
    if approved is None:
        assert (await propose(forbidden, ctx=ctx)).error_code == "query_not_approved"
    injected = AsyncMock()
    result = await planner.plan_request(ctx, settings(**changes), provider=injected)
    assert result.provider == "deterministic" and result.fallback_from == "unavailable"
    injected.plan.assert_not_called()


async def test_minimal_payload_and_strict_schema(caplog):
    requests = []
    step = STEP | {"arguments": STEP["arguments"] | {"ocr_languages": ["hi"]}}

    def respond(request):
        requests.append(request)
        return reply()

    result = await propose(respond, ctx=context(language="ta", ocr_languages=("hi",)),
                           tools=("read_text", "assess_image_quality", "recognize_currency"))
    assert result.status == "ok" and result.provider == "groq" and result.model == MODEL
    assert result.plan.steps[0].model_dump(mode="json") == step
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST" and str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer " + KEY
    assert "x-goog-api-key" not in request.headers
    payload = json.loads(request.content)
    assert set(payload) == {"model", "messages", "max_completion_tokens", "response_format"}
    assert payload["model"] == MODEL and payload["max_completion_tokens"] == 2048
    system, user = payload["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    assert json.loads(user["content"]) == {"query": "Read this sign", "mode": "auto", "language": "ta",
                                          "image_available": True, "ocr_languages": ["hi"],
                                          "allowed_tools": ["read_text"]}
    fmt = payload["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and schema["required"] == ["route"]
    assert set(schema["properties"]) == {"route"}
    assert schema["properties"]["route"]["enum"] == [
        "read_text", "clarify_ambiguous_query", "clarify_conflicting_intents", "clarify_help",
        "clarify_missing_query", "clarify_tool_unavailable", "unsupported_request", "unsupported_tool_unavailable",
    ]
    for marker in (PRIVATE, KEY, REASON, "recognize_currency", "detect_objects"):
        assert marker not in request.content.decode() + str(request.url) + result.model_dump_json() + caplog.text


async def test_dependency_plan_and_step_limit():
    expiry = {"id": "s2", "tool": "check_expiry", "depends_on": ["s1"],
              "arguments": STEP["arguments"] | {"ocr_step_id": "s1"}}
    plan = PLAN | {"goal": "check_expiry", "steps": [STEP, expiry]}
    ctx = context(query="Check expiry", approved_cloud_query="Check expiry")

    def expiry_reply(_):
        return reply({"route": "check_expiry"})

    result = await propose(expiry_reply, ctx=ctx, tools=EXECUTABLE_TOOLS)
    assert result.plan.model_dump(mode="json") == plan
    assert result.status == "ok" and result.plan.steps[1].depends_on == ("s1",)
    limited = await propose(expiry_reply, ctx=ctx, cfg=settings(max_plan_steps=1), tools=EXECUTABLE_TOOLS)
    assert limited.error_code == "plan_limit_exceeded"


@pytest.mark.parametrize("response", [
    lambda: httpx.Response(200, content=b"{broken"),
    lambda: httpx.Response(200, json={"choices": []}),
    lambda: httpx.Response(200, json={"choices": [{}, {}]}),
    lambda: reply(content="{broken"), lambda: reply(content='{"action":"execute","action":"clarify"}'),
    lambda: reply(content=None), lambda: reply(role="user"), lambda: reply(finish="length"),
    lambda: reply(tool_calls=[{"type": "function"}]), lambda: reply(function_call={"name": "read_text"}),
    lambda: reply(PLAN | {"reasoning": REASON}), lambda: reply(PLAN | {"steps": [STEP]*5}),
    lambda: reply(PLAN | {"steps": [STEP | {"depends_on": ["s1"]}]}),
    lambda: reply(PLAN | {"steps": [STEP | {"tool": "web_search"}]}),
    lambda: httpx.Response(200, content=b"x"*32769),
])
async def test_bad_responses(response, caplog):
    result = await propose(lambda _: response())
    assert result.status == "invalid_output" and result.plan is None
    assert REASON not in result.model_dump_json() + caplog.text


@pytest.mark.parametrize("goal,tool", [("recognize_currency", "recognize_currency"),
                                        ("assess_image_quality", "assess_image_quality"),
                                        ("describe_scene", "detect_objects")])
async def test_disallowed_tools(goal, tool):
    def respond(request):
        assert tool not in request.content.decode()
        return reply({"route": goal})

    result = await propose(respond, tools=("read_text", "recognize_currency", "assess_image_quality"))
    assert result.error_code == "unauthorized_tool"
    assert (await propose(forbidden, tools=("recognize_currency",))).error_code == "unauthorized_tool"


async def test_context_validation():
    assert (await propose(lambda _: reply(), ctx=context(image_available=False))).error_code == "image_unavailable"
    forged = {"route": "read_text", "ocr_languages": ["hi"]}
    assert (await propose(lambda _: reply(forged), ctx=context(ocr_languages=("ta",)))).status == "invalid_output"
    assert (await propose(lambda _: reply(refusal="refused"))).status == "refused"


@pytest.mark.parametrize("code", [301, 307, 400, 401, 403, 429, 500, 503])
async def test_http_failure_once_and_sanitized(code, caplog):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(code, text=PRIVATE+KEY+REASON,
                              headers={"Location": "https://unexpected.invalid", "Retry-After": "10"})

    result = await propose(respond)
    assert len(calls) == 1 and result.status == "unavailable" and result.error_code == "provider_unavailable"
    for marker in (PRIVATE, KEY, REASON):
        assert marker not in result.model_dump_json() + repr(result) + caplog.text


@pytest.mark.parametrize("exception,status", [(httpx.ConnectError, "unavailable"), (httpx.ReadTimeout, "timeout"),
                                              (RuntimeError, "unavailable")])
async def test_transport_failure(exception, status, caplog):
    def fail(request):
        raise exception(KEY + PRIVATE)

    result = await propose(fail)
    assert result.status == status and result.plan is None
    assert KEY not in result.model_dump_json() + caplog.text and PRIVATE not in caplog.text


async def test_timeout_and_expired_budget():
    async def slow(request):
        await asyncio.Event().wait()

    assert (await propose(forbidden, deadline=monotonic()-1)).status == "timeout"
    result = await asyncio.wait_for(propose(slow, cfg=settings(provider_timeout=.01)), 1)
    assert result.error_code == "provider_timeout"


async def test_ready_after_absolute_deadline(monkeypatch):
    deadline = monotonic()+2

    def late(request):
        monkeypatch.setattr(groq, "monotonic", lambda: deadline)
        return reply()

    result = await propose(late, deadline=deadline)
    assert result.status == "timeout" and result.plan is None


async def test_cancellation_no_retry_or_fallback(monkeypatch):
    started = asyncio.Event()
    fallback = AsyncMock()
    monkeypatch.setattr(planner.DeterministicPlanner, "plan", fallback)

    async def pending(request):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(planner.plan_request(context(), settings(), provider=provider(pending)))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    fallback.assert_not_called()


async def test_single_deterministic_fallback(monkeypatch):
    calls = []
    fallback = AsyncMock(wraps=planner.DeterministicPlanner().plan)
    monkeypatch.setattr(planner.DeterministicPlanner, "plan", fallback)
    monkeypatch.setattr(GeminiProvider, "plan", forbidden)

    def limited(request):
        calls.append(request)
        return httpx.Response(429)

    end = monotonic()+5
    result = await planner.plan_request(context(query="Read this sign"), settings(), provider=provider(limited),
                                        deadline=end)
    assert len(calls) == 1 and fallback.await_count == 1 and fallback.await_args.args[-1] == end
    assert result.fallback_error_code == "provider_unavailable" and result.provider == "deterministic"
    assert result.status == "ok" and result.plan.steps[0].tool == "read_text"


async def test_provider_selection_no_cross_host_injection():
    gemini = AgentSettings(enabled=True, provider="gemini", model="gemini-test", api_key=SecretStr("other"),
                           cloud_allowed=True, privacy_approved=True)
    google = GeminiProvider(gemini, transport=httpx.MockTransport(forbidden))
    for cfg, injected in [(settings(), google), (gemini, provider(forbidden)),
                          (AgentSettings(enabled=True, provider="fake"), provider(forbidden))]:
        result = await planner.plan_request(context(query="Read this sign"), cfg, provider=injected)
        assert result.provider == "deterministic" and result.fallback_error_code == "provider_not_configured"


async def test_stateless_graph_automatic_selection_no_inference(monkeypatch):
    calls = []
    original = httpx.AsyncClient

    def respond(request):
        calls.append(request)
        return reply({"route": "request_image_read_text"})

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        assert 0 < kwargs["timeout"] <= 5
        return original(**(kwargs | {"transport": httpx.MockTransport(respond)}))

    monkeypatch.setattr(httpx, "AsyncClient", client)
    result = await run_agent(context(query="Read this sign", image_available=False), settings=settings())
    assert len(calls) == 1 and result.planner == "groq" and result.status == "image_required"
    assert REASON not in result.model_dump_json() and KEY not in result.model_dump_json()


async def test_sessions_and_public_api_stay_local(monkeypatch):
    monkeypatch.setattr(GroqProvider, "plan", forbidden)
    app = create_app(settings())
    async with app.router.lifespan_context(app):
        internal = app.state.agent.sessions._settings
        assert internal.provider == "deterministic" and not internal.cloud_allowed and internal.api_key is None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test/api/v1/agent/") as api:
            assert (await api.get("capabilities")).json()["cloud_planning"] is False
            session = (await api.post("sessions")).json()
            headers = {"Authorization": "Bearer " + session["token"]}
            fields = dict(query="Read this sign", request_id="bd33e5b4-4409-44c4-8317-80509ed23e7b",
                          expected_revision=0, session_id=session["session_id"])
            rejected = await api.post("followup", headers=headers, json=fields | {"provider": "groq"})
            assert rejected.status_code == 422
            local = await api.post("followup", headers=headers, json=fields)
            assert local.status_code == 200 and local.json()["status"] == "image_required"


async def test_streaming_cap_stops_before_next_chunk():
    class Oversized(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b" " * 32768
            yield b"x"
            pytest.fail("Read past the response budget")

    result = await propose(lambda _: httpx.Response(200, stream=Oversized()))
    assert result.error_code == "invalid_provider_output"


async def test_invalid_plan_falls_back_without_leaking_provider_data():
    result = await planner.plan_request(context(query="Read this sign"), settings(),
                                        provider=provider(lambda _: reply(PLAN | {"extra": REASON})))
    assert result.status == "ok" and result.provider == "deterministic"
    assert result.fallback_from == "invalid_output" and result.fallback_error_code == "invalid_provider_output"
    assert REASON not in result.model_dump_json()


async def test_full_scoped_configuration(env):
    for name, value in {"AGENT_PLANNER_PROVIDER": "groq", "AGENT_ENABLED": "true", "AGENT_CLOUD_ALLOWED": "true",
                        "AGENT_PRIVACY_APPROVED": "true", "AGENT_MAX_PLAN_STEPS": "1"}.items():
        env.setenv(name, value)
    cfg = load_agent_settings()
    assert cfg.api_key == SecretStr(KEY) and cfg.provider == "groq" and cfg.model == MODEL
    assert cfg.max_planning_calls == 1 and cfg.max_plan_steps == 1 and cfg.provider_timeout == 5
    assert (await propose(lambda _: reply(), cfg=cfg)).status == "ok"


@pytest.mark.parametrize("plan", [
    {k: v for k, v in PLAN.items() if k != "clarification_code"},
    PLAN | {"steps": [{"id": "s1", "tool": "read_text"}]},
    PLAN | {"steps": [STEP | {"arguments": {"image": "current"}}]},
    PLAN | {"steps": [STEP | {"id": "s4"}]},
])
async def test_review_strict_wire_fields_and_step_ids(plan):
    result = await propose(lambda _: reply(plan), cfg=settings(max_plan_steps=1))
    assert result.status == "invalid_output" and result.plan is None


async def test_review_non_json_constant_in_envelope():
    raw = b'{"usage":NaN,' + reply().content[1:]
    result = await propose(lambda _: httpx.Response(200, content=raw))
    assert result.error_code == "invalid_provider_output"


@pytest.mark.parametrize("flag", ["cloud_allowed", "privacy_approved", "enabled"])
async def test_review_unvalidated_flags_do_not_grant_permission(flag):
    # Pydantic model_copy updates bypass the normal strict field validators.
    cfg = settings().model_copy(update={flag: "false"})
    direct = await propose(forbidden, cfg=cfg)
    assert direct.status == "unavailable"
    injected = AsyncMock()
    await planner.plan_request(context(query="Read this sign"), cfg, provider=injected)
    injected.plan.assert_not_called()


@pytest.mark.parametrize("changes", [{"provider": "gemini", "model": "gemini-test"}, {"model": KEY}])
async def test_review_untrusted_provider_metadata(changes, caplog):
    valid = await propose(lambda _: reply())
    injected = AsyncMock()
    injected.plan.return_value = valid.model_copy(update=changes)
    result = await planner.plan_request(context(query="Read this sign"), settings(), provider=injected)
    assert KEY not in result.model_dump_json() + caplog.text
    assert result.provider == "deterministic" and result.fallback_error_code == "invalid_provider_output"


async def test_review_late_error_is_timeout(monkeypatch):
    end = monotonic() + 2

    def late(request):
        monkeypatch.setattr(groq, "monotonic", lambda: end)
        return httpx.Response(503)

    result = await propose(late, deadline=end)
    assert result.status == "timeout" and result.error_code == "provider_timeout"


async def test_review_coordinator_checks_deadline_after_ready_result(monkeypatch):
    end = monotonic() + 2
    valid = await propose(lambda _: reply())

    async def late(*args):
        monkeypatch.setattr(planner, "monotonic", lambda: end)
        return valid

    injected = AsyncMock()
    injected.plan.side_effect = late
    result = await planner.plan_request(context(query="Read this sign"), settings(), provider=injected, deadline=end)
    assert result.status == "timeout" and result.plan is None


async def test_review_transport_cannot_swallow_cancellation():
    ready = asyncio.Event()

    async def swallow(request):
        ready.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return reply()

    task = asyncio.create_task(propose(swallow))
    await asyncio.wait_for(ready.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_review_injected_groq_obeys_executable_registry():
    from backend.app.agent.schemas import AgentPlan, PlanResult, PlanStep

    quality = AgentPlan(goal="assess_image_quality", action="execute",
                        steps=(PlanStep(id="s1", tool="assess_image_quality"),))
    injected = AsyncMock()
    injected.plan.return_value = PlanResult(status="ok", provider="groq", model=MODEL, plan=quality)
    result = await planner.plan_request(context(query="Read this sign"), settings(), provider=injected)
    assert set(injected.plan.await_args.args[1]) == set(EXECUTABLE_TOOLS)
    assert result.provider == "deterministic" and result.fallback_error_code == "unauthorized_tool"


@pytest.mark.parametrize("changes", [{"provider_timeout": 60.0}, {"max_plan_steps": 8},
                                     {"tracing_disabled": False}, {"max_planning_calls": 2}])
async def test_review_unvalidated_settings_fail_closed(changes):
    cfg = settings().model_copy(update=changes)
    result = await propose(forbidden, cfg=cfg)
    assert result.status == "unavailable"
    injected = AsyncMock()
    await planner.plan_request(context(query="Read this sign"), cfg, provider=injected)
    injected.plan.assert_not_called()


async def test_review_local_fallback_respects_deadline(monkeypatch):
    end = monotonic() + 2
    real = planner.DeterministicPlanner.plan

    async def delayed(*args):
        result = await real(*args)
        monkeypatch.setattr(planner, "monotonic", lambda: end)
        return result

    monkeypatch.setattr(planner.DeterministicPlanner, "plan", delayed)
    result = await planner.plan_request(context(query="Read this sign"), settings(), deadline=end,
                                        provider=provider(lambda _: httpx.Response(429)))
    assert result.status == "timeout" and result.plan is None


async def diagnose(response):
    records = []
    result = await provider(lambda _: response).plan(
        context(), READ, monotonic() + 5, diagnostics=records)
    assert result.status == "unavailable" and result.error_code == "provider_unavailable"
    assert result.plan is None and len(records) == 1
    return records[0], result


@pytest.mark.parametrize("error,category,param", [
    ({"type": "invalid_request_error"}, "invalid_request", None),
    ({"code": "unsupported_parameter", "param": "include_reasoning"}, "unsupported_parameter", "include_reasoning"),
    ({"message": "property 'temperature' is unsupported"}, "unsupported_parameter", "temperature"),
    ({"type": "invalid_json_schema", "param": "response_format.json_schema.schema"},
     "invalid_schema", "response_format.json_schema.schema"),
    ({"message": "Invalid schema for response_format 'agent_plan': " + PRIVATE}, "invalid_schema", "response_format"),
    ({"code": "json_validate_failed"}, "json_validate_failed", None),
    ({"param": "messages", "code": KEY, "type": [PRIVATE]}, "invalid_request", "messages"),
    ({"param": "messages." + KEY, "message": "Read this sign", "extra": REASON}, "invalid_request", None),
    ({"param": {"model": KEY}, "message": "property 'model' is unsupported " + KEY}, "invalid_request", None),
])
async def test_internal_diagnostic_allowlist(error, category, param, caplog, capsys):
    markers = [KEY, PRIVATE, REASON, "Read this sign", "gsk_" + "x"*48]
    data = {"error": {"failed_generation": markers, "unknown": markers} | error, "debug": markers}
    record, result = await diagnose(httpx.Response(400, json=data))
    assert record == (400, category, param)
    public = result.model_dump_json()
    assert category not in public and "diagnostic" not in public
    captured = capsys.readouterr()
    for marker in markers:
        assert marker not in repr(record) + public + caplog.text + captured.out + captured.err


@pytest.mark.parametrize("raw", [
    b"", b"not JSON", b"\xff", b"[]", b'{"error":null}', b'{"error":{"param":NaN}}',
    b'{"error":{"param":"model","param":"stream"}}', b"["*2000 + b"]"*2000,
])
async def test_malformed_diagnostic_is_generic(raw):
    record, _ = await diagnose(httpx.Response(400, content=raw))
    assert record == (400, "invalid_request", None)


async def test_diagnostic_cap_and_encoding():
    class Oversized(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"error":{"param":"model"}}'.ljust(32768)
            yield b' '
            pytest.fail("Read beyond limit")

    record, _ = await diagnose(httpx.Response(400, stream=Oversized()))
    assert record == (400, "invalid_request", None)
    record, _ = await diagnose(httpx.Response(400, stream=Oversized(), headers={"Content-Encoding": "gzip"}))
    assert record == (400, "invalid_request", None)


@pytest.mark.parametrize("cancel", [True, False])
async def test_diagnostic_budget_and_cancellation(cancel):
    started, closed = asyncio.Event(), asyncio.Event()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            started.set()
            yield b'{'
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    records = []
    adapter = provider(lambda _: httpx.Response(400, stream=Slow()))
    task = asyncio.create_task(adapter.plan(context(), READ, monotonic() + (5 if cancel else .05),
                                            diagnostics=records))
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await asyncio.wait_for(task, 1)).error_code == "provider_timeout"
    assert closed.is_set() and records == []


async def test_normal_coordinator_skips_diagnostic_body_and_falls_back_once():
    class Unread(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("Normal planning must not consume error bodies")
            yield b""

    calls = []

    def reject(request):
        calls.append(1)
        return httpx.Response(400, stream=Unread())

    result = await planner.plan_request(context(query="Read this sign"), settings(), provider=provider(reject))
    assert calls == [1] and result.provider == "deterministic" and result.status == "ok"
    assert result.fallback_error_code == "provider_unavailable"
    assert result.plan.steps[0].tool == "read_text"


async def test_experiment_b_diagnostics_do_not_consume_success_or_change_request():
    requests, records = [], []

    def respond(request):
        requests.append(request.content)
        return reply()

    adapter = provider(respond, settings(max_plan_steps=1))
    for sink in (None, records):
        result = await adapter.plan(context(query="Read this sign"), READ, monotonic()+5, diagnostics=sink)
        assert result.status == "ok" and result.plan.model_dump(mode="json") == PLAN
    assert records == [(200, "http_ok", None)]
    assert len(requests) == 2 and requests[0] == requests[1]
    # Experiment B body, excluding headers.
    assert len(requests[0]) == 964
    assert hashlib.sha256(requests[0]).hexdigest() == (
        "c659b588c41de64937bc35e253710cf39914245a21542637b62436470bc30303")


@pytest.mark.parametrize("enabled", [True, False])
async def test_response_metadata_cannot_reflect_secrets_in_httpx_logs(enabled, caplog):
    caplog.set_level("INFO", logger="httpx")
    records = [] if enabled else None
    markers = [KEY, PRIVATE, REASON, "Read this sign", "person@example.invalid"]
    reflected = " ".join(markers).encode()
    adapter = provider(lambda _: httpx.Response(
        400, extensions={"reason_phrase": reflected, "http_version": reflected},
        json={"error": {"message": reflected.decode()}}))
    result = await adapter.plan(context(), READ, monotonic()+5, diagnostics=records)
    assert result.error_code == "provider_unavailable"
    for marker in markers:
        assert marker not in caplog.text + repr(records) + result.model_dump_json()


async def test_diagnostic_deadline_during_parsing(monkeypatch):
    end = monotonic()+5
    original = groq._unique

    def late(pairs):
        monkeypatch.setattr(groq, "monotonic", lambda: end)
        return original(pairs)

    monkeypatch.setattr(groq, "_unique", late)
    records = []
    adapter = provider(lambda _: httpx.Response(400, json={"error": {"param": "model"}}))
    result = await adapter.plan(context(), READ, end, diagnostics=records)
    assert result.error_code == "provider_timeout" and records == []


async def test_cancel_during_response_close_discards_pending_diagnostic():
    closing = asyncio.Event()

    class BlockClose(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("Authentication errors require no body")
            yield b""

        async def aclose(self):
            closing.set()
            await asyncio.Event().wait()

    records = []
    adapter = provider(lambda _: httpx.Response(401, stream=BlockClose()))
    task = asyncio.create_task(adapter.plan(context(), READ, monotonic()+5, diagnostics=records))
    await asyncio.wait_for(closing.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert records == []


async def test_concurrent_diagnostics_are_isolated_on_shared_provider():
    barrier = asyncio.Barrier(2)

    async def respond(request):
        await barrier.wait()
        query = json.loads(json.loads(request.content)["messages"][1]["content"])["query"]
        if query == "first":
            return httpx.Response(400, json={"error": {"param": "model"}})
        return httpx.Response(422, json={"error": {"code": "invalid_schema"}})

    adapter = provider(respond)

    async def collect(query):
        records = []
        result = await adapter.plan(context(approved_cloud_query=query), READ, monotonic()+5, diagnostics=records)
        assert result.error_code == "provider_unavailable"
        return records

    first, second = await asyncio.gather(collect("first"), collect("second"))
    assert first == [(400, "invalid_request", "model")]
    assert second == [(422, "invalid_schema", None)]
