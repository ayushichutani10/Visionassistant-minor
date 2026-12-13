import asyncio
import json
from time import monotonic

import httpx
import pytest
from pydantic import SecretStr

from backend.app.agent.config import AgentSettings
from backend.app.agent.providers.gemini import GeminiProvider
from backend.app.agent.schemas import AVAILABLE_TOOLS, PlannerContext

pytestmark = pytest.mark.anyio


def settings(**changes):
    values = dict(enabled=True, provider="gemini", model="gemini-3.5-flash-lite",
                  cloud_allowed=True, privacy_approved=True, api_key=SecretStr("test-key"))
    return AgentSettings(**{**values, **changes})


def response_body(plan=None):
    plan = plan or {"goal": "read_text", "action": "execute", "steps": [{"id": "s1", "tool": "read_text"}]}
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(plan)}]}}]}


def context():
    return PlannerContext(query="private original query", approved_cloud_query="Read this sign",
                          image_available=True, language="hi")


async def test_minimal_payload_and_schema_privacy(caplog):
    calls = []

    def respond(request):
        calls.append(request)
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "test-key" not in str(request.url)
        payload = json.loads(request.content)
        approved = json.loads(payload["contents"][0]["parts"][0]["text"])
        assert set(approved) == {"query", "mode", "language", "image_available", "ocr_languages", "allowed_tools"}
        assert approved["query"] == "Read this sign" and approved["language"] == "hi"
        assert "recognize_currency" not in approved["allowed_tools"]
        assert "private original query" not in request.content.decode()
        schema = payload["generationConfig"]["responseJsonSchema"]
        assert "recognize_currency" not in schema["$defs"]["PlanStep"]["properties"]["tool"]["enum"]
        assert "tools" not in payload and "cachedContent" not in payload
        return httpx.Response(200, json=response_body())

    result = await GeminiProvider(settings(), transport=httpx.MockTransport(respond)).plan(
        context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "ok" and len(calls) == 1
    assert "private original query" not in caplog.text and "test-key" not in caplog.text
    assert "test-key" not in repr(settings()) + settings().model_dump_json()
    assert "approved_cloud_query" not in context().model_dump()


@pytest.mark.parametrize(("change", "code"), [
    ({"enabled": False}, "agent_disabled"), ({"cloud_allowed": False}, "cloud_disabled"),
    ({"privacy_approved": False}, "privacy_not_approved"), ({"model": None}, "provider_not_configured"),
    ({"api_key": None}, "provider_not_configured"), ({"provider": "deterministic"}, "provider_not_configured"),
])
async def test_cloud_gates_prevent_transport(change, code):
    def forbidden(request):
        pytest.fail("Transport must not run")

    result = await GeminiProvider(settings(**change), transport=httpx.MockTransport(forbidden)).plan(
        context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "unavailable" and result.error_code == code


async def test_query_approval_required():
    def forbidden(request):
        pytest.fail("Unapproved query must not be transmitted")

    result = await GeminiProvider(settings(), transport=httpx.MockTransport(forbidden)).plan(
        PlannerContext(query="Read private label", image_available=True), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.error_code == "query_not_approved"


@pytest.mark.parametrize(("body", "status"), [
    ({"promptFeedback": {"blockReason": "SAFETY"}}, "refused"),
    ({"candidates": [{"finishReason": "SAFETY"}]}, "refused"),
    ({"candidates": [{"finishReason": "MAX_TOKENS"}]}, "invalid_output"),
    ({"candidates": []}, "invalid_output"), ([], "invalid_output"),
    ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "{broken"}]}}]}, "invalid_output"),
])
async def test_normalized_responses(body, status):
    result = await GeminiProvider(settings(), transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=body)
    )).plan(context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == status and result.plan is None


@pytest.mark.parametrize("http_status", [301, 401, 403, 429, 500])
async def test_http_failures_do_not_leak_response(http_status, caplog):
    result = await GeminiProvider(settings(), transport=httpx.MockTransport(
        lambda request: httpx.Response(http_status, text="secret-key /private/image.png user text",
                                      headers={"Location": "https://unexpected.invalid"})
    )).plan(context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "unavailable"
    assert "secret-key" not in result.model_dump_json() + caplog.text


async def test_transport_exception_and_timeout(caplog):
    def broken(request):
        raise httpx.ConnectError("test-key /private/secret user text")

    result = await GeminiProvider(settings(), transport=httpx.MockTransport(broken)).plan(
        context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.error_code == "provider_unavailable"
    assert "test-key" not in caplog.text + result.model_dump_json()

    async def slow(request):
        await asyncio.sleep(1)
        return httpx.Response(200, json=response_body())

    result = await GeminiProvider(settings(provider_timeout=0.01), transport=httpx.MockTransport(slow)).plan(
        context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "timeout"


async def test_oversized_response_and_currency_rejected():
    result = await GeminiProvider(settings(), transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="x" * 32769)
    )).plan(context(), AVAILABLE_TOOLS, monotonic() + 1)
    assert result.status == "invalid_output"
    currency = {"goal": "recognize_currency", "action": "execute",
                "steps": [{"id": "s1", "tool": "recognize_currency"}]}
    result = await GeminiProvider(settings(), transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=response_body(currency))
    )).plan(context(), ("recognize_currency",), monotonic() + 1)
    assert result.error_code == "unauthorized_tool"
