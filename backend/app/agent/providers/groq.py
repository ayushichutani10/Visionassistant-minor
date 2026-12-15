"""Opt-in text planning through Groq Chat Completions. No hosted tool calls."""

import asyncio
import json
from time import monotonic
from typing import NamedTuple

import httpx

from ...services.query_intents import plan_route
from ..config import GROQ_MODEL, AgentSettings
from ..schemas import PlannerContext, PlanResult, ToolIdentifier
from ..tools.registry import EXECUTABLE_TOOLS, get_tool
from .base import remaining_time, validate_proposal
from .groq_routes import HostedRoute, catalogue, convert, excluded_error, instructions, ocr_preference, route_schema

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
MAX_RESPONSE_BYTES = 32768


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous JSON")
    return obj


def _reject_constant(value):
    # Python's default JSON decoder also accepts NaN and infinities.
    raise ValueError("Non-JSON numeric constant")


class GroqDiagnostic(NamedTuple):
    """Internal per-call evidence. Never attached to the planner result."""
    http_status: int
    category: str
    parameter: str | None = None


_PARAMETERS = frozenset({
    "model", "messages", "temperature", "max_completion_tokens", "stream",
    "reasoning_effort", "include_reasoning", "reasoning_format", "response_format",
    "json_schema", "strict", "response_format.json_schema",
    "response_format.json_schema.schema", "response_format.json_schema.strict",
})
_ERROR_CODES = {
    "unsupported_parameter": "unsupported_parameter", "unknown_parameter": "unsupported_parameter",
    "invalid_parameter": "invalid_parameter", "unsupported_value": "unsupported_value",
    "invalid_json_schema": "invalid_schema", "invalid_schema": "invalid_schema",
    "invalid_response_format_schema": "invalid_schema", "json_validate_failed": "json_validate_failed",
}


async def _bounded_body(response, end):
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        return None
    raw = bytearray()
    async for chunk in response.aiter_bytes():
        if monotonic() >= end:
            raise TimeoutError
        if len(raw) + len(chunk) > MAX_RESPONSE_BYTES:
            return None
        raw.extend(chunk)
    return raw


async def _diagnose(response, end):
    status = response.status_code
    if status not in (400, 422):
        category = {200: "http_ok", 401: "authentication", 403: "permission", 429: "rate_limit"}
        return GroqDiagnostic(status, category.get(status, "http_error"))
    generic = GroqDiagnostic(status, "invalid_request")
    raw = await _bounded_body(response, end)
    if not raw:
        return generic
    try:
        error = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                           parse_constant=_reject_constant)["error"]
    except (ValueError, TypeError, KeyError, RecursionError):
        return generic
    if not isinstance(error, dict):
        return generic
    param = error.get("param")
    if not isinstance(param, str) or param not in _PARAMETERS:
        param = None
    for field in ("code", "type"):
        value = error.get(field)
        if isinstance(value, str) and value in _ERROR_CODES:
            return GroqDiagnostic(status, _ERROR_CODES[value], param)
    # Some responses provide only a message. Match fixed templates, never copy text.
    message = error.get("message")
    if isinstance(message, str):
        if message.startswith("Invalid schema for response_format "):
            return GroqDiagnostic(status, "invalid_schema", "response_format")
        for name in _PARAMETERS:
            if message in (f"property '{name}' is unsupported", f"Unsupported parameter: '{name}'"):
                return GroqDiagnostic(status, "unsupported_parameter", name)
    return GroqDiagnostic(status, generic.category, param)


class _GroqTransport(httpx.AsyncBaseTransport):
    """Discard untrusted metadata before HTTPX logs its response summary."""

    def __init__(self, transport):
        self._inner = transport if transport is not None else httpx.AsyncHTTPTransport(
            trust_env=False, retries=0)

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self._inner.__aexit__(*exc)

    async def handle_async_request(self, request):
        response = await self._inner.handle_async_request(request)
        # HTTPX logs these fields before response hooks or provider checks run.
        response.extensions.pop("reason_phrase", None)
        response.extensions.pop("http_version", None)
        return response


class GroqProvider:
    def __init__(self, settings: AgentSettings, *, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    @staticmethod
    def permitted_tools(allowed: tuple[ToolIdentifier, ...]) -> tuple[ToolIdentifier, ...]:
        return tuple(tool for tool in EXECUTABLE_TOOLS if tool in allowed and get_tool(tool))

    def permission_error(self, context: PlannerContext):
        # Frozen models can still have unvalidated model_copy/model_construct values.
        try:
            settings = AgentSettings.model_validate(vars(self.settings))
        except (TypeError, ValueError):
            return "provider_not_configured"
        if not settings.enabled:
            return "agent_disabled"
        if (settings.provider != "groq" or settings.model != GROQ_MODEL
                or not settings.api_key or not settings.api_key.get_secret_value().strip()):
            return "provider_not_configured"
        if not settings.cloud_allowed:
            return "cloud_disabled"
        if not settings.privacy_approved:
            return "privacy_not_approved"
        if (context.mode != "auto" or not isinstance(context.approved_cloud_query, str)
                or not context.approved_cloud_query.strip()):
            return "query_not_approved"
        return None

    async def plan(
        self, planner_context: PlannerContext, allowed_tools: tuple[ToolIdentifier, ...], deadline: float,
        *, diagnostics: list[GroqDiagnostic] | None = None,
    ) -> PlanResult:
        if error := self.permission_error(planner_context):
            return PlanResult(status="unavailable", provider="groq", error_code=error)
        if remaining_time(deadline) <= 0:
            return PlanResult(status="timeout", provider="groq", error_code="provider_timeout")
        end = min(deadline, monotonic() + self.settings.provider_timeout)
        permitted = self.permitted_tools(allowed_tools)
        if not permitted:
            return PlanResult(status="invalid_output", provider="groq", error_code="unauthorized_tool")

        task = asyncio.current_task()
        cancellations = task.cancelling()
        pending = [] if diagnostics is not None else None
        result = await self._request(planner_context, permitted, end, pending)
        # A transport can return a response even while cancellation or timeout is pending.
        if task.cancelling() > cancellations:
            raise asyncio.CancelledError
        if monotonic() >= end:
            return PlanResult(status="timeout", provider="groq", error_code="provider_timeout")
        if diagnostics is not None and pending and result.status != "timeout":
            diagnostics.extend(pending)
        return result

    async def _request(self, planner_context: PlannerContext, permitted: tuple[ToolIdentifier, ...],
                       end: float, diagnostics: list[GroqDiagnostic] | None) -> PlanResult:
        def failure(status, code):
            return PlanResult(status=status, provider="groq", error_code=code)

        try:
            context = PlannerContext.model_validate(vars(planner_context))
            local = plan_route(context.mode, context.query)
            approved = plan_route(context.mode, context.approved_cloud_query)
            if not context.query.strip() or any(
                route.selected_service == "currency" or route.intent == "unsupported" for route in (local, approved)
            ):
                return failure("unavailable", "query_not_approved")
            # A preference inferred only from private text must stay local.
            profile = context.ocr_languages
            if profile is None and (preferred := ocr_preference(context.query, local)):
                context = context.model_copy(update={"ocr_languages": (preferred,)})
                if preferred == ocr_preference(context.approved_cloud_query, approved):
                    profile = context.ocr_languages
            data = {"query": context.approved_cloud_query, "mode": context.mode, "language": context.language,
                    "image_available": context.image_available, "ocr_languages": profile,
                    "allowed_tools": permitted}
            limit = self.settings.max_plan_steps
            options = catalogue(permitted, limit, context.image_available)
            payload = {
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": instructions(options)},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                ],
                "max_completion_tokens": 2048,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "agent_plan", "strict": True, "schema": route_schema(options),
                }},
            }
            headers = {"Authorization": "Bearer " + self.settings.api_key.get_secret_value(),
                       "Accept-Encoding": "identity"}
            timeout = remaining_time(end)
            async with asyncio.timeout(timeout):
                async with httpx.AsyncClient(transport=_GroqTransport(self.transport), timeout=timeout,
                                             trust_env=False, follow_redirects=False) as client:
                    if monotonic() >= end:
                        raise TimeoutError
                    async with client.stream("POST", ENDPOINT, json=payload, headers=headers) as response:
                        if diagnostics is not None:
                            diagnostics.append(await _diagnose(response, end))
                        if response.status_code != 200:
                            return failure("unavailable", "provider_unavailable")
                        raw = await _bounded_body(response, end)
                        if raw is None:
                            return failure("invalid_output", "invalid_provider_output")
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
            if body.get("model", GROQ_MODEL) != GROQ_MODEL:
                return failure("invalid_output", "invalid_provider_output")
            choices = body["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                return failure("invalid_output", "invalid_provider_output")
            choice = choices[0]
            message = choice["message"]
            if message.get("refusal") or choice["finish_reason"] == "content_filter":
                return failure("refused", "provider_refused")
            if (choice["finish_reason"] != "stop" or message.get("role") != "assistant"
                    or message.get("tool_calls") or message.get("function_call")
                    or not isinstance(message["content"], str)):
                return failure("invalid_output", "invalid_provider_output")
            wire = json.loads(message["content"], object_pairs_hook=_unique, parse_constant=_reject_constant)
            label = HostedRoute.model_validate(wire).route
            if label not in options:
                return failure("invalid_output", excluded_error(label, permitted, limit, context.image_available))
            # Recheck the original grant after the network await, including image requests.
            permitted = self.permitted_tools(permitted)
            if label not in catalogue(permitted, limit, context.image_available):
                return failure("invalid_output", "unauthorized_tool")
            plan = convert(options[label], context)
            return validate_proposal(plan.model_dump_json(), context, permitted, provider="groq",
                                     model=GROQ_MODEL, max_steps=limit)
        except (TimeoutError, httpx.TimeoutException):
            return failure("timeout", "provider_timeout")
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return failure("invalid_output", "invalid_provider_output")
        except Exception:
            # Transport exceptions can include credentials or private data.
            return failure("unavailable", "provider_unavailable")
