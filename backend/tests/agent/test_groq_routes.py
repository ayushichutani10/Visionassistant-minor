"""Experiment B through the production adapter. No hosted service or tool execution."""

import asyncio
import json
from itertools import combinations
from time import monotonic

import httpx
import pytest
from pydantic import SecretStr

from backend.app.agent.config import GROQ_MODEL, AgentSettings
from backend.app.agent.planner import plan_request
from backend.app.agent.providers import groq
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.schemas import PlannerContext
from backend.app.agent.tools.registry import EXECUTABLE_TOOLS

pytestmark = pytest.mark.anyio
OCR, DETECT, EXPIRY = "read_text", "detect_objects", "check_expiry"
BOTH = "read_text_and_describe_scene"
DATES = "read_text_and_check_expiry"
READ = "Read this sign"
PAIR = "Read this sign and describe the scene"
GUIDANCE = {
    "clarify_ambiguous_query": ("clarify", "ambiguous_query"),
    "clarify_conflicting_intents": ("clarify", "conflicting_intents"),
    "clarify_help": ("clarify", "help"),
    "clarify_missing_query": ("clarify", "missing_query"),
    "clarify_tool_unavailable": ("clarify", "tool_unavailable"),
    "unsupported_request": ("unsupported", "unsupported_request"),
    "unsupported_tool_unavailable": ("unsupported", "tool_unavailable"),
}
WORKFLOWS = [
    (OCR, READ, OCR, (OCR,), False),
    ("describe_scene", "Describe the scene", "describe_scene", (DETECT,), False),
    (EXPIRY, "Check expiry", EXPIRY, (OCR, EXPIRY), True),
    (DATES, "Read this sign and check expiry", DATES, (OCR, EXPIRY), True),
    (BOTH, PAIR, BOTH, (OCR, DETECT), False),
    ("describe_scene_and_read_text", "Describe the scene and read this sign", BOTH, (DETECT, OCR), False),
    ("read_text_then_describe_scene", "Read this sign and then describe the scene", BOTH, (OCR, DETECT), True),
    ("describe_scene_then_read_text", "Describe the scene and then read this sign", BOTH, (DETECT, OCR), True),
]


def settings(**changes):
    return AgentSettings(**(dict(enabled=True, provider="groq", model=GROQ_MODEL, api_key=SecretStr("synthetic"),
                                 cloud_allowed=True, privacy_approved=True) | changes))


def context(query=READ, **changes):
    return PlannerContext(**(dict(query=query, approved_cloud_query=query, image_available=True,
                                  language="en") | changes))


def response(route=OCR, *, raw=None):
    text = json.dumps({"route": route}) if raw is None else raw
    return httpx.Response(200, json={"model": GROQ_MODEL, "choices": [
        {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})


async def attempt(route=OCR, *, ctx=None, tools=(OCR,), limit=1, raw=None, reply=None):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return reply if reply is not None else response(route, raw=raw)

    adapter = GroqProvider(settings(max_plan_steps=limit), transport=httpx.MockTransport(respond))
    result = await adapter.plan(ctx or context(), tools, monotonic()+5)
    assert len(requests) == 1
    return result, requests[0]


def labels(body):
    fmt = body["response_format"]["json_schema"]
    assert fmt["strict"] is True
    choices = fmt["schema"]["properties"]["route"]["enum"]
    assert len(set(choices)) == len(choices)
    return set(choices)


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("limit", [1, 2, 3, 4])
@pytest.mark.parametrize("tools", [subset for n in (1, 2, 3) for subset in combinations(EXECUTABLE_TOOLS, n)])
async def test_exact_dynamic_catalogue(tools, limit, image):
    result, body = await attempt("unsupported_tool_unavailable", ctx=context(image_available=image),
                                 tools=tools, limit=limit)
    assert result.status == "ok"
    expected = set(GUIDANCE)
    for label, _, goal, order, _ in WORKFLOWS:
        if set(order) <= set(tools) and len(order) <= limit:
            expected.add(label if image else "request_image_" + goal)
    assert labels(body) == expected


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("label,query,goal,order,edge", WORKFLOWS)
async def test_workflow_conversion(label, query, goal, order, edge, image):
    route = label if image else "request_image_" + goal
    ctx = context(query, image_available=image, ocr_languages=("ta", "en"))
    result, body = await attempt(route, ctx=ctx, tools=order, limit=len(order))
    assert route in labels(body) and result.status == "ok"
    plan = result.plan
    assert plan.goal == goal and plan.schema_version == "1"
    if not image:
        assert plan.action == "request_image" and plan.clarification_code == "missing_image" and not plan.steps
        return
    assert plan.action == "execute" and plan.clarification_code is None
    assert tuple(step.tool for step in plan.steps) == order
    for index, step in enumerate(plan.steps, 1):
        assert step.id == f"s{index}" and step.arguments.image == "current"
        assert step.depends_on == (("s1",) if edge and index == 2 else ())
        assert step.arguments.ocr_step_id == ("s1" if step.tool == EXPIRY else None)
        assert step.arguments.ocr_languages == (("ta", "en") if step.tool == OCR else None)


@pytest.mark.parametrize("label", GUIDANCE)
async def test_nonexecuting_guidance(label):
    result, _ = await attempt(label, ctx=context("What do you mean?"))
    action, code = GUIDANCE[label]
    assert result.status == "ok" and not result.plan.steps
    assert result.plan.action == action and result.plan.clarification_code == code
    assert result.plan.goal == ("clarify_request" if action == "clarify" else "unsupported_request")


@pytest.mark.parametrize("language,query,profile,route", [
    ("en", READ, ("en",), OCR), ("hi", "इसको पढ़ो", ("hi",), OCR),
    ("ta", "இதை படி", ("ta",), OCR), ("ta", "இதை படி", ("en", "hi", "ta"), OCR),
    ("hi", "इसको पढ़ो और वस्तुएँ", ("hi",), BOTH),
    ("ta", "இதை படி மற்றும் காட்சியை விவரி", ("ta",), BOTH),
    ("hi", "इसको पढ़ो और समाप्ति की तारीख", ("hi",), DATES),
    ("ta", "இதை படி மற்றும் காலாவதி தேதி", ("ta",), DATES),
    ("en", "Read this Tamil text", ("hi",), OCR),
])
async def test_multilingual_context(language, query, profile, route):
    ctx = context(query, language=language, ocr_languages=profile)
    result, body = await attempt(route, ctx=ctx, tools=EXECUTABLE_TOOLS, limit=2)
    data = json.loads(body["messages"][1]["content"])
    assert data["language"] == language and data["ocr_languages"] == list(profile)
    assert result.status == "ok" and result.plan.steps[0].arguments.ocr_languages == profile


@pytest.mark.parametrize("approved,expected", [(READ, None), ("Read this Tamil text", ["ta"])])
async def test_inferred_ocr_preference_does_not_disclose_private_context(approved, expected):
    result, body = await attempt(ctx=context("Read this Tamil text", approved_cloud_query=approved))
    data = json.loads(body["messages"][1]["content"])
    assert data["ocr_languages"] == expected and data["query"] == approved
    assert result.plan.steps[0].arguments.ocr_languages == ("ta",)


@pytest.mark.parametrize("route", ["describe_scene", "recognize_currency", "assess_image_quality", "unknown",
                                   "request_image_read_text", "read_text; execute", None, [], {}, False, 1])
async def test_not_advertised_or_not_a_string(route):
    result, _ = await attempt(route)
    assert result.status == "invalid_output" and result.plan is None


@pytest.mark.parametrize("raw", [
    "{}", "[]", "null", "not-json", '{"route":"read_text","route":"read_text"}',
    '{"route":"read_text","action":"unsupported"}', '{"route":"read_text","depends_on":["s2"]}',
    '{"route":"read_text","arguments":{}}', '{"route":"read_text","goal":"describe_scene"}',
    '{"route":"read_text","steps":[]}', '{"route":NaN}', "x"*32769,
])
async def test_invalid_wire_content(raw):
    result, _ = await attempt(raw=raw)
    assert result.status == "invalid_output" and result.plan is None


@pytest.mark.parametrize("ctx,label,tools,limit", [
    (context(image_available=False), OCR, (OCR,), 1),
    (context("Read this sign or describe the scene"), BOTH, (OCR, DETECT), 2),
    (context("Read this sign or describe the scene"), OCR, (OCR, DETECT), 2),
    (context("Something"), OCR, (OCR,), 1),
    (context("Describe the scene"), OCR, (OCR, DETECT), 2),
    (context("Read this sign and check expiry"), OCR, (OCR, EXPIRY), 2),
    (context(approved_cloud_query="Describe the scene"), OCR, (OCR,), 1),
    (context(), BOTH, (OCR, DETECT), 2),
    (context("Check expiry"), EXPIRY, (EXPIRY,), 2),
    (context("Check expiry"), EXPIRY, (OCR, EXPIRY), 1),
    (context("Read this sign and check expiry"), DATES, (OCR, EXPIRY), 1),
    (context(PAIR), "describe_scene_and_read_text", (OCR, DETECT), 2),
    (context(PAIR), "read_text_then_describe_scene", (OCR, DETECT), 2),
    (context("Read this sign and then describe the scene"), BOTH, (OCR, DETECT), 2),
    (context(PAIR, approved_cloud_query="Describe the scene and read this sign"), BOTH, (OCR, DETECT), 2),
])
async def test_incompatible_or_ambiguous_conversion(ctx, label, tools, limit):
    result, _ = await attempt(label, ctx=ctx, tools=tools, limit=limit)
    assert result.status == "invalid_output" and result.plan is None


@pytest.mark.parametrize("ctx,tools,flags", [
    (context("What currency is this?"), (OCR,), {}),
    (context(approved_cloud_query="How many rupees is this note?"), (OCR,), {}),
    (context(), ("recognize_currency",), {}),
    (context(mode="currency"), (OCR,), {}),
    (context(mode="ocr"), (OCR,), {}),
    (context(), (OCR,), {"cloud_allowed": False}),
    (context(), (OCR,), {"privacy_approved": False}),
    (context(), (OCR,), {"api_key": None}),
    (context(approved_cloud_query=None), (OCR,), {}),
    (context(" ", approved_cloud_query=READ), (OCR,), {}),
])
async def test_denied_before_transport(ctx, tools, flags):
    def forbidden(_):
        pytest.fail("Unauthorized hosted request")

    adapter = GroqProvider(settings(**flags), transport=httpx.MockTransport(forbidden))
    result = await adapter.plan(ctx, tools, monotonic()+5)
    assert result.status != "ok" and result.plan is None


@pytest.mark.parametrize("reply", [
    httpx.Response(200, content=b'{"choices":[],"choices":[]}'),
    httpx.Response(200, content=b'\xff'),
    httpx.Response(200, json=response().json() | {"model": "other"}),
])
async def test_invalid_envelope(reply):
    result, _ = await attempt(reply=reply)
    assert result.status == "invalid_output" and result.plan is None


async def test_invalid_route_falls_back_locally_once():
    requests = []

    def respond(request):
        requests.append(request)
        return response("describe_scene")

    cfg = settings()
    adapter = GroqProvider(cfg, transport=httpx.MockTransport(respond))
    result = await plan_request(context(), cfg, provider=adapter)
    assert len(requests) == 1 and result.provider == "deterministic"
    assert result.fallback_from == "invalid_output" and result.plan.goal == OCR


async def test_unavailable_registry_entry_removed(monkeypatch):
    lookup = groq.get_tool
    monkeypatch.setattr(groq, "get_tool", lambda name: None if name == DETECT else lookup(name))
    result, body = await attempt("describe_scene", tools=EXECUTABLE_TOOLS, limit=2)
    assert "describe_scene" not in labels(body) and BOTH not in labels(body)
    assert result.error_code == "unauthorized_tool"


async def test_concurrent_catalogues_and_profiles_are_request_local():
    barrier = asyncio.Barrier(2)

    async def respond(request):
        body = json.loads(request.content)
        await barrier.wait()
        assert (labels(body) - GUIDANCE.keys()) in ({OCR}, {"describe_scene"})
        return response(OCR if OCR in labels(body) else "describe_scene")

    adapter = GroqProvider(settings(), transport=httpx.MockTransport(respond))
    read, detect = await asyncio.gather(
        adapter.plan(context(ocr_languages=("hi",)), (OCR,), monotonic()+5),
        adapter.plan(context("Describe the scene"), (DETECT,), monotonic()+5),
    )
    assert read.plan.steps[0].arguments.ocr_languages == ("hi",)
    assert detect.plan.goal == "describe_scene" and detect.plan.steps[0].arguments.ocr_languages is None


@pytest.mark.parametrize("route,query", [
    (BOTH, "Read this Tamil text and describe the scene"),
    ("describe_scene_and_read_text", "Describe the scene and read this Tamil text"),
    (DATES, "Read this Tamil text and check expiry"),
])
async def test_paired_ocr_clause_preserves_preference(route, query):
    result, body = await attempt(route, ctx=context(query), tools=EXECUTABLE_TOOLS, limit=2)
    assert json.loads(body["messages"][1]["content"])["ocr_languages"] == ["ta"]
    for step in result.plan.steps:
        assert step.arguments.ocr_languages == (("ta",) if step.tool == OCR else None)


async def test_successful_route_cannot_bypass_final_deadline(monkeypatch):
    end = monotonic()+5
    convert = groq.convert

    def late(*args):
        plan = convert(*args)
        monkeypatch.setattr(groq, "monotonic", lambda: end)
        return plan

    monkeypatch.setattr(groq, "convert", late)
    adapter = GroqProvider(settings(), transport=httpx.MockTransport(lambda _: response()))
    diagnostics = []
    result = await adapter.plan(context(), (OCR,), end, diagnostics=diagnostics)
    assert result.error_code == "provider_timeout" and result.plan is None and diagnostics == []


@pytest.mark.parametrize("query,language,first,dependent", [
    ("Read this sign and   then describe the scene", "en", OCR, True),
    ("Describe the scene and then read this Tamil text", "en", DETECT, True),
    ("Describe the scene and read this sign", "en", DETECT, False),
    ("इसको पढ़ो और फिर वस्तुएँ", "hi", OCR, True),
    ("वस्तुएँ और फिर इसको पढ़ो", "hi", DETECT, True),
    ("वस्तुएँ और इसको पढ़ो", "hi", DETECT, False),
    ("இதை படி மற்றும் பிறகு காட்சியை விவரி", "ta", OCR, True),
    ("காட்சியை விவரி மற்றும் பிறகு இதை படி", "ta", DETECT, True),
    ("காட்சியை விவரி மற்றும் இதை படி", "ta", DETECT, False),
])
async def test_hosted_and_fallback_agree_on_pair_order_profile_and_edges(query, language, first, dependent):
    profile = None if "Tamil" in query else (language,)
    ctx = context(query, language=language, ocr_languages=profile)
    cfg = settings(max_plan_steps=2)
    order = (OCR, DETECT) if first == OCR else (DETECT, OCR)
    independent = BOTH if first == OCR else "describe_scene_and_read_text"
    ordered = "read_text_then_describe_scene" if first == OCR else "describe_scene_then_read_text"
    good, wrong = (ordered, independent) if dependent else (independent, ordered)
    accepted, _ = await attempt(good, ctx=ctx, tools=order, limit=2)
    assert accepted.status == "ok"
    rejected, _ = await attempt(wrong, ctx=ctx, tools=order, limit=2)
    assert rejected.status == "invalid_output" and rejected.plan is None

    adapter = GroqProvider(cfg, transport=httpx.MockTransport(lambda _: response(wrong)))
    fallback = await plan_request(ctx, cfg, provider=adapter, paired_requests=True)
    assert fallback.provider == "deterministic" and fallback.fallback_from == "invalid_output"
    assert fallback.plan == accepted.plan
    assert tuple(step.tool for step in accepted.plan.steps) == order
    assert accepted.plan.steps[1].depends_on == (("s1",) if dependent else ())
    for step in accepted.plan.steps:
        expected = (profile or ("ta",)) if step.tool == OCR else None
        assert step.arguments.ocr_languages == expected


@pytest.mark.parametrize("query", [
    "Check expiry and then read this sign",
    "समाप्ति की तारीख और फिर इसको पढ़ो",
    "காலாவதி தேதி மற்றும் பிறகு இதை படி",
])
async def test_explicit_expiry_before_ocr_requires_clarification(query):
    ctx = context(query)
    cfg = settings()
    adapter = GroqProvider(cfg, transport=httpx.MockTransport(lambda _: response(DATES)))
    result = await plan_request(ctx, cfg, provider=adapter, paired_requests=True)
    assert result.provider == "deterministic" and result.fallback_from == "invalid_output"
    assert result.plan.action == "clarify" and not result.plan.steps


@pytest.mark.parametrize("available_at_start", [False, True])
async def test_fallback_cannot_restore_unavailable_tool(monkeypatch, available_at_start):
    cfg = settings()
    calls = []
    if not available_at_start:
        monkeypatch.setattr(groq, "get_tool", lambda name: None)

    def reject(request):
        calls.append(1)
        monkeypatch.setattr(groq, "get_tool", lambda name: None)
        return httpx.Response(400)

    adapter = GroqProvider(cfg, transport=httpx.MockTransport(reject))
    result = await plan_request(context(), cfg, provider=adapter, allowed_tools=(OCR,))
    assert len(calls) == int(available_at_start)
    assert result.provider == "deterministic" and result.plan.action == "unsupported"
    assert result.plan.clarification_code == "tool_unavailable" and not result.plan.steps


@pytest.mark.parametrize("query", ["Please decipher the inscription", "What does the placard say?"])
async def test_unrecognized_paraphrase_requires_local_confirmation(query):
    cfg = settings()
    adapter = GroqProvider(cfg, transport=httpx.MockTransport(lambda _: response(OCR)))
    result = await plan_request(context(query), cfg, provider=adapter, allowed_tools=(OCR,))
    assert result.fallback_from == "invalid_output" and result.provider == "deterministic"
    assert result.plan.action == "clarify" and not result.plan.steps


async def test_approved_text_cannot_change_ordered_dependency_to_independent():
    ctx = context("Read this sign and then describe the scene", approved_cloud_query=PAIR)
    for label in (BOTH, "read_text_then_describe_scene"):
        result, _ = await attempt(label, ctx=ctx, tools=(OCR, DETECT), limit=2)
        assert result.status == "invalid_output" and result.plan is None


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("coordinated", [True, False])
async def test_success_cannot_restore_ocr_revoked_during_expiry_request(monkeypatch, image, coordinated):
    cfg = settings(max_plan_steps=2)
    ctx = context("Check expiry", image_available=image)
    lookup = groq.get_tool
    calls = []

    def revoke(request):
        label = EXPIRY if image else "request_image_check_expiry"
        calls.append(labels(json.loads(request.content)))
        monkeypatch.setattr(groq, "get_tool", lambda name: None if name == OCR else lookup(name))
        return response(label)

    adapter = GroqProvider(cfg, transport=httpx.MockTransport(revoke))
    if coordinated:
        result = await plan_request(ctx, cfg, provider=adapter)
        assert result.provider == "deterministic" and result.fallback_error_code == "unauthorized_tool"
        assert result.plan.action == "unsupported" and not result.plan.steps
    else:
        result = await adapter.plan(ctx, EXECUTABLE_TOOLS, monotonic()+5)
        assert result.error_code == "unauthorized_tool" and result.plan is None
    assert len(calls) == 1 and (EXPIRY if image else "request_image_check_expiry") in calls[0]


async def test_fallback_may_not_widen_initial_tool_grant(monkeypatch):
    lookup = groq.get_tool
    monkeypatch.setattr(groq, "get_tool", lambda name: None if name == OCR else lookup(name))
    cfg = settings()
    calls = []

    def respond(request):
        calls.append(labels(json.loads(request.content)))
        monkeypatch.setattr(groq, "get_tool", lookup)
        return response(OCR)

    adapter = GroqProvider(cfg, transport=httpx.MockTransport(respond))
    result = await plan_request(context(), cfg, provider=adapter)
    assert len(calls) == 1 and OCR not in calls[0]
    assert result.provider == "deterministic" and result.fallback_error_code == "unauthorized_tool"
    assert result.plan.action == "unsupported" and not result.plan.steps
