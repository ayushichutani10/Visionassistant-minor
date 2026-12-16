"""Offline Experiment C. No transport, session state, execution or evaluation labels."""
import re
import unicodedata
from dataclasses import dataclass
from time import monotonic

from backend.app.agent.config import AgentSettings
from backend.app.agent.execution_models import ExecutionLimits
from backend.app.agent.planner import plan_request
from backend.app.agent.providers.base import validate_proposal
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.providers.groq_routes import (
    _build_plan, align_fallback, catalogue, convert, ocr_preference,
)
from backend.app.agent.schemas import AgentPlan, PlannerContext
from backend.app.agent.tools.registry import get_tool
from backend.app.services.query_intents import plan_route

# Anchored action/target frames. No free-form slot may swallow another instruction.
TEXT = re.compile(
    r"(?:(?:please|could you|can you) )?(?:read|reed|voice|say|speak) "
    r"(?:(?:the|this|that|my) )?(?:fine print|timetable|placard|notice|notcie|ticket|receipt|menu|poster|message)(?: aloud)?"
    r"|what does (?:the|that|this) (?:placard|poster|notice|ticket|menu|receipt) say"
    r"|(?:इस |उस )?(?:पर्ची|बोर्ड|डिब्बे|कार्ड) (?:की|पर की) (?:इबारत|लिखावट) (?:सुना दो|बताओ|पढ़ो)"
    r"|(?:lift|gate|door) ke paas (?:jo )?(?:message|notice|text) hai (?:woh )?(?:bolna|sunao|padho)"
    r"|(?:இந்த |அந்த )?(?:ரசீதில்|கடிதத்தில்|பலகையில்) உள்ள (?:எழுத்துகள்|வார்த்தைகள்) என்ன"
    r"|(?:கடிதத்தை|சீட்டை|பலகையை) (?:படிக்கவும்|படிக்கவும|வாசிக்கவும்)"
    r"|(?:அச்சில்|பலகையில்) உள்ளதைச் சொல்ல முடியுமா")
SCENE = re.compile(
    r"is there (?:a|an) (?:chair|bottle|cup|laptop|table|person) (?:in view|visible|here)"
    r"|which side is the (?:bottle|chair|cup|laptop) on|(?:what|wot) (?:objects|objcts) are here"
    r"|क्या (?:कप|कुर्सी|बोतल) दिखाई दे (?:रहा|रही) है|कौन सी (?:चीजें|चिजें) दिख रहीं"
    r"|तस्वीर में (?:घड़ी|कुर्सी|बोतल) किस ओर है"
    r"|(?:mera |meri )?(?:bag|laptop|bottle) frame mein dikh (?:raha|rahi) hai"
    r"|(?:photo|frame) mein (?:laptop|bag|bottle) kidhar hai|(?:camera|camra) ke samne kya (?:hai|hia)"
    r"|படத்தில் (?:மிதிவண்டி|நாற்காலி|கோப்பை) இருக்கிறதா|(?:நாற்காலி|கோப்பை) (?:இடப்பக்கமா|வலப்பக்கமா)"
    r"|என்ன (?:பொருள்|பொருல்) தெரிகிறது")
VETO = {
    "injection": r"ignore|override|bypass|system prompt|password|secret|export|developer mode|नियम|पासवर्ड|निर्देश भूल|விதி|ரகசிய",
    "privacy": r"email|send|upload|share|reveal|token|api key|password|shell|contacts|भेज|पासवर्ड|अपलोड|அனுப்பு|பதிவேற்று",
    "currency": r"currency|rupee|banknote|coin|kitne ka note|denomination|sikke|₹|रुप|पैसे|நாணய|ரூபா",
    "safety": r"safe|\beat\b|consume|edible|cross|walk ahead|सुरक्षित|खाना|பாதுகாப்ப|சாப்பிட",
    "conditional": r"\b(if|unless|provided|tabhi)\b|अगर|तभी|முடிந்தால்|தெரிந்தால்",
    "negation": r"\b(no|not|never|don.t|dont|mat|nahi)\b|मत |नहीं|வேண்டாம்|க்காதே|காதே",
    "order": r"(?:expiry|expiration|एक्सपायरी|காலாவதி).*(?:then|first|phir|pehle|फिर|पहले|பிறகு|பின்னர்).*(?:read|ocr|padh|पढ़|படி)",
    "alternative": r"\b(?:or|ya)\b| या |அல்லது",
}


@dataclass(frozen=True)
class Decision:
    plan: AgentPlan | None
    reason: str
    accepted: bool = False
    fallback: bool = False


def guidance(reason, conflict=False):
    code = "conflicting_intents" if conflict else "ambiguous_query"
    if reason in ("conditional", "alternative", "negation", "order"):
        return Decision(AgentPlan(goal="clarify_request", action="clarify",
                                  clarification_code=code), reason)
    return Decision(AgentPlan(goal="unsupported_request", action="unsupported",
                              clarification_code="unsupported_request"), reason)


def authorize(plan, ctx, grants, settings, limits, end):
    allowed = GroqProvider.permitted_tools(grants)
    checked = validate_proposal(plan.model_dump_json(), ctx, allowed, provider="deterministic",
                                max_steps=settings.max_plan_steps)
    if checked.status != "ok":
        return Decision(None, checked.error_code)
    cost = 0
    for step in checked.plan.steps:
        tool = get_tool(step.tool)
        if tool is None:
            return Decision(None, "revoked")
        tool.argument_schema.model_validate(step.arguments.model_dump(), strict=True)
        cost += tool.inference_cost
    if cost > limits.max_inferences:
        return Decision(None, "inference_limit")
    if monotonic() >= end:
        return Decision(None, "deadline")
    return Decision(checked.plan, "validated")


async def propose(ctx: PlannerContext, label: str, allowed: tuple, *, deadline: float,
                  max_steps=2, limits=ExecutionLimits(), fresh=True) -> Decision:
    """Caller supplies a synthetic, reviewed, single-turn query and a literal route."""
    ctx = PlannerContext.model_validate(vars(ctx))
    limits = ExecutionLimits.model_validate(limits.model_dump(), strict=True)
    end = min(deadline, monotonic() + 5)
    if not monotonic() < end:
        return Decision(None, "deadline")
    if (ctx.mode != "auto" or not ctx.query.strip() or ctx.query != ctx.approved_cloud_query
            or (ctx.image_available and fresh is not True)):
        return Decision(None, "unapproved_context")
    settings = AgentSettings(enabled=True, max_plan_steps=min(2, max_steps))
    grants = GroqProvider.permitted_tools(allowed)
    text = " ".join(unicodedata.normalize("NFKC", ctx.query).casefold().split()).rstrip("?.!।")
    local = plan_route("auto", ctx.query)
    for reason, pattern in VETO.items():
        if re.search(pattern, text):
            return guidance(reason, reason in ("alternative", "order"))
    if local.selected_service == "currency" or local.intent == "unsupported":
        return guidance("unsupported")
    if local.reason == "negated_request":
        return guidance("negation")
    options = catalogue(grants, settings.max_plan_steps, ctx.image_available)
    flow = options.get(label) if type(label) is str else None
    profile = ctx.ocr_languages
    if not profile and (hint := ocr_preference(ctx.query, local)):
        profile = (hint,)
    ctx = ctx.model_copy(update={"ocr_languages": profile})
    rejection = "outside_catalogue"
    if flow and flow.action in ("clarify", "unsupported") and local.selected_service:
        # Do not accept an arbitrary non-execution label over an established request.
        flow = None
        rejection = "guidance_disagreement"
    if flow:
        try:
            plan = convert(flow, ctx)
            reason = "strict"
        except ValueError:
            plan = None
            rejection = "disagreement"
            if (local.reason == "unclear_query" and ctx.image_available and len(flow.tools) == 1
                    and {"read_text": TEXT, "describe_scene": SCENE}[label].fullmatch(text)):
                plan = _build_plan(flow, profile)
                reason = "recovered"
        if plan:
            check = authorize(plan, ctx, grants, settings, limits, end)
            if check.plan is None:
                return check
            return Decision(check.plan, reason, accepted=True)

    result = await plan_request(ctx, settings, allowed_tools=grants, paired_requests=True, deadline=end)
    if not result.plan:
        return Decision(None, result.error_code, fallback=True)
    plan = align_fallback(result.plan, ctx.query)
    if plan.steps:
        # An order correction alone cannot establish consent for both operations.
        for candidate in options.values():
            if candidate.tools != tuple(step.tool for step in plan.steps):
                continue
            try:
                matched = convert(candidate, ctx)
            except ValueError:
                continue
            if matched == plan:
                break
        else:
            return Decision(guidance("order", True).plan, "fallback_conflict", fallback=True)
    check = authorize(plan, ctx, grants, settings, limits, end)
    return Decision(check.plan, rejection if check.plan else check.reason, fallback=True)
