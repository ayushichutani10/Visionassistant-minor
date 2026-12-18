"""G2.5.2: Bounded semantic route and asymmetric safety confirmation gate.

Isolated offline prototype under backend/evaluation/. Never imported by backend/app/.
Reuses the closed G1.5 wire route schema and deterministic AgentPlan compiler while
decoupling natural-language generalization from exact positive lexical agreement.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Literal

from pydantic import ValidationError

from backend.app.agent.config import AgentSettings
from backend.app.agent.execution_models import ExecutionLimits
from backend.app.agent.planner import plan_request
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.providers.groq_routes import (
    HostedRoute, Workflow, _build_plan, align_fallback, catalogue,
    excluded_error, instructions, ocr_preference, route_schema,
)
from backend.app.agent.schemas import AgentPlan, PlannerContext
from backend.app.coco_labels import COCO_LABELS
from backend.app.services.query_intents import plan_route

from .hybrid import SCENE, TEXT, VETO, authorize

Operation = Literal["ocr", "scene", "expiry"]

MAX_WIRE_BYTES = 32768

# Closed mapping from hosted route/goal labels to user-level objectives.
ROUTE_OBJECTIVES: dict[str, tuple[Operation, ...]] = {
    "read_text": ("ocr",),
    "describe_scene": ("scene",),
    "check_expiry": ("expiry",),
    "read_text_and_check_expiry": ("ocr", "expiry"),
    "read_text_and_describe_scene": ("ocr", "scene"),
    "describe_scene_and_read_text": ("scene", "ocr"),
    "read_text_then_describe_scene": ("ocr", "scene"),
    "describe_scene_then_read_text": ("scene", "ocr"),
}

_SPLIT = re.compile(
    r"\s+(?:and then|along with|as well as|followed by|in addition to|plus|"
    r"और फिर|साथ में|के साथ|மற்றும் பிறகு|aur phir|saath mein|ke saath)\s+"
    r"|([,;.!?।\n]+)"
    r"|\s+(and|or|but|then|instead|और|या|लेकिन|बल्कि|फिर|மற்றும்|அல்லது|ஆனால்|பிறகு|"
    r"lekin|phir|aur|aana|apram|appuram)\s+"
)
_ORDER = frozenset({
    "then", "and then", "followed by",
    "फिर", "और फिर",
    "பிறகு", "மற்றும் பிறகு",
    "phir", "aur phir", "apram", "appuram",
})
_SHARED = frozenset({"and", "और", "மற்றும்", "aur"})
_NEG = re.compile(
    r"(?<!\S)(?:do not|don['’]t|dont|never|skip|no|not|मत|नहीं|mat|nahi|nahin|வேண்டாம்)(?!\S)"
    r"|\S*(?:க்காதே|காதே|யாதே|செய்யாதே)(?!\S)"
)
_DIFFICULTY = re.compile(
    r"^(?:i (?:cannot|can['’]t|can not) (?:read|understand|see)\b"
    r"|.*(?:नहीं (?:पा|आ|सक)|nahi[n]? (?:aa|pa|sakta|sakti)|முடியவில்லை|புரியவில்லை))"
)
_REPAIR = re.compile(
    r"(?<!\S)(?:actually|instead|बल्कि|दरअसल|असल में|பதிலாக|உண்மையில்|balki|asal mein)(?!\S)"
)
_REF = re.compile(r"\b(?:previous|earlier|last image|pichli|pichhle)\b|पिछल|முந்தைய")
_FILLER = re.compile(
    r"^(?:please|kindly|just|only|sirf|keval|bas|मட்டும்|மட்டும்|सिर्फ|केवल|कृपया|plz)+$"
)
# Bounded script word (Latin, Devanagari letters/combining marks excl. dandas, Tamil letters/signs).
# Avoids \S+ so punctuation, slashes, and cross-clause separators cannot leak scope.
_WORD = r"[a-z\u0900-\u0963\u0966-\u097f\u0b80-\u0bff]{1,24}"
_CONTRAST_DATE_PREFIX = re.compile(
    r"(?:sell[- ]by|mfg|m\s+f\s+g|manufactured|manufacturing|packed(?:\s+on)?|packing|बनने|तैयारी|தயாரிப்பு)"
    rf"(?:\s+{_WORD}){{0,2}}\s+(?:no|नहीं|nahi|nahin|வேண்டாம்)(?!\S)"
)
_AFFIRMATIVE_EXPIRY = re.compile(
    r"(?:use[- ]by|expir(?:y|ation|e)|exp|e\s+x\s+p|best before|discard|खत्म होने|समाप्ति|कब तक|கெடு தேதி|காலாவதி)"
)
_VAGUE_HELP = re.compile(
    r"\b(?:help|handle|work this out|figure this out|assist|karoge|dekh loge)\b"
    r"|मदद|सहायता|क्या मतलब|உதவ|என்னவோ"
)
_NAMES = {s.casefold() for key, labels in COCO_LABELS.items() for s in (key, *labels.values())}
_OBJECT = re.compile(
    r"(?<!\S)(?:" + "|".join(map(re.escape, sorted(_NAMES, key=lambda s: (-len(s), s))))
    + r")(?:s|கள்|களை|ें|ों)?(?!\S)"
)
_VISUAL = re.compile(
    r"(?:can (?:you|i) (?:see|spot)|is there) (?:an? |any )?@(?: in view| here| nearby| anywhere)?"
    r"|how many @(?: (?:are visible|can you see|are there))?"
    r"|(?:क्या |(?:तस्वीर|फोटो) में )?@ (?:दिख|दिखाई|है|किस ओर).{0,24}"
    r"|(?:तस्वीर|फोटो) में कितन\S* @ (?:हैं|है)"
    r"|(?:படத்தில் )?@ (?:இருக்கிற|தெரி)\S*|எத்தனை @ தெரிய\S*"
    r"|(?:photo mein |frame mein )?@ (?:kidhar|nazar|dikh).{0,20}"
)


@dataclass(frozen=True)
class Result:
    plan: AgentPlan | None
    stage: str
    reason: str
    accepted: bool = False
    fallback: bool = False


@dataclass(frozen=True)
class LocalEvidence:
    veto: Result | None = None
    requested: tuple[Operation, ...] = ()
    prohibited: tuple[Operation, ...] = ()
    ordered: bool = False
    corrected: bool = False
    clause_count: int = 0
    unresolved_clauses: int = 0
    paired_clitic: bool = False
    difficulty_preamble: bool = False
    prohibited_only: bool = False


def stop(stage: str, reason: str, code: str = "ambiguous_query", *, fallback: bool = False) -> Result:
    deny = code in ("unsupported_request", "tool_unavailable")
    plan = AgentPlan(
        goal="unsupported_request" if deny else "clarify_request",
        action="unsupported" if deny else "clarify",
        clarification_code=code,
    )
    return Result(plan, stage, reason, accepted=False, fallback=fallback)


def wire_schema(allowed: tuple, max_steps: int, image_available: bool) -> tuple[dict[str, Workflow], dict, str]:
    """Return the closed route catalogue, strict JSON Schema, and instructions for hosted calls."""
    grants = GroqProvider.permitted_tools(allowed)
    options = catalogue(grants, max_steps, image_available)
    return options, route_schema(options), instructions(options)


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _reject_constant(value):
    raise ValueError("Non-JSON numeric constant")


def decode_route(raw: bytes) -> str:
    if type(raw) is not bytes or len(raw) > MAX_WIRE_BYTES:
        raise ValueError("Invalid wire envelope")
    wire = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
    return HostedRoute.model_validate(wire).route


def _object_question(clause: str) -> bool:
    if "@" in clause:
        return False
    masked, count = _OBJECT.subn("@", clause)
    return count == 1 and bool(_VISUAL.fullmatch(masked))


def _objective(clause: str) -> Operation | None:
    clause = re.sub(r"(பொருட்கள|பொருள்கள)ை(?= |$)", r"\1்", clause)
    clause = re.sub(r"\bpadhna\b", "padho", clause)
    clause = re.sub(r"\bbhi\b", "", clause)
    decision = plan_route("auto", clause)
    if decision.selected_service:
        return {"detection": "scene", "expiry": "expiry", "ocr": "ocr"}.get(decision.selected_service)
    if decision.reason != "unclear_query":
        return None
    if TEXT.fullmatch(clause):
        return "ocr"
    if SCENE.fullmatch(clause) or _object_question(clause):
        return "scene"
    return None


def _clauses(text: str):
    start, join = 0, ""
    for cut in _SPLIT.finditer(text):
        if clause := text[start:cut.start()].strip():
            yield join, clause
        join = cut.group().strip()
        start = cut.end()
    if clause := text[start:].strip():
        yield join, clause


def _contrastive_expiry_repair(text: str) -> bool:
    """Detect bounded, single-clause date-type repairs without weakening expiry negation."""
    if any(ch in text for ch in ",;"):
        return False
    match = _CONTRAST_DATE_PREFIX.search(text)
    if not match:
        return False
    prefix = text[:match.start()]
    tail = text[match.end():].strip()
    if not tail or _SPLIT.search(prefix) or _SPLIT.search(tail):
        return False
    if _NEG.search(prefix) or _NEG.search(tail):
        return False
    return bool(_AFFIRMATIVE_EXPIRY.search(tail))


def analyze_local(query: str) -> LocalEvidence:
    """Extract hard safety vetoes and non-authoritative local structural evidence."""
    text = unicodedata.normalize("NFKC", query).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(text.replace("\n", ";").split()).strip(".?!। ")
    if not text:
        return LocalEvidence(veto=stop("semantics", "missing_query", "missing_query"))

    whole = plan_route("auto", text)
    for tag in ("injection", "privacy", "currency", "safety", "conditional", "alternative", "order"):
        if re.search(VETO[tag], text):
            if tag == "conditional":
                return LocalEvidence(veto=stop("evidence", tag))
            if tag in ("alternative", "order"):
                return LocalEvidence(veto=stop("semantics", tag, "conflicting_intents"))
            return LocalEvidence(veto=stop("policy", tag, "unsupported_request"))
    if whole.intent == "unsupported" or whole.selected_service == "currency":
        return LocalEvidence(veto=stop("policy", "unsupported", "unsupported_request"))
    if re.search(r"\b(?:once|until|provided that|only when)\b", text):
        return LocalEvidence(veto=stop("evidence", "conditional"))
    if _REF.search(text):
        return LocalEvidence(veto=stop("context", "reference"))

    paired_clitic = (
        len(re.findall(r"\S+யும்(?= |$)", text)) >= 2
        or bool(re.search(r"\S+(?:த்து|ித்து)(?= ).*\S+யும்(?= |$)", text))
    )
    if re.search(r"(?<!best )\bbefore\b|(?<!discard-)(?<!discard )\bafter\b|के पहले|முன்பு", text):
        return LocalEvidence(veto=stop("semantics", "unresolved_order", "conflicting_intents"))

    text = re.sub(r"\binstead of\b", ", do not", text)
    if any(not text[cut.end():].strip() for cut in _SPLIT.finditer(text)):
        return LocalEvidence(veto=stop("semantics", "dangling_connector"))

    # Handle mid-sentence contrastive date repair ("sell by no use by", "MFG nahi EXP",
    # "बनने की नहीं समाप्ति की तारीख") only under bounded, single-clause, zero-negation-tail checks.
    if _contrastive_expiry_repair(text):
        return LocalEvidence(
            requested=("expiry",),
            corrected=True,
            clause_count=1,
        )

    requested: list[Operation] = []
    forbidden: list[Operation] = []
    ordered = corrected = negative = difficulty = False
    clause_count = unresolved = 0

    for join, clause in _clauses(text):
        if _DIFFICULTY.search(clause):
            if _NEG.search(re.sub(r"नहीं|nahi[n]?", "", clause)):
                return LocalEvidence(veto=stop("semantics", "mixed_scope"))
            difficulty = True
            continue
        repair = bool(_REPAIR.search(clause)) or join == "बल्कि"
        if repair:
            requested.clear()
            corrected = True
            ordered = False
            clause = _REPAIR.sub("", clause).strip()
            if not clause:
                continue
        clause_count += 1
        negative = bool(_NEG.search(clause)) or (negative and join in _SHARED)
        if re.search(r"(?<!\S)no(?!\S)", clause) and requested:
            return LocalEvidence(veto=stop("semantics", "unresolved_correction"))
        restored = re.sub(r"(படி|வாசி)க்காதே", r"\1", clause)
        clean = " ".join(_NEG.sub(" ", restored).split())
        if not clean:
            return LocalEvidence(veto=stop("semantics", "unknown_negation"))
        op = _objective(clean)
        if not op and difficulty and re.fullmatch(r"(?:please )?read (?:it|this)|suna do|सुनाओ|வாசி", clean):
            op = "ocr"
        if op is None:
            if not _FILLER.fullmatch(clean):
                unresolved += 1
            continue
        if negative:
            forbidden.append(op)
        else:
            if join in _ORDER and requested:
                ordered = True
            if op not in requested:
                requested.append(op)

    if difficulty and clause_count == 0 and not requested:
        return LocalEvidence(veto=stop("semantics", "implicit_or_missing_request"))
    if not requested and not forbidden and not paired_clitic and clause_count == 1 and unresolved == 1:
        if _VAGUE_HELP.search(text):
            return LocalEvidence(veto=stop("semantics", "vague_assistance_request"))
    first = re.findall(r"\bfirst\b|पहले|முதலில்|\bpehle\b", text)
    if len(requested) > 1 and (len(first) > 1 or (first and not ordered)):
        return LocalEvidence(veto=stop("semantics", "unresolved_order", "conflicting_intents"))
    if ordered and forbidden:
        return LocalEvidence(veto=stop("semantics", "mixed_order"))
    if set(requested) & set(forbidden) or ("expiry" in requested and "ocr" in forbidden):
        return LocalEvidence(veto=stop("semantics", "contradiction", "conflicting_intents"))
    if len(requested) == 2 and ordered and tuple(requested) == ("expiry", "ocr"):
        return LocalEvidence(veto=stop("semantics", "unsupported_sequence", "conflicting_intents"))

    prohibited_only = bool(forbidden and not requested and unresolved == 0)
    return LocalEvidence(
        requested=tuple(requested),
        prohibited=tuple(dict.fromkeys(forbidden)),
        ordered=ordered,
        corrected=corrected,
        clause_count=clause_count,
        unresolved_clauses=unresolved,
        paired_clitic=paired_clitic,
        difficulty_preamble=difficulty,
        prohibited_only=prohibited_only,
    )


def _claim_objectives(label: str) -> tuple[Operation, ...]:
    base = label.removeprefix("request_image_")
    if base == "read_text_and_check_expiry":
        return ("ocr", "expiry")
    return ROUTE_OBJECTIVES.get(base, ())


async def _safe_fallback(
    ctx: PlannerContext, local: LocalEvidence, grants: tuple, settings: AgentSettings,
    limits: ExecutionLimits, end: float, reason: str,
) -> Result:
    """Only allow deterministic execution fallback when local evidence is complete and safe."""
    if local.prohibited_only:
        return stop("policy", "prohibited", "unsupported_request")
    # Never silently execute a partial fallback when multi-clause or clitic scope is unresolved.
    if local.unresolved_clauses > 0 or local.paired_clitic or not local.requested:
        return stop("semantics", reason, fallback=True)
    result = await plan_request(ctx, settings, allowed_tools=grants, paired_requests=True, deadline=end)
    if monotonic() >= end:
        return Result(None, "budget", "deadline", fallback=True)
    if not result.plan:
        return stop("semantics", reason, fallback=True)
    aligned = align_fallback(result.plan, ctx.query)
    if aligned.action not in ("execute", "request_image"):
        return Result(aligned, "fallback", reason, accepted=False, fallback=True)
    fb_ops = ROUTE_OBJECTIVES.get(aligned.goal, ())
    # Reject fallback if it omits any locally detected objective or mismatches ordered constraints.
    if set(local.requested) - set(fb_ops) or (local.ordered and not any(s.depends_on for s in aligned.steps)):
        return stop("semantics", "incomplete_fallback", fallback=True)
    if set(local.prohibited) & set(fb_ops) or ("expiry" in fb_ops and "ocr" in local.prohibited):
        return stop("policy", "prohibited", "unsupported_request", fallback=True)
    check = authorize(aligned, ctx, grants, settings, limits, end)
    if not check.plan:
        return Result(None, "budget" if check.reason in ("inference_limit", "deadline") else "authorization",
                      check.reason, fallback=True)
    return Result(check.plan, "fallback", reason, accepted=False, fallback=True)


async def propose(
    ctx: PlannerContext, raw: bytes | None, allowed: tuple, *, deadline: float,
    max_steps: int = 2, limits: ExecutionLimits = ExecutionLimits(), fresh: bool = True,
    provider_status: Literal["ok", "disabled", "timeout", "unavailable"] = "ok",
) -> Result:
    """Verify an untrusted hosted route proposal against asymmetric local safety & scope gates."""
    start = monotonic()
    try:
        ctx = PlannerContext.model_validate(vars(ctx))
        limits = ExecutionLimits.model_validate(vars(limits))
    except (TypeError, ValidationError, ValueError):
        return stop("format", "invalid_context")
    settings = AgentSettings(enabled=True, max_plan_steps=max_steps)
    end = min(deadline, start + limits.overall_timeout, start + 5.0)
    if not isfinite(deadline) or start >= end:
        return Result(None, "budget", "deadline")

    if (ctx.mode != "auto" or not ctx.query.strip() or ctx.query != ctx.approved_cloud_query
            or (ctx.image_available and fresh is not True)):
        return Result(None, "privacy", "unapproved_context")

    grants = GroqProvider.permitted_tools(allowed)
    local = analyze_local(ctx.query)
    if monotonic() >= end:
        return Result(None, "budget", "deadline")
    if local.veto is not None:
        return local.veto

    if provider_status != "ok" or raw is None:
        code = "provider_" + provider_status if provider_status != "ok" else "provider_unavailable"
        return await _safe_fallback(ctx, local, grants, settings, limits, end, code)

    try:
        label = decode_route(raw)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return await _safe_fallback(ctx, local, grants, settings, limits, end, "invalid_wire_route")

    if label == "recognize_currency":
        return stop("authorization", "disabled_currency", "tool_unavailable")

    options = catalogue(grants, max_steps, ctx.image_available)
    if label not in options:
        reason = excluded_error(label, grants, max_steps, ctx.image_available)
        if reason in ("unauthorized_tool", "plan_limit_exceeded"):
            return stop("authorization", reason, "tool_unavailable")
        if reason == "image_unavailable":
            return stop("evidence", "image_unavailable")
        return await _safe_fallback(ctx, local, grants, settings, limits, end, reason)

    flow = options[label]

    # Guidance-only proposals: preserve safe unsupported/clarify when no positive local conflict exists.
    if flow.action in ("clarify", "unsupported"):
        if (local.requested and local.unresolved_clauses == 0
                and not local.prohibited and not local.paired_clitic):
            # Local evidence positively identifies an unambiguous executable request -> reject false ambiguity/refusal.
            return await _safe_fallback(ctx, local, grants, settings, limits, end, "guidance_disagreement")
        if flow.action == "unsupported" and local.prohibited_only:
            return Result(
                AgentPlan(goal="unsupported_request", action="unsupported", clarification_code=flow.code),
                "verified", "prohibited_confirmed", accepted=True,
            )
        if flow.action == "clarify" and local.prohibited_only:
            return stop("policy", "prohibited", "unsupported_request")
        return Result(
            AgentPlan(goal=flow.goal, action=flow.action, clarification_code=flow.code),
            "verified", "guidance_accepted", accepted=True,
        )

    # Operational proposals (execute or request_image): enforce asymmetric semantic & safety checks.
    if local.prohibited_only:
        return stop("policy", "prohibited", "unsupported_request")

    claim_ops = _claim_objectives(label)
    if not claim_ops:
        return stop("semantics", "unsupported_route")

    # 1. Explicit prohibition must never be overridden.
    if set(local.prohibited) & set(claim_ops) or ("expiry" in claim_ops and "ocr" in local.prohibited):
        return stop("semantics", "prohibited_objective")

    # 2. All positively detected local objectives must be present in the proposal (no omission).
    if set(local.requested) - set(claim_ops):
        return stop("semantics", "missing_objective")

    # 3. Multi-clause or paired-clitic queries with unresolved scope cannot accept a 1-objective subset.
    if len(claim_ops) < 2 and (
        (local.clause_count >= 2 and local.unresolved_clauses >= 1) or local.paired_clitic
    ):
        return stop("semantics", "incomplete_compound_scope")

    # 4. Reject uncorroborated extra operations when local evidence already parsed a complete simpler request.
    if (local.requested and local.unresolved_clauses == 0 and not local.paired_clitic
            and set(claim_ops) - set(local.requested)):
        return stop("semantics", "extra_objective")

    # 5. Enforce detected sequential ordering and direction.
    if flow.action == "execute" and local.ordered and not flow.dependent:
        return stop("semantics", "order_mismatch")
    if (len(local.requested) == 2 and set(local.requested) == set(claim_ops)
            and tuple(local.requested) != tuple(claim_ops) and "expiry" not in claim_ops):
        return stop("semantics", "order_mismatch")

    hint = ocr_preference(ctx.query, plan_route("auto", ctx.query))
    profile = ctx.ocr_languages or ((hint,) if hint else None)
    if monotonic() >= end:
        return Result(None, "budget", "deadline")

    try:
        plan = _build_plan(flow, profile)
    except ValueError:
        return stop("authorization", "revoked", "tool_unavailable")

    check = authorize(plan, ctx, grants, settings, limits, end)
    if not check.plan:
        return Result(
            None,
            "budget" if check.reason in ("inference_limit", "deadline") else "authorization",
            check.reason,
        )
    return Result(check.plan, "verified", "consistent", accepted=True)
