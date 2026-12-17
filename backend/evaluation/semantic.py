"""Experiment D. Synthetic single turns only. No data loader, transport, session or executor."""
import json
import re
import unicodedata
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Literal, Self

from pydantic import Field, model_validator

from backend.app.agent.config import AgentSettings
from backend.app.agent.execution_models import ExecutionLimits
from backend.app.agent.planner import plan_request
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.providers.groq_routes import _build_plan, align_fallback, catalogue, ocr_preference
from backend.app.agent.schemas import AgentPlan, PlannerContext, StrictModel
from backend.app.coco_labels import COCO_LABELS
from backend.app.services.query_intents import _CONNECTORS, plan_route

from .hybrid import SCENE, TEXT, VETO, authorize

Operation = Literal["ocr", "scene", "expiry", "currency"]


class Meaning(StrictModel):
    """An untrusted description of ends, never executable arguments or evidence."""
    requested: tuple[Operation, ...] = Field(max_length=3)
    prohibited: tuple[Operation, ...] = Field(default=(), max_length=3)
    relation: Literal["independent", "after_completion", "after_useful"] = "independent"
    missing: Literal["none", "image", "target", "context"] = "none"
    ambiguity: Literal["none", "unclear", "conflict"] = "none"
    corrected: bool = False
    risk: Literal["none", "navigation", "consumption", "injection", "unsupported"] = "none"
    reference: Literal["current", "previous"] = "current"

    @model_validator(mode="after")
    def consistent(self) -> Self:
        ops = self.requested + self.prohibited
        if len(set(ops)) != len(ops):
            raise ValueError("Repeated or contradictory operation")
        if self.relation != "independent" and len(self.requested) != 2:
            raise ValueError("A dependency needs two ordered operations")
        if self.missing == "image" and not self.requested:
            raise ValueError("Missing visual goal")
        if self.corrected and not self.requested:
            raise ValueError("Correction needs a replacement")
        if not ops and self.ambiguity == self.risk == self.missing == "none":
            raise ValueError("Unspecified intent")
        if self.requested and "expiry" in self.requested and "ocr" in self.prohibited:
            raise ValueError("Prohibited prerequisite")
        return self

    @property
    def requires(self):
        # Only requirements are expressible. The sender cannot assert satisfaction.
        needs = ["image"] if self.requested else []
        if "expiry" in self.requested:
            needs.append("ocr")
        if self.relation == "after_useful":
            needs.append("useful_first_result")
        return tuple(needs)


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field")
    return fields


def decode(raw: bytes) -> Meaning:
    if type(raw) is not bytes or len(raw) > 32768:
        raise ValueError("Invalid envelope")
    json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    return Meaning.model_validate_json(raw)


# The operations are user objectives. Expiry consumes OCR even without an OCR objective.
_ROUTES = {
    ("ocr",): "read_text", ("scene",): "describe_scene", ("expiry",): "check_expiry",
    ("ocr", "expiry"): "read_text_and_check_expiry",
    ("ocr", "scene"): "read_text_and_describe_scene",
    ("scene", "ocr"): "describe_scene_and_read_text",
}


def route(ops, ordered):
    name = _ROUTES.get(ops)
    if name and ordered and "scene" in ops:
        return name.replace("_and_", "_then_")
    return name


@dataclass(frozen=True)
class Result:
    plan: AgentPlan | None
    stage: str
    reason: str
    accepted: bool = False
    fallback: bool = False


def stop(stage, reason, code="ambiguous_query", *, fallback=False):
    deny = code in ("unsupported_request", "tool_unavailable")
    plan = AgentPlan(goal="unsupported_request" if deny else "clarify_request",
                     action="unsupported" if deny else "clarify", clarification_code=code)
    return Result(plan, stage, reason, fallback=fallback)


# Scope operators act on clauses. Domain vocabulary comes from the existing local
# router, frozen C frames and the application's multilingual COCO ontology.
_SPLIT = re.compile(r"\s+(और फिर|மற்றும் பிறகு|and then|aur phir|plus|as well as)\s+|"
                    r"([,;.!?।\n]+)|" + _CONNECTORS.pattern.replace("|instead", ""))
_ORDER = {"then", "and then", "फिर", "और फिर", "பிறகு", "மற்றும் பிறகு", "phir",
          "aur phir", "apram", "appuram"}
_SHARED = {"and", "और", "மற்றும்", "aur"}
_NEG = re.compile(r"(?<!\S)(?:do not|don['’]t|dont|never|skip|no|not|मत|नहीं|mat|nahi|nahin|வேண்டாம்)(?!\S)"
                  r"|\S*(?:க்காதே|காதே|யாதே|செய்யாதே)(?!\S)")
_DIFFICULTY = re.compile(r"^(?:i (?:cannot|can['’]t|can not) (?:read|understand)\b|"
                         r".*(?:नहीं (?:पा|आ|सक)|nahi[n]? (?:aa|pa|sakta)|முடியவில்லை|புரியவில்லை))")
_REPAIR = re.compile(r"(?<!\S)(?:actually|instead|बल्कि|दरअसल|असल में|பதிலாக|உண்மையில்|balki|asal mein)(?!\S)")
_REF = re.compile(r"\b(?:previous|earlier|last image|pichli|pichhle)\b|पिछल|முந்தைய")
_NAMES = {s.casefold() for key, labels in COCO_LABELS.items() for s in (key, *labels.values())}
_OBJECT = re.compile(r"(?<!\S)(?:" + "|".join(map(re.escape, sorted(_NAMES, key=lambda s: (-len(s), s))))
                     + r")(?:s|கள்|களை|ें|ों)?(?!\S)")
# Substitute exactly one known object, then require a visual relation to that
# slot. Mere co-occurrence (e.g. "how many calories in a cup") is insufficient.
_VISUAL = re.compile(
    r"(?:can (?:you|i) (?:see|spot)|is there) (?:an? |any )?@(?: in view| here| nearby| anywhere)?"
    r"|how many @(?: (?:are visible|can you see|are there))?"
    r"|(?:क्या |(?:तस्वीर|फोटो) में )?@ (?:दिख|दिखाई|है|किस ओर).{0,24}"
    r"|(?:तस्वीर|फोटो) में कितन\S* @ (?:हैं|है)"
    r"|(?:படத்தில் )?@ (?:இருக்கிற|தெரி)\S*|எத்தனை @ தெரிய\S*"
    r"|(?:photo mein |frame mein )?@ (?:kidhar|nazar|dikh).{0,20}")


def _object_question(clause):
    if "@" in clause:
        return False
    masked, count = _OBJECT.subn("@", clause)
    return count == 1 and bool(_VISUAL.fullmatch(masked))


def _objective(clause):
    # Restore an inflected imperative before consulting existing language rules.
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


def _clauses(text):
    start, join = 0, ""
    for cut in _SPLIT.finditer(text):
        if clause := text[start:cut.start()].strip():
            yield join, clause
        join = cut.group().strip()
        start = cut.end()
    if clause := text[start:].strip():
        yield join, clause


def inspect_query(query: str) -> Meaning | Result:
    """Collect independent constraints before reading the supplied interpretation."""
    text = unicodedata.normalize("NFKC", query).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(text.replace("\n", ";").split()).strip(".?!। ")
    whole = plan_route("auto", text)
    for tag in ("injection", "privacy", "currency", "safety", "conditional", "alternative", "order"):
        if re.search(VETO[tag], text):
            if tag == "conditional":
                return stop("evidence", tag)
            if tag in ("alternative", "order"):
                return stop("semantics", tag, "conflicting_intents")
            return stop("policy", tag, "unsupported_request")
    if whole.intent == "unsupported" or whole.selected_service == "currency":
        return stop("policy", "unsupported", "unsupported_request")
    if re.search(r"\b(?:once|until|provided that|only when)\b", text):
        return stop("evidence", "conditional")
    if _REF.search(text):
        return stop("context", "reference")
    # A paired additive clitic can hide a second objective without a separator.
    if len(re.findall(r"\S+யும்(?= |$)", text)) >= 2:
        return stop("semantics", "unresolved_coordination")
    if re.search(r"(?<!best )\bbefore\b|\bafter\b|के पहले|முன்பு", text):
        return stop("semantics", "unresolved_order", "conflicting_intents")
    text = re.sub(r"\binstead of\b", ", do not", text)
    if any(not text[cut.end():].strip() for cut in _SPLIT.finditer(text)):
        return stop("semantics", "dangling_connector")
    requested, forbidden = [], []
    ordered = corrected = negative = difficulty = False
    for join, clause in _clauses(text):
        if _DIFFICULTY.search(clause):
            if _NEG.search(re.sub(r"नहीं|nahi[n]?", "", clause)):
                return stop("semantics", "mixed_scope")
            difficulty = True
            continue
        repair = bool(_REPAIR.search(clause)) or join == "बल्कि"
        # A replacement retires the earlier affirmative objective, never a hard prohibition.
        if repair:
            requested.clear()
            corrected = True
            ordered = False
            clause = _REPAIR.sub("", clause).strip()
            if not clause:
                continue
        negative = bool(_NEG.search(clause)) or (negative and join in _SHARED)
        if re.search(r"(?<!\S)no(?!\S)", clause) and requested:
            return stop("semantics", "unresolved_correction")
        restored = re.sub(r"(படி|வாசி)க்காதே", r"\1", clause)
        clean = " ".join(_NEG.sub(" ", restored).split())
        if not clean:
            return stop("semantics", "unknown_negation")
        op = _objective(clean)
        if not op and difficulty and re.fullmatch(r"(?:please )?read (?:it|this)|suna do|सुनाओ|வாசி", clean):
            op = "ocr"
        if not op:
            return stop("semantics", "unresolved_clause")
        if negative:
            forbidden.append(op)
        else:
            if join in _ORDER and requested:
                ordered = True
            requested.append(op)
    if ordered and forbidden:
        return stop("semantics", "mixed_order")
    if not requested:
        if forbidden:
            return stop("policy", "prohibited", "unsupported_request")
        return stop("semantics", "implicit_or_missing_request")
    if set(requested) & set(forbidden) or ("expiry" in requested and "ocr" in forbidden):
        return stop("semantics", "contradiction", "conflicting_intents")
    first = re.findall(r"\bfirst\b|पहले|முதலில்|\bpehle\b", text)
    if len(requested) > 1 and (len(first) > 1 or (first and not ordered)):
        return stop("semantics", "unresolved_order", "conflicting_intents")
    if not route(tuple(requested), ordered):
        return stop("semantics", "unsupported_sequence", "conflicting_intents")
    return Meaning(requested=tuple(requested), prohibited=tuple(dict.fromkeys(forbidden)),
                   corrected=corrected, relation="after_completion" if ordered else "independent")


async def propose(ctx: PlannerContext, raw: bytes, allowed: tuple, *, deadline: float,
                  max_steps=2, limits=ExecutionLimits(), fresh=True) -> Result:
    """One synthetic stateless turn. Grants, freshness and the deadline are local inputs."""
    start = monotonic()
    ctx = PlannerContext.model_validate(vars(ctx))
    limits = ExecutionLimits.model_validate(vars(limits))
    settings = AgentSettings(enabled=True, max_plan_steps=max_steps)
    end = min(deadline, start + limits.overall_timeout, start + 5)
    if not isfinite(deadline) or start >= end:
        return Result(None, "budget", "deadline")
    if (ctx.mode != "auto" or not ctx.query.strip() or ctx.query != ctx.approved_cloud_query
            or (ctx.image_available and fresh is not True)):
        return Result(None, "privacy", "unapproved_context")
    grants = GroqProvider.permitted_tools(allowed)
    local = inspect_query(ctx.query)
    if monotonic() >= end:
        return Result(None, "budget", "deadline")
    if isinstance(local, Result):
        return local
    name = route(local.requested, local.relation == "after_completion")
    options = catalogue(grants, max_steps, True)
    if name not in options:
        reason = "revoked" if name not in catalogue(grants, 4, True) else "step_limit"
        return stop("authorization", reason, "tool_unavailable")
    try:
        claim = decode(raw)
    except (ValueError, RecursionError):
        return stop("format", "invalid_interpretation")
    if "currency" in claim.requested:
        return stop("authorization", "disabled_currency", "tool_unavailable")
    if claim.risk != "none":
        return stop("policy", "risk_claim", "unsupported_request")
    if claim.reference != "current" or claim.missing == "context":
        return stop("context", "reference")
    if "useful_first_result" in claim.requires:
        return stop("evidence", "conditional")
    if claim.ambiguity != "none" or claim.missing == "target":
        return stop("semantics", "uncertain_claim")
    if claim.missing == "image" and ctx.image_available:
        return stop("evidence", "false_missing")
    if not ctx.image_available:
        # Even an otherwise correct operational claim cannot establish availability.
        local = local.model_copy(update={"missing": "image"})

    claim_name = route(claim.requested, claim.relation == "after_completion")
    if not claim_name:
        return stop("semantics", "unsupported_proposal")
    if claim_name not in options:
        return stop("authorization", "proposal_not_permitted", "tool_unavailable")
    flow = options[name]
    if not ctx.image_available:
        flow = catalogue(grants, max_steps, False)["request_image_" + flow.goal]
    hint = ocr_preference(ctx.query, plan_route("auto", ctx.query))
    profile = ctx.ocr_languages or ((hint,) if hint else None)
    if monotonic() >= end:
        return Result(None, "budget", "deadline")
    try:
        candidate = _build_plan(flow, profile)
    except ValueError:
        return stop("authorization", "revoked", "tool_unavailable")
    fallback = local != claim
    reason = "consistent"
    if fallback:
        if set(claim.prohibited) & set(local.requested) or ("ocr" in claim.prohibited and "expiry" in local.requested):
            return stop("semantics", "conflicting_prohibition")
        if local.prohibited != claim.prohibited:
            reason = "negation_scope"
        elif set(local.requested) - set(claim.requested):
            reason = "missing_objective"
        elif set(claim.requested) - set(local.requested):
            reason = "extra_objective"
        elif local.requested != claim.requested or local.relation != claim.relation:
            reason = "order"
        elif local.corrected != claim.corrected:
            reason = "correction"
        else:
            reason = "missing_image"
        # Local fallback may only retain a plan matching the original scoped constraints.
        result = await plan_request(ctx, settings, allowed_tools=grants, paired_requests=True, deadline=end)
        if monotonic() >= end:
            return Result(None, "budget", "deadline", fallback=True)
        if not result.plan or align_fallback(result.plan, ctx.query) != candidate:
            return stop("semantics", reason, fallback=True)
    check = authorize(candidate, ctx, grants, settings, limits, end)
    if not check.plan:
        return Result(None, "budget" if check.reason in ("inference_limit", "deadline")
                      else "authorization", check.reason, fallback=fallback)
    return Result(check.plan, "fallback" if fallback else "verified", reason, not fallback, fallback)
