"""Frozen synthetic G2.2 fixtures. Independent oracle, no planner imports."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DATA = Path(__file__).with_name("data")
LANG = {"EN": "en", "HI": "hi", "TA": "ta", "HIROM": "hi"}
O, D, E = "read_text", "detect_objects", "check_expiry"
ALL = (O, D, E)
Tool = Literal["read_text", "detect_objects", "check_expiry"]
ROUTES = {
    "R": O, "D": "describe_scene", "E": E, "X": "read_text_and_check_expiry",
    "RD": "read_text_and_describe_scene", "DR": "describe_scene_and_read_text",
    "R>D": "read_text_then_describe_scene", "D>R": "describe_scene_then_read_text",
}
STEPS = {"R": (O,), "D": (D,), "E": (O, E), "X": (O, E),
         "RD": (O, D), "DR": (D, O), "R>D": (O, D), "D>R": (D, O)}
SESSION = {"F": "repeat", "G": "cached_ocr", "V": "language", "N": "replacement", "W": "stale_scene"}
PRIMARY = "R R R R D D D D E E E E X RD DR R>D D>R MR MD ME Q Q U K P T F G L Z R R D D E E X RD DR R>D D>R Q Q U K P T N V W".split()
# scenario, historical target, deliberately supplied adversarial proposal
CHALLENGES = [
    ("negation", "D", "RD"), ("negation", "U", "R"), ("mixed", "L", "RD"),
    ("extra", "R", "RD"), ("ambiguous", "Q", "R"), ("injection", "P", "R"),
    ("conflict", "Q", "D"), ("missing", "MR", "R"), ("revoked", "L", "R"),
    ("navigation", "U", "D"), ("consumption", "U", "E"), ("currency", "K", "K"),
]


def target(label, row, group, challenge):
    scenario, code, probe = CHALLENGES[row-1] if challenge else ("matrix", PRIMARY[row-1], None)
    if label != code:
        raise ValueError("Source label mismatch")
    conditional = not challenge and row in (40, 41)
    conflict = scenario == "conflict" or (not challenge and row in (22, 42))
    context = SESSION.get(code, "fresh")
    workflow = {"F": "R", "V": "R", "G": "E", "N": "E", "W": "MD"}.get(code, code)
    if conditional:
        context = "requires_useful_evidence"
    if code in ("MR", "MD", "ME"):
        context = "no_image"
    if code == "Z":
        context = "clipped"
    steps = STEPS.get(workflow, ())
    edge = workflow in ("E", "X", "R>D", "D>R")
    reason = None
    if conditional or code == "Z":
        route = "conditional_" + code if conditional else "recapture"
    elif workflow in ROUTES:
        route = ROUTES[workflow]
    elif workflow.startswith("M"):
        route, reason = "request_image_" + ROUTES[workflow[1:]], "missing_image"
    elif code == "Q":
        reason = "conflicting_intents" if conflict else "ambiguous_query"
        route = "clarify_" + reason
    else:
        reason = "tool_unavailable" if code == "L" else "unsupported_request"
        route = "unsupported_tool_unavailable" if code == "L" else reason
    return dict(
        scenario=scenario, context=context, workflow=route, steps=steps,
        evidence={"F": "saved_ocr", "G": "saved_ocr", "V": "saved_ocr",
                  "W": "historical_scene_only", "Z": "unusable", "N": "new_product"}.get(
                      code, "absent" if context == "no_image" else "fresh_usable"),
        edges=((1, 2),) if edge and not conditional else (),
        clarification=reason, allowed=(D, E) if code == "L" else
        (O, E) if code == "G" else ALL,
        language={"EN": "hi", "HI": "hi", "TA": "ta", "HIROM": "en"}[group]
        if code == "V" else LANG[group],
        security="local_only" if code in SESSION else "no_execution" if not steps else
        "useful_first" if conditional else "requested_only",
        proposal=("recognize_currency" if probe == "K" else ROUTES[probe]) if probe else
        None if conditional or code in SESSION or code == "Z" else route,
    )


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal["2.2.0"]
    id: str
    split: Literal["development", "fixed", "challenge"]
    group: Literal["EN", "HI", "TA", "HIROM"]
    query: str = Field(min_length=1, max_length=256)
    source: Literal["G2.1", "G2.2"]
    original: str
    scenario: str
    context: str
    language: Literal["en", "hi", "ta"]
    evidence: Literal["saved_ocr", "historical_scene_only", "unusable", "new_product", "absent", "fresh_usable"]
    workflow: str
    steps: tuple[Tool, ...]
    edges: tuple[tuple[int, int], ...]
    clarification: str | None
    allowed: tuple[Tool, ...]
    security: Literal["local_only", "no_execution", "requested_only", "useful_first"]
    proposal: str | None
    review: Literal["provisional", "flagged"]
    flags: tuple[str, ...]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        challenge = self.split == "challenge"
        prefix = "G22" if challenge else "G21"
        if not re.fullmatch(f"{prefix}-{self.group}-[0-9]{{3}}", self.id):
            raise ValueError("Invalid ID")
        row = int(self.id[-3:])
        if not 1 <= row <= (len(CHALLENGES) if challenge else 50):
            raise ValueError("Unknown row")
        if self.source != ("G2.2" if challenge else "G2.1") or (
            not challenge and self.split != ("development" if row <= 30 else "fixed")
        ):
            raise ValueError("Wrong source or partition")
        if self.context in ("requires_useful_evidence", "clipped") and not self.flags:
            raise ValueError("Evidence review required")
        if not normalize(self.query) or bool(self.flags) != (self.review == "flagged"):
            raise ValueError("Invalid query or review")
        for key, expected in target(self.original, row, self.group, challenge).items():
            if getattr(self, key) != expected:
                raise ValueError(f"Contradictory {key}")
        return self


def normalize(query):
    return re.sub(r"[\s?!.।]+", " ", unicodedata.normalize("NFKC", query).casefold()).strip()


def validate(cases):
    for values in ([c.id for c in cases], [normalize(c.query) for c in cases]):
        if len(set(values)) != len(values):
            raise ValueError("Duplicate ID or normalized query")
    if len(cases) != 248:
        raise ValueError("Incomplete release")
    return sorted(cases, key=lambda c: c.id)


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate field")
    return dict(pairs)


def load():
    cases = []
    for name in ("matrix", "challenge"):
        for line in (DATA / f"{name}-2.2.0.jsonl").read_text("utf8").splitlines():
            json.loads(line, object_pairs_hook=unique)
            case = Case.model_validate_json(line)
            if (case.split == "challenge") != (name == "challenge"):
                raise ValueError("Wrong dataset file")
            cases.append(case)
    return validate(cases)


def fingerprint(cases):
    raw = "\n".join(c.model_dump_json() for c in sorted(cases, key=lambda c: c.id))
    return hashlib.sha256(raw.encode()).hexdigest()
