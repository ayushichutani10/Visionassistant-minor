"""Offline query interpretation, independent of model loading and execution."""

import re
import unicodedata

from typing import Literal

from ..schemas import AnalysisMode, QueryLanguage, RoutingMetadata
from .query_rules import (
    A22_LANGUAGE_RULES,
    A22_ROMANIZED_MARKERS,
    LANGUAGE_RULES,
    ROMANIZED_MARKERS,
)

RuleVersion = Literal["g2.2", "a22"]

INTENT_SERVICES = {
    "object_detection": "detection",
    "scene_description": "detection",
    "text_recognition": "ocr",
    "currency_recognition": "currency",
    "expiry_recognition": "expiry",
}
_MODE_INTENTS = {
    "object": "object_detection", "ocr": "text_recognition",
    "currency": "currency_recognition", "expiry": "expiry_recognition",
}


def _phrase(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\S)(?:{pattern})(?!\S)")


_RULES = {
    language: [(intent, weight, _phrase(pattern)) for intent, weight, pattern in entries]
    for language, entries in LANGUAGE_RULES.items()
}
_MARKERS = {language: _phrase(pattern) for language, pattern in ROMANIZED_MARKERS.items()}
_A22_RULES = {
    language: [(intent, weight, _phrase(pattern)) for intent, weight, pattern in entries]
    for language, entries in A22_LANGUAGE_RULES.items()
}
_A22_MARKERS = {language: _phrase(pattern) for language, pattern in A22_ROMANIZED_MARKERS.items()}
_CONNECTORS = re.compile(
    r"(?<!\S)(and then|and|or|but|then|instead|और|या|लेकिन|बल्कि|फिर|மற்றும்|அல்லது|ஆனால்|பிறகு|lekin|phir|aur|aana|apram|appuram)(?!\S)"
)
_SHARED_SCOPE = {"and", "or", "और", "या", "மற்றும்", "அல்லது", "aur"}
_NEGATIVE_START = re.compile(r"^(?:(?:please|can you|could you|would you) )*(?:do not|don t|dont|never|no need to|skip|ignore|not)(?: |$)")
_NEGATIVE_WORD = _phrase(r"मत|नहीं पढ़ो|नहीं पढ़ना|வேண்டாம்|படிக்காதே|வாசிக்காதே|pannadhe|pannatha|vendam|mat|nahi padho|nahin padho")
_TAMIL_READ = _phrase(
    r"(?:read|scan|transcribe|ocr) (?:the |this )?(?:text in tamil|tamil(?: text| script| writing)?)"
    r"|tamil (?:text|script|writing|ocr)|தமிழ் (?:எழுத்தைப்|எழுத்தை|உரையைப்|உரையை) (?:படி|வாசி)"
    r"|tamil (?:text )?(?:padi|vaasi)"
)


_WAKE_PREFIX = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay)\s+vision(?:\s+assistant)?|vision\s+assistant|vision|"
    r"हे\s*वि(?:ज\u093c?|ज़)न|ஹே\s*விஷன்|ஏய்\s*விஷன்)(?:[\s,.:;!?-]+|$)",
    re.I | re.U,
)


def _normalize(query: str | None) -> tuple[str, list[tuple[str, bool]]]:
    source = unicodedata.normalize("NFKC", query or "").casefold()
    # Removing formatting controls keeps Indic joiners from breaking script words.
    source = "".join(char for char in source if unicodedata.category(char) != "Cf")
    stripped = _WAKE_PREFIX.sub("", source.strip(), count=1).strip()
    if stripped:
        source = stripped
    # A line break or sentence/list boundary is a possible change of task.
    pieces = re.split(r"[.!?;।॥,！？\n\r]+", source)
    normalized = []
    for piece in pieces:
        words = "".join(char if unicodedata.category(char)[0] in "LMN" else " " for char in piece)
        parts = _CONNECTORS.split(" ".join(words.split()))
        for index in range(0, len(parts), 2):
            if clause := parts[index].strip():
                normalized.append((clause, index > 0 and parts[index - 1] in _SHARED_SCOPE))
    return " ".join(clause for clause, _ in normalized), normalized


def _script_language(query: str) -> tuple[set[str], bool]:
    scripts = set()
    other = False
    for char in query:
        if not unicodedata.category(char).startswith("L"):
            continue
        code = ord(char)
        if 0x0900 <= code <= 0x097F:
            scripts.add("hi")
        elif 0x0B80 <= code <= 0x0BFF:
            scripts.add("ta")
        elif unicodedata.name(char, "").startswith("LATIN "):
            scripts.add("latin")
        else:
            other = True
    return scripts, other


def _language(normalized: str, evidence: set[str], markers: dict[str, re.Pattern[str]] = _MARKERS) -> QueryLanguage:
    scripts, other = _script_language(normalized)
    native = scripts & {"hi", "ta"}
    romanized = {lang for lang, pattern in markers.items() if pattern.search(normalized)} | (
        evidence & {"hinglish", "tanglish"}
    )
    varieties = native | romanized
    if len(varieties) > 1 or (native and "latin" in scripts):
        return "mixed"
    if "hi" in native:
        return "hi"
    if "ta" in native:
        return "ta"
    if "hinglish" in romanized:
        return "hinglish"
    if "tanglish" in romanized:
        return "tanglish"
    if other:
        return "mixed" if "en" in evidence else "unsupported"
    return "en" if "latin" in scripts and evidence else "unknown"


def plan_route(
    mode: AnalysisMode,
    query: str | None = None,
    *,
    rule_version: RuleVersion = "g2.2",
) -> RoutingMetadata:
    active_rules = _A22_RULES if rule_version == "a22" else _RULES
    active_markers = _A22_MARKERS if rule_version == "a22" else _MARKERS
    normalized, clauses = _normalize(query)
    scores = {}
    languages = set()
    negated = False
    tamil_read = False
    negative_scope = False
    for clause, shared_scope in clauses:
        local_scores = {}
        for language, rules in active_rules.items():
            for intent, weight, pattern in rules:
                if pattern.search(clause):
                    languages.add(language)
                    local_scores[intent] = max(weight, local_scores.get(intent, 0))
        negative_scope = bool(_NEGATIVE_START.search(clause) or _NEGATIVE_WORD.search(clause)
                              or (shared_scope and negative_scope))
        if negative_scope:
            negated = True
            continue
        if _TAMIL_READ.search(clause):
            tamil_read = True
            local_scores["text_recognition"] = 2
        # A weak reading cue inside a positively identified expiry or money task
        # is contextual. An independent clause or explicit reading action survives.
        if local_scores.get("text_recognition") == 1 and any(
            local_scores.get(kind) == 2 for kind in ("expiry_recognition", "currency_recognition")
        ):
            del local_scores["text_recognition"]
        # In A22+: a weak currency cue (e.g. "this bill") inside an explicit receipt/bill
        # reading task refers to a financial receipt/invoice, not a currency note.
        if rule_version == "a22" and local_scores.get("currency_recognition") == 1 and local_scores.get("text_recognition") == 2:
            del local_scores["currency_recognition"]
        # In A22+: an explicit currency query in the same clause (e.g. "Which note am I holding?")
        # should route to the dedicated currency classifier rather than conflict with generic hand/scene phrasing.
        if rule_version == "a22" and local_scores.get("currency_recognition") == 2:
            local_scores.pop("scene_description", None)
            local_scores.pop("object_detection", None)
        for intent, weight in local_scores.items():
            scores[intent] = max(weight, scores.get(intent, 0))

    language = _language(normalized, languages, active_markers)
    if mode != "auto":
        intent = _MODE_INTENTS[mode]
        return RoutingMetadata(intent=intent, selected_service=INTENT_SERVICES[intent],
                               reason="explicit_mode", language=language)
    if not normalized:
        return RoutingMetadata(intent="ambiguous", reason="missing_query", language=language, ambiguous=True)
    if "unsupported" in scores:
        return RoutingMetadata(intent="unsupported", reason="unsupported_request", language=language)

    positive = {intent for intent in INTENT_SERVICES if intent in scores}
    services = {INTENT_SERVICES[intent] for intent in positive}
    if len(services) == 1:
        # Two object-related intents can share one inference call.
        intent = max(positive, key=lambda name: (scores[name], name == "scene_description"))
        return RoutingMetadata(intent=intent, selected_service=INTENT_SERVICES[intent],
                               reason="matched_intent", language=language,
                               preferred_ocr_language="ta" if tamil_read and intent == "text_recognition" else None)
    if len(services) > 1:
        return RoutingMetadata(intent="ambiguous", reason="conflicting_intents", language=language, ambiguous=True)
    if "help" in scores:
        return RoutingMetadata(intent="help", reason="help", language=language)
    if language == "unsupported":
        return RoutingMetadata(intent="unsupported", reason="unsupported_language", language=language)
    return RoutingMetadata(intent="ambiguous", reason="negated_request" if negated else "unclear_query",
                           language=language, ambiguous=True)


def plan_route_v2(mode: AnalysisMode, query: str | None = None) -> RoutingMetadata:
    """Versioned A22/A23 intent router for live runtime without altering frozen G2.2 replays."""
    return plan_route(mode, query, rule_version="a22")
