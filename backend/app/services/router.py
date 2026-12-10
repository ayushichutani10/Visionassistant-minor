import logging
import re
from collections.abc import Callable
from time import perf_counter
from typing import BinaryIO

from ..schemas import AnalysisMode, Clarification, ServiceName, ServiceResult, ServiceWarning
from . import currency, detection, expiry, ocr
from .preprocessing import PreprocessedImage

logger = logging.getLogger(__name__)

SERVICE_REGISTRY: dict[ServiceName, Callable[[PreprocessedImage, str | None], ServiceResult]] = {
    "ocr": ocr.analyze,
    "currency": currency.analyze,
    "expiry": expiry.analyze,
    "detection": detection.analyze,
}

INTENT_PATTERNS: dict[ServiceName, re.Pattern[str]] = {
    "ocr": re.compile(
        r"\b(?:ocr|text|words?|writing|transcrib\w*|read aloud|what does (?:this|it) say)\b"
        r"|^read (?:this|it)(?: please)?$"
    ),
    "currency": re.compile(
        r"\b(?:currenc(?:y|ies)|bank ?notes?|money|cash|coins?|denominations?"
        r"|(?:dollar|rupee) (?:bills?|notes?))\b"
    ),
    "expiry": re.compile(
        r"\b(?:expir\w*|use by|use within|best before|sell by|past (?:its|the) date"
        r"|still (?:safe|good) to (?:eat|use))\b"
    ),
    "detection": re.compile(
        r"\b(?:objects?|in front of me|around me|what (?:can|do) you see"
        r"|what is (?:this|that) (?:item|thing)|describe (?:the|this) scene)\b"
    ),
}

CLARIFICATION_OPTIONS = "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects."


def infer_intent(query: str | None) -> ServiceName | Clarification:
    normalized = " ".join(re.findall(r"[^\W_]+", (query or "").casefold()))
    if not normalized:
        return Clarification(reason="missing_query", spoken_response=CLARIFICATION_OPTIONS)

    matches = [name for name, pattern in INTENT_PATTERNS.items() if pattern.search(normalized)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        return Clarification(
            reason="conflicting_intents",
            spoken_response=f"I heard more than one task. {CLARIFICATION_OPTIONS}",
        )
    return Clarification(
        reason="ambiguous_query",
        spoken_response=f"I could not tell what you want me to do. {CLARIFICATION_OPTIONS}",
    )


def route_analysis(
    mode: AnalysisMode, image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult | Clarification:
    if mode == "auto":
        intent = infer_intent(query)
        if isinstance(intent, Clarification):
            return intent
        service_name = intent
    else:
        service_name = "detection" if mode == "object" else mode

    started = perf_counter()
    try:
        if service_name == "currency" and SERVICE_REGISTRY[service_name] is currency.analyze:
            return currency.analyze(image, query, source=source)
        return SERVICE_REGISTRY[service_name](image, query)
    except Exception:
        logger.exception("Recognition service %s failed", service_name)
        return ServiceResult(
            service_name=service_name,
            status="error",
            warnings=[ServiceWarning(code="service_error", message="Recognition could not be completed.")],
            spoken_response="I couldn't analyze the image right now. Please try again.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )
