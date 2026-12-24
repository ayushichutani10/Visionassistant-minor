import logging
from collections.abc import Callable
from time import perf_counter
from typing import BinaryIO

from ..language import ROUTER_GUIDANCE, Language, inferred_language, message
from ..schemas import AnalysisMode, Clarification, RoutingMetadata, ServiceName, ServiceResult, ServiceWarning
from . import currency, detection, expiry, ocr
from .preprocessing import PreprocessedImage
from .query_intents import plan_route

logger = logging.getLogger(__name__)

SERVICE_REGISTRY: dict[ServiceName, Callable[[PreprocessedImage, str | None], ServiceResult]] = {
    "ocr": ocr.analyze,
    "currency": currency.analyze,
    "expiry": expiry.analyze,
    "detection": detection.analyze,
}

def clarify_route(decision: RoutingMetadata, language: Language | None = None) -> Clarification:
    messages = ROUTER_GUIDANCE[language or inferred_language(decision.language)]
    prefix = messages.get(decision.reason, "")
    if decision.reason == "missing_query":
        reason = "missing_query"
    elif decision.reason == "conflicting_intents":
        reason = "conflicting_intents"
    else:
        reason = "ambiguous_query"
    return Clarification(reason=reason, spoken_response=" ".join(filter(None, (prefix, messages["options"]))))


def infer_intent(query: str | None) -> ServiceName | Clarification:
    decision = plan_route("auto", query, rule_version="a22")
    return decision.selected_service or clarify_route(decision)


def service_enabled(service_name: ServiceName) -> bool:
    """Capability policy for callers planning work before model execution."""
    return service_name in SERVICE_REGISTRY and (
        service_name != "currency" or currency.load_currency_settings().enabled
    )


def route_analysis(
    mode: AnalysisMode, image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult | Clarification:
    return execute_route(plan_route(mode, query, rule_version="a22"), image, query, source=source)


def execute_route(
    decision: RoutingMetadata, image: PreprocessedImage, query: str | None = None, *,
    source: BinaryIO | None = None, language: Language | None = None,
    ocr_languages: tuple[Language, ...] | None = None,
) -> ServiceResult | Clarification:
    service_name = decision.selected_service
    if service_name is None:
        return clarify_route(decision, language)

    started = perf_counter()
    try:
        if not service_enabled(service_name):
            # Currency owns its feature flag and uses the same disabled response for every caller.
            if service_name == "currency":
                return currency.analyze(image, query, source=source)
            raise LookupError("Selected recognition service is unavailable")
        if service_name == "currency" and SERVICE_REGISTRY[service_name] is currency.analyze:
            return currency.analyze(image, query, source=source)
        ocr_languages = ocr_languages or (
            (decision.preferred_ocr_language,) if decision.preferred_ocr_language else None
        )
        if ocr_languages:
            if service_name == "ocr" and SERVICE_REGISTRY[service_name] is ocr.analyze:
                return ocr.analyze(image, query, languages=ocr_languages)
            if service_name == "expiry" and SERVICE_REGISTRY[service_name] is expiry.analyze:
                return expiry.analyze(image, query, languages=ocr_languages)
        return SERVICE_REGISTRY[service_name](image, query)
    except ocr.OCRReaderCapacityError:
        logger.warning("OCR reader capacity exhausted for %s", service_name)
        detail = message(language or "en", "service_busy")
        return ServiceResult(
            service_name=service_name, status="error",
            warnings=[ServiceWarning(code="service_busy", message=detail)],
            spoken_response=detail, processing_time_ms=(perf_counter() - started) * 1000,
        )
    except ocr.MissingOCRWeights:
        logger.warning("OCR language data unavailable for %s", service_name)
        detail = message(language or "en", "ocr_weights_unavailable")
        return ServiceResult(
            service_name=service_name, status="error",
            warnings=[ServiceWarning(code="ocr_weights_unavailable", message=detail)],
            spoken_response=detail, processing_time_ms=(perf_counter() - started) * 1000,
        )
    except Exception as exc:
        logger.error("Recognition service %s failed (%s)", service_name, type(exc).__name__)
        return ServiceResult(
            service_name=service_name,
            status="error",
            warnings=[ServiceWarning(code="service_error", message="Recognition could not be completed.")],
            spoken_response="I couldn't analyze the image right now. Please try again.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )
