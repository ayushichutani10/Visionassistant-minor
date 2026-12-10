import logging
from collections.abc import Callable
from time import perf_counter
from typing import BinaryIO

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

_GUIDANCE = {
    "en": {
        "options": "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects.",
        "conflicting_intents": "I heard more than one task.",
        "unclear_query": "I could not tell what you want me to do.",
        "negated_request": "I heard what to skip. Tell me which task to perform.",
        "unsupported_request": "I cannot perform that task.",
        "unsupported_language": "I could not understand that language. Try English, Hindi, or Tamil.",
        "unsupported_ocr_language": "Text recognition currently supports English and Hindi text. Tamil text recognition is unavailable.",
    },
    "hi": {
        "options": "कृपया एक काम चुनें। मैं लिखावट पढ़ सकता हूँ, मुद्रा पहचान सकता हूँ, समाप्ति की तारीख देख सकता हूँ या वस्तुएँ पहचान सकता हूँ।",
        "conflicting_intents": "मुझे एक से अधिक काम सुनाई दिए।",
        "unclear_query": "मुझे समझ नहीं आया कि आप कौन सा काम चाहते हैं।",
        "negated_request": "मुझे समझ आया कि क्या नहीं करना है। बताइए कौन सा काम करूँ।",
        "unsupported_request": "मैं यह काम नहीं कर सकता।",
        "unsupported_ocr_language": "अभी केवल अंग्रेज़ी और हिंदी की लिखावट पढ़ी जा सकती है।",
    },
    "ta": {
        "options": "ஒரு பணியைத் தேர்ந்தெடுக்கவும். என்னால் உரையைப் படிக்கவும், பணத்தை அடையாளம் காணவும், காலாவதித் தேதியைச் சரிபார்க்கவும், பொருட்களை அடையாளம் காணவும் முடியும்.",
        "conflicting_intents": "ஒன்றுக்கு மேற்பட்ட பணிகளைக் கேட்டேன்.",
        "unclear_query": "எந்தப் பணியைச் செய்ய வேண்டும் என்று புரியவில்லை.",
        "negated_request": "எதைச் செய்ய வேண்டாம் என்று புரிந்தது. செய்ய வேண்டிய பணியைச் சொல்லுங்கள்.",
        "unsupported_request": "இந்தப் பணியை என்னால் செய்ய முடியாது.",
        "unsupported_ocr_language": "இப்போது ஆங்கிலம் மற்றும் இந்தி உரையைப் படிக்க முடியும். தமிழ் உரையைப் படிக்கும் வசதி இன்னும் இல்லை.",
    },
}


def clarify_route(decision: RoutingMetadata) -> Clarification:
    language = decision.language
    messages = _GUIDANCE.get(language, _GUIDANCE["en"])
    prefix = messages.get(decision.reason, "")
    if decision.reason == "missing_query":
        reason = "missing_query"
    elif decision.reason == "conflicting_intents":
        reason = "conflicting_intents"
    else:
        reason = "ambiguous_query"
    return Clarification(reason=reason, spoken_response=" ".join(filter(None, (prefix, messages["options"]))))


def infer_intent(query: str | None) -> ServiceName | Clarification:
    decision = plan_route("auto", query)
    return decision.selected_service or clarify_route(decision)


def service_enabled(service_name: ServiceName) -> bool:
    """Capability policy for callers planning work before model execution."""
    return service_name in SERVICE_REGISTRY and (
        service_name != "currency" or currency.load_currency_settings().enabled
    )


def route_analysis(
    mode: AnalysisMode, image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult | Clarification:
    return execute_route(plan_route(mode, query), image, query, source=source)


def execute_route(
    decision: RoutingMetadata, image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult | Clarification:
    service_name = decision.selected_service
    if service_name is None:
        return clarify_route(decision)

    started = perf_counter()
    try:
        if not service_enabled(service_name):
            # Currency owns its feature flag and uses the same disabled response for every caller.
            if service_name == "currency":
                return currency.analyze(image, query, source=source)
            raise LookupError("Selected recognition service is unavailable")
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
