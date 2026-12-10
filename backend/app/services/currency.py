import logging
from functools import cache
from threading import Lock
from time import perf_counter
from typing import BinaryIO, Literal

from ..config import CurrencySettings, load_currency_settings
from ..schemas import CurrencyResult, ServiceResult, ServiceWarning
from ._placeholder import unavailable_result
from .currency_model import CurrencyClassifier, ModelUnavailable, Prediction
from .preprocessing import PreprocessedImage

logger = logging.getLogger(__name__)
AMBIGUITY_MARGIN = 0.10
_classifier_lock = Lock()
Language = Literal["en", "hi", "ta"]
Rejection = Literal["background", "low_confidence", "ambiguous"]

_RESPONSES = {
    "en": {
        "recognized": "This appears to be a {denomination} rupee note.",
        "background": "I couldn't find an Indian banknote in the image.",
        "low_confidence": "I couldn't read the denomination confidently. Try showing one whole note in better light.",
        "ambiguous": "I couldn't distinguish the denomination. Try a clearer photo of one whole note.",
    },
    "hi": {
        "recognized": "यह {denomination} रुपये का नोट लगता है।",
        "background": "तस्वीर में मुझे कोई भारतीय नोट नहीं मिला।",
        "low_confidence": "मैं नोट का मूल्य पक्के तौर पर नहीं पढ़ सका। बेहतर रोशनी में एक पूरा नोट दिखाएँ।",
        "ambiguous": "मैं नोट का मूल्य तय नहीं कर सका। एक पूरे नोट की साफ़ तस्वीर लें।",
    },
    "ta": {
        "recognized": "இது {denomination} ரூபாய் நோட்டு போலத் தெரிகிறது.",
        "background": "படத்தில் இந்திய ரூபாய் நோட்டு எதுவும் தெரியவில்லை.",
        "low_confidence": "நோட்டின் மதிப்பை உறுதியாகப் படிக்க முடியவில்லை. நல்ல வெளிச்சத்தில் ஒரு முழு நோட்டைக் காட்டுங்கள்.",
        "ambiguous": "நோட்டின் மதிப்பைத் தீர்மானிக்க முடியவில்லை. ஒரு முழு நோட்டைத் தெளிவாகப் படம் எடுங்கள்.",
    },
}


def spoken_currency(result: CurrencyResult, language: Language = "en") -> str:
    templates = _RESPONSES.get(language, _RESPONSES["en"])
    return templates[result.rejection_reason or "recognized"].format(denomination=result.denomination)


def rejection_reason(prediction: Prediction, threshold: float) -> Rejection | None:
    if prediction.confidence < threshold:
        return "low_confidence"
    if prediction.confidence - prediction.runner_up_confidence < AMBIGUITY_MARGIN:
        return "ambiguous"
    if prediction.label == "background":
        return "background"
    return None


@cache
def _classifier(settings: CurrencySettings) -> CurrencyClassifier:
    return CurrencyClassifier(settings.model_path, settings.device)


def analyze(
    image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult:
    started = perf_counter()
    def elapsed() -> float:
        return (perf_counter() - started) * 1000
    disabled_message = "Currency recognition is not available yet."
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return unavailable_result("currency", image, query, disabled_message)
    settings = load_currency_settings()
    if not settings.enabled:
        return unavailable_result("currency", image, query, disabled_message)

    try:
        with _classifier_lock:
            classifier = _classifier(settings)
        prediction = classifier.predict(image.original, source=source)
    except ModelUnavailable:
        logger.exception("Currency checkpoint unavailable")
        return ServiceResult(
            service_name="currency", status="error", warnings=[
                ServiceWarning(code="currency_model_unavailable", message="The currency model is unavailable.")
            ], spoken_response="Currency recognition is temporarily unavailable.", processing_time_ms=elapsed(),
        )

    reason = rejection_reason(prediction, settings.confidence_threshold)

    result = CurrencyResult(
        denomination=int(prediction.label) if reason is None else None,
        recognition_status="recognized" if reason is None else "rejected",
        rejection_reason=reason,
        inference_duration_ms=prediction.duration_ms,
    )
    return ServiceResult(
        service_name="currency", status="ok", result=result.model_dump(mode="json"),
        confidence=prediction.confidence, warnings=list(image.quality.warnings),
        spoken_response=spoken_currency(result), processing_time_ms=elapsed(),
    )
