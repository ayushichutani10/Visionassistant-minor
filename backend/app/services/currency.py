import logging
from functools import cache
from threading import Lock
from time import perf_counter
from typing import BinaryIO, Literal

from ..language import CURRENCY_MESSAGES, Language
from ..config import CurrencySettings, load_currency_settings
from ..schemas import CurrencyResult, ServiceResult, ServiceWarning
from ._placeholder import unavailable_result
from .currency_model import (
    SUPPORTED_DENOMINATIONS,
    CurrencyClassifier,
    ModelUnavailable,
    Prediction,
)
from .preprocessing import PreprocessedImage

logger = logging.getLogger(__name__)
AMBIGUITY_MARGIN = 0.10
MAX_NORMALIZED_ENTROPY = 0.55
_classifier_lock = Lock()
_active_classifier: CurrencyClassifier | None = None
Rejection = Literal["background", "low_confidence", "ambiguous"]


def spoken_currency(result: CurrencyResult, language: Language = "en") -> str:
    templates = CURRENCY_MESSAGES[language]
    return templates[result.rejection_reason or "recognized"].format(denomination=result.denomination)


def rejection_reason(prediction: Prediction, threshold: float) -> Rejection | None:
    if prediction.confidence < threshold:
        return "low_confidence"
    if prediction.confidence - prediction.runner_up_confidence < AMBIGUITY_MARGIN:
        return "ambiguous"
    if getattr(prediction, "normalized_entropy", 0.0) > MAX_NORMALIZED_ENTROPY:
        return "ambiguous"
    if prediction.label == "background":
        return "background"
    if prediction.label not in SUPPORTED_DENOMINATIONS:
        return "ambiguous"
    return None


@cache
def _classifier(settings: CurrencySettings) -> CurrencyClassifier:
    return CurrencyClassifier(settings.model_path, settings.device)


def is_loaded() -> bool:
    return bool(_active_classifier is not None and _active_classifier.is_loaded)


def is_warmed() -> bool:
    return bool(_active_classifier is not None and _active_classifier.is_warmed)


def loaded_architecture() -> str | None:
    if _active_classifier is None:
        return None
    return _active_classifier.architecture


def warmup() -> bool:
    """Warm up the local currency classifier only when CURRENCY_ENABLED=true."""
    global _active_classifier
    try:
        settings = load_currency_settings()
    except Exception:
        return False
    if not settings.enabled:
        return False
    try:
        with _classifier_lock:
            classifier = _classifier(settings)
            _active_classifier = classifier
        return classifier.warmup()
    except Exception:
        logger.warning("Currency warm-up failed")
        return False


def analyze(
    image: PreprocessedImage, query: str | None = None, *, source: BinaryIO | None = None
) -> ServiceResult:
    global _active_classifier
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
            _active_classifier = classifier
        prediction = classifier.predict(image.original, source=source)
    except ModelUnavailable:
        logger.warning("Currency checkpoint unavailable")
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
