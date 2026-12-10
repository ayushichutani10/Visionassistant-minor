from datetime import date, datetime
from time import perf_counter

from ..language import EXPIRY_LABEL_NAMES, EXPIRY_MESSAGES, Language, format_date
from ..config import load_expiry_settings
from ..schemas import ExpiryResult, ServiceResult, ServiceWarning
from . import ocr
from .expiry_dates import resolve_expiry
from .preprocessing import PreprocessedImage


def spoken_expiry(result: ExpiryResult, language: Language = "en") -> str:
    messages = EXPIRY_MESSAGES[language]
    if result.normalized_date is None:
        key = "unreadable" if result.status == "unknown" else result.status
        return messages[key]

    written_date = format_date(result.normalized_date, language, month_only=result.precision == "month")
    response = [messages["known"].format(label=EXPIRY_LABEL_NAMES[language][result.classification], date=written_date),
                messages[result.status]]
    if (result.calculation_assumption or "").startswith("Calculated"):
        response.append(messages["calculated"])
    if result.classification == "best_before":
        response.append(messages["quality"])
    response.append(messages["safety"])
    return " ".join(response)


def analyze(
    image: PreprocessedImage, query: str | None = None, *, today: date | None = None,
    languages: tuple[Language, ...] | None = None,
) -> ServiceResult:
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return ServiceResult(
            service_name="expiry", status="error",
            warnings=[ServiceWarning(code="invalid_input", message="Expected a preprocessed image and optional text query.")],
            spoken_response="Please provide an image and, if needed, a text question.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )
    settings = load_expiry_settings()
    recognized = ocr.recognize_text(image, languages=languages) if languages else ocr.recognize_text(image)
    result = resolve_expiry(recognized, today if today is not None else datetime.now(settings.timezone).date(), settings)
    warnings = list(image.quality.warnings)
    if result.reason == "low_ocr_confidence":
        warnings.append(ServiceWarning(code="low_text_confidence", message=ocr.UNCERTAIN_RESPONSE))
    return ServiceResult(
        service_name="expiry", status="ok", result=result.model_dump(mode="json"), warnings=warnings,
        spoken_response=spoken_expiry(result), processing_time_ms=(perf_counter() - started) * 1000,
    )
