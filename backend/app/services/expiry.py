from datetime import date, datetime
from time import perf_counter

from ..language import EXPIRY_LABEL_NAMES, EXPIRY_MESSAGES, Language, format_date
from ..config import ExpirySettings, load_expiry_settings
from ..schemas import ExpiryResult, ImageQuality, OCRResult, ServiceResult, ServiceWarning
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


def analyze_multipass_fallback(
    pil_image,
    quality: ImageQuality,
    *,
    today: date | None = None,
    languages: tuple[Language, ...] | None = None,
    deadline: float | None = None,
) -> ServiceResult | None:
    """Bounded reversible preprocessing + 90°/270°/180° rotation fallback when single-pass expiry OCR returns not_found.

    Preserves every date validation and safety invariant in resolve_expiry; skips uniform/blank images.
    """
    from time import monotonic

    if pil_image is None or quality.laplacian_variance == 0:
        return None
    settings = load_expiry_settings()
    started = perf_counter()
    from .document_understanding import preprocess_document_crop
    from .product_ocr import enhance_for_ocr

    variants = (
        lambda img: enhance_for_ocr(img),
        lambda img: preprocess_document_crop(img),
        lambda img: enhance_for_ocr(img.rotate(90, expand=True)),
        lambda img: enhance_for_ocr(img.rotate(270, expand=True)),
        lambda img: enhance_for_ocr(img.rotate(180, expand=True)),
    )
    for build_variant in variants:
        if deadline is not None and monotonic() >= deadline:
            break
        try:
            variant = build_variant(pil_image)
            v_prep = PreprocessedImage(original=variant, resized=variant, quality=quality)
            v_rec = ocr.recognize_text(v_prep, languages=languages) if languages else ocr.recognize_text(v_prep)
            v_out = _analyze_recognized(quality, v_rec, settings, today, started)
            if isinstance(v_out.result, dict) and v_out.result.get("status") != "not_found":
                return v_out
        except Exception:
            continue
    return None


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
    out = _analyze_recognized(image.quality, recognized, settings, today, started)
    # Phase A35/A41: If initial OCR found no expiry date on a rotated or low-contrast package,
    # try bounded reversible preprocessing + 90°/270°/180° rotation passes without weakening date validation.
    if out.status == "ok" and isinstance(out.result, dict) and out.result.get("status") == "not_found" and image.original is not None:
        recovered = analyze_multipass_fallback(image.original, image.quality, today=today, languages=languages)
        if recovered is not None:
            return recovered
    return out


def analyze_recognized(
    image: PreprocessedImage, recognized: OCRResult, *, today: date | None = None,
) -> ServiceResult:
    """Reuse trusted same-image OCR; callers must establish its provenance."""
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or not isinstance(recognized, OCRResult):
        raise ValueError("Expected a preprocessed image and trusted OCR result")
    if (recognized.image_size.width, recognized.image_size.height) != image.original.size:
        raise ValueError("OCR dimensions do not match the prepared image")
    return _analyze_recognized(image.quality, recognized, load_expiry_settings(), today, started)


def analyze_retained(quality: ImageQuality, recognized: OCRResult) -> ServiceResult:
    """Re-evaluate validated session OCR without retaining or reconstructing pixels."""
    return _analyze_recognized(quality, recognized, load_expiry_settings(), None, perf_counter())


def _analyze_recognized(
    quality: ImageQuality, recognized: OCRResult, settings: ExpirySettings,
    today: date | None, started: float,
) -> ServiceResult:
    result = resolve_expiry(recognized, today if today is not None else datetime.now(settings.timezone).date(), settings)
    warnings = list(quality.warnings)
    if result.reason == "low_ocr_confidence":
        warnings.append(ServiceWarning(code="low_text_confidence", message=ocr.UNCERTAIN_RESPONSE))
    return ServiceResult(
        service_name="expiry", status="ok", result=result.model_dump(mode="json"), warnings=warnings,
        spoken_response=spoken_expiry(result), processing_time_ms=(perf_counter() - started) * 1000,
    )
