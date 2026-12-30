"""Adapters reuse service implementations and validate their evidence locally."""

import json
from math import isfinite

from pydantic import ValidationError

from ...config import load_currency_settings, load_detection_settings, load_ocr_settings
from ...language import LANGUAGE_CODES
from ...schemas import CurrencyResult, DetectionResult, ExpiryResult, OCRResult, ServiceResult
from ...services import currency, detection, expiry, ocr
from ...services.preprocessing import PreprocessedImage
from ..execution_models import (
    CurrencyObservation, DetectionObservation, ExpiryObservation, OCRObservation, ToolOutcome,
)
from ..schemas import ToolArguments

MAX_EVIDENCE_BYTES = 1024 * 1024


def _validate_spatial(data, image):
    if (data.image_size.width, data.image_size.height) != image.original.size:
        raise ValueError("Mismatched image dimensions")
    items = data.regions if isinstance(data, OCRResult) else data.objects
    for item in items:
        box = item.bounding_box
        values = (box.x_min, box.y_min, box.x_max, box.y_max)
        if not all(map(isfinite, values)) or not (
            0 <= box.x_min < box.x_max <= image.original.width
            and 0 <= box.y_min < box.y_max <= image.original.height
        ):
            raise ValueError("Invalid evidence coordinates")
    if isinstance(data, OCRResult):
        if data.text != "\n".join(region.text for region in data.regions):
            raise ValueError("Text must match source regions")
        if not data.languages or any(language not in LANGUAGE_CODES for language in data.languages):
            raise ValueError("Unsupported OCR evidence profile")
    elif data.count != len(data.objects):
        raise ValueError("Detection count does not match observations")


def _evidence(service, image, expected, schema, envelope):
    # Round-trip prevents model_construct/model_copy from bypassing validation.
    service = ServiceResult.model_validate(service.model_dump(warnings=False), strict=True, extra="forbid")
    if service.service_name != expected:
        raise ValueError("Incorrect service result")
    if service.status != "ok":
        return ToolOutcome(status="unavailable" if service.status == "not_implemented" else "error",
                           error_code="tool_unavailable" if service.status == "not_implemented" else "service_failed")
    raw = json.dumps(service.result, ensure_ascii=False, allow_nan=False)
    if len(raw.encode("utf-8")) > MAX_EVIDENCE_BYTES:
        raise ValueError("Evidence exceeds limit")
    data = schema.model_validate_json(raw, strict=True, extra="forbid")
    if isinstance(data, (OCRResult, DetectionResult)):
        _validate_spatial(data, image)
        empty = not data.regions if isinstance(data, OCRResult) else not data.objects
        status = "no_result" if empty else "ok"
    elif isinstance(data, CurrencyResult):
        status = (
            "ok" if data.recognition_status == "recognized"
            else "no_result" if data.rejection_reason == "background"
            else "clarification_required"
        )
    else:
        status = ("no_result" if data.status == "not_found" else
                  "clarification_required" if data.status in {"unknown", "ambiguous"} else "ok")
    observation = envelope(data=data, confidence=service.confidence,
                           warnings=tuple(service.warnings), quality=image.quality)
    return ToolOutcome(status=status, observation=observation)


def read_text(image: PreprocessedImage, arguments: ToolArguments, recognized: OCRResult | None) -> ToolOutcome:
    settings = load_ocr_settings()
    languages = arguments.ocr_languages or settings.languages
    if any(not (settings.model_dir / f"{LANGUAGE_CODES[language]}.traineddata").is_file()
           for language in languages):
        raise ocr.MissingOCRWeights("OCR resources unavailable")
    result = ocr.analyze(image, languages=arguments.ocr_languages)
    return _evidence(result, image, "ocr", OCRResult, OCRObservation)


def detect_objects(image: PreprocessedImage, arguments: ToolArguments, recognized: OCRResult | None) -> ToolOutcome:
    settings = load_detection_settings()
    if settings.model_path.suffix.lower() != ".pt" or not settings.model_path.is_file():
        raise FileNotFoundError("Detection model unavailable")
    return _evidence(detection.analyze(image), image, "detection", DetectionResult, DetectionObservation)


def check_expiry(image: PreprocessedImage | OCRObservation, arguments: ToolArguments, recognized: OCRResult | None) -> ToolOutcome:
    if isinstance(image, OCRObservation):
        return _evidence(expiry.analyze_retained(image.quality, image.data), image,
                         "expiry", ExpiryResult, ExpiryObservation)
    if recognized is None:
        return ToolOutcome(status="dependency_failed", error_code="dependency_failed")
    return _evidence(expiry.analyze_recognized(image, recognized), image, "expiry", ExpiryResult, ExpiryObservation)


def recognize_currency(image: PreprocessedImage, arguments: ToolArguments, recognized: OCRResult | None) -> ToolOutcome:
    settings = load_currency_settings()
    if not settings.enabled:
        return ToolOutcome(status="unavailable", error_code="tool_unavailable")
    if not settings.model_path.is_file():
        raise FileNotFoundError("Currency model unavailable")
    result = currency.analyze(image)
    if result.status == "error":
        return ToolOutcome(status="unavailable", error_code="model_unavailable")
    return _evidence(result, image, "currency", CurrencyResult, CurrencyObservation)


def invoke(handler, image, arguments, recognized) -> ToolOutcome:
    """Only registered Python handlers enter here. Never expose exception text."""
    try:
        result = handler(image, arguments, recognized)
        return ToolOutcome.model_validate(result.model_dump(warnings=False), strict=True, extra="forbid")
    except ocr.OCRReaderCapacityError:
        return ToolOutcome(status="unavailable", error_code="execution_busy")
    except ocr.MissingOCRWeights:
        return ToolOutcome(status="unavailable", error_code="ocr_resources_unavailable")
    except FileNotFoundError:
        return ToolOutcome(status="unavailable", error_code="model_unavailable")
    except (ValidationError, ValueError, TypeError, AttributeError):
        return ToolOutcome(status="error", error_code="invalid_service_result")
    except Exception:
        return ToolOutcome(status="error", error_code="service_failed")
