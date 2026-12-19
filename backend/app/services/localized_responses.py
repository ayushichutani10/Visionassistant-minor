"""Render service output without changing canonical results or OCR source text."""

from collections import Counter

from ..coco_labels import COCO_LABELS
from ..language import COMMON_MESSAGES, COUNT_WORDS, Language, message
from ..schemas import CurrencyResult, ExpiryResult, ImageQuality, OCRResult, ServiceResult
from .currency import spoken_currency
from .expiry import spoken_expiry
from .visual_intelligence import describe_scene_evidence, has_uncertain_objects


def _local_warnings(warnings, language: Language):
    return [warning.model_copy(update={"message": COMMON_MESSAGES[language].get(warning.code, warning.message)})
            for warning in warnings]


def localize_quality(quality: ImageQuality, language: Language) -> ImageQuality:
    if language == "en":
        return quality
    return quality.model_copy(update={"warnings": _local_warnings(quality.warnings, language)})


def _objects(result: ServiceResult, language: Language) -> str:
    objects = result.result["objects"]
    if not objects:
        return message(language, "objects_empty")
    if has_uncertain_objects(objects):
        return describe_scene_evidence(objects, language)
    sentences = []
    if language == "en":
        sentences.append(result.spoken_response)
    else:
        groups = Counter((item["label"], item["position"]) for item in objects)
        count_words = COUNT_WORDS[language]
        for (label, position), count in groups.most_common(4):
            sentences.append(message(
                language, "object_group", label=COCO_LABELS.get(label, {}).get(language, label),
                count=count_words[count] if count < len(count_words) else str(count),
                position=message(language, position),
            ))
        if len(groups) > 4:
            sentences.append(message(language, "objects_more"))
    return " ".join(sentences)


def localize_service(result: ServiceResult, quality: ImageQuality, language: Language) -> ServiceResult:
    spoken = result.spoken_response
    if result.status == "error":
        codes = {warning.code for warning in result.warnings}
        key = next(
            (code for code in ("ocr_weights_unavailable", "currency_model_unavailable", "service_busy") if code in codes),
            "recognition_failed",
        )
        if language != "en":
            spoken = message(language, key)
    elif result.status == "not_implemented":
        if result.service_name == "currency":
            spoken = message(language, "currency_disabled")
    elif result.result is not None:
        if result.service_name == "detection":
            spoken = _objects(result, language)
        elif language != "en" and result.service_name == "currency":
            spoken = spoken_currency(CurrencyResult.model_validate(result.result), language)
        elif language != "en" and result.service_name == "expiry":
            spoken = spoken_expiry(ExpiryResult.model_validate(result.result), language)
        elif language != "en" and result.service_name == "ocr":
            text = OCRResult.model_validate(result.result).text
            if text:
                parts = [text]
                if any(warning.code == "low_text_confidence" for warning in result.warnings):
                    parts.insert(0, message(language, "low_text_confidence"))
                parts.extend(warning.message for warning in quality.warnings)
                spoken = "\n".join(parts)
            else:
                spoken = message(language, "ocr_empty")
    warnings = result.warnings if language == "en" else _local_warnings(result.warnings, language)
    return result.model_copy(update={"spoken_response": spoken, "warnings": warnings})
