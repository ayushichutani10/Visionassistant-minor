"""Local evidence aggregation and deterministic speech. No planner or network calls."""

from collections import Counter
from typing import Literal

from pydantic import Field

from ..coco_labels import COCO_LABELS
from ..language import COUNT_WORDS, ROUTER_GUIDANCE, Language, message
from ..schemas import BoundingBox, DetectionResult, ImageDimensions
from ..services.currency import loaded_architecture, spoken_currency
from ..services.detection import _describe
from ..services.expiry import spoken_expiry
from ..services.hybrid_visual import HybridVisualOutcome
from ..services.targeted_ocr import TargetedReadingOutcome
from ..services.visual_intelligence import describe_scene_evidence, has_uncertain_objects
from .execution_models import (
    CurrencyObservation, DetectionObservation, ExpiryObservation, OCRObservation, StepExecution,
)
from .schemas import ClarificationCode, Goal, ProviderName, StrictModel

Status = Literal["completed", "partial", "no_result", "clarification_required", "image_required",
                 "recapture_required", "unsupported", "unavailable", "timeout", "cancelled", "error"]
Quality = Literal["blurry", "too_dark", "too_bright"]
Recapture = Literal["blurry", "too_dark", "too_bright", "unreadable_text", "date_label"]


class Segment(StrictModel):
    kind: Literal["guidance", "observation", "source", "warning"]
    language: Language | None
    text: str = Field(repr=False)


class Evidence(StrictModel):
    step: StepExecution = Field(repr=False)
    assessment: Literal["observed", "uncertain", "empty", "failed", "skipped"]


class Response(StrictModel):
    language: Language
    status: Status
    goal: Goal | None = None
    response_text: str = Field(repr=False)
    speech_segments: tuple[Segment, ...] = Field(repr=False)
    observations: tuple[Evidence, ...] = Field(default=(), repr=False)
    warnings: tuple[str, ...] = ()
    clarification: ClarificationCode | None = None
    recapture: Recapture | None = None
    error_code: str | None = None
    planner: ProviderName | None = None
    fallback_reason: str | None = None
    processing_time_ms: float = Field(default=0, ge=0, allow_inf_nan=False)
    image_size: ImageDimensions | None = None
    focus_region: BoundingBox | None = None
    hand_regions: tuple[BoundingBox, ...] = ()
    model_used: str | None = None
    query_category: str | None = None
    frame_id: str | None = None
    captured_at: str | None = None
    evidence_source: str | None = None
    camera_guidance: str | None = None


_COPY = {
    "choose": ("Should I read text, identify objects or check an expiry date?",
               "क्या मैं लिखावट पढ़ूँ, वस्तुएँ पहचानूँ या समाप्ति की तारीख देखूँ?",
               "உரையைப் படிக்கவா, பொருட்களை அடையாளம் காணவா அல்லது காலாவதித் தேதியைப் பார்க்கவா?"),
    "capabilities": ("I can read text, check an expiry date, or identify objects.",
                     "मैं लिखावट पढ़ सकता हूँ, समाप्ति की तारीख देख सकता हूँ, या वस्तुएँ पहचान सकता हूँ।",
                     "என்னால் உரையைப் படிக்கவும், காலாவதித் தேதியைச் சரிபார்க்கவும், பொருட்களை அடையாளம் காணவும் முடியும்."),
    "image": ("Please take or upload a photo so I can help.",
              "कृपया मदद के लिए एक तस्वीर लें या भेजें।",
              "நான் உதவ ஒரு படத்தை எடுக்கவும் அல்லது அனுப்பவும்."),
    "currency_image": ("Please hold one note in front of the camera or upload a photo.",
                       "कृपया कैमरे के सामने एक पूरा नोट पकड़ें या फोटो अपलोड करें।",
                       "தயவுசெய்து கேமராவின் முன் ஒரு முழு நோட்டைப் பிடிக்கவும் அல்லது படத்தை பதிவேற்றவும்."),
    "timeout": ("Time ran out. Please try again.", "समय समाप्त हो गया। फिर से कोशिश करें।",
                "நேரம் முடிந்தது. மீண்டும் முயலுங்கள்."),
    "cancelled": ("Request cancelled.", "अनुरोध रद्द हुआ।", "கோரிக்கை ரத்து செய்யப்பட்டது."),
    "partial": ("Only part of the request could be completed.", "अनुरोध का केवल एक हिस्सा पूरा हुआ।",
                "கோரிக்கையின் ஒரு பகுதியை மட்டுமே முடிக்க முடிந்தது."),
    "unavailable": ("This feature is temporarily unavailable. Please try again later.",
                    "यह सुविधा अस्थायी रूप से उपलब्ध नहीं है। कृपया बाद में कोशिश करें।",
                    "இந்த வசதி தற்காலிகமாகக் கிடைக்கவில்லை. பின்னர் முயலுங்கள்."),
    "read": ("Text detected.", "यह लिखा है।", "படத்தில் உள்ள உரை."),
    "unreadable_text": ("No readable text. Try a closer photo of the text.",
                        "लिखावट पढ़ी नहीं जा सकी। पास से तस्वीर लें।",
                        "உரையைப் படிக்க முடியவில்லை. அருகில் இருந்து படம் எடுங்கள்."),
}


def aggregate(steps: tuple[StepExecution, ...]) -> tuple[Evidence, ...]:
    """Keep step IDs, dependency outcomes, raw measurements and empty evidence."""
    items = []
    for step in steps:
        obs = step.observation
        if step.status == "dependency_failed":
            assessment = "skipped"
        elif obs is None:
            assessment = "failed"
        elif step.status == "no_result":
            assessment = "empty"
        elif (step.status == "clarification_required" or obs.warnings or
              isinstance(obs, DetectionObservation) and has_uncertain_objects(obs.data.objects)):
            assessment = "uncertain"
        else:
            assessment = "observed"
        items.append(Evidence(step=step, assessment=assessment))
    return tuple(items)


def _objects(data: DetectionResult, lang: Language) -> str:
    if not data.objects:
        return message(lang, "objects_empty")
    if has_uncertain_objects(data.objects):
        return describe_scene_evidence(data.objects, lang)
    if lang == "en":
        return _describe(data.objects)
    groups = Counter((obj.label, obj.position) for obj in data.objects)
    words = COUNT_WORDS[lang]
    phrases = [message(lang, "object_group", label=COCO_LABELS.get(label, {}).get(lang, label),
                       count=words[n] if n < len(words) else str(n), position=message(lang, position))
               for (label, position), n in groups.most_common(4)]
    if len(groups) > 4:
        phrases.append(message(lang, "objects_more"))
    return " ".join(phrases)


def compose(language: Language, status: Status, *, goal: Goal | None = None,
            evidence: tuple[Evidence, ...] = (), quality: tuple[Quality, ...] = (),
            clarification: ClarificationCode | None = None, error: str | None = None,
            contextual: HybridVisualOutcome | None = None,
            targeted_reading: TargetedReadingOutcome | None = None) -> Response:
    """Select templates from domain outcomes. OCR is a separate verbatim segment."""
    parts = []
    warnings = list(quality)
    for item in evidence:
        obs = item.step.observation
        if obs:
            warnings.extend(w.code for w in obs.warnings)
            if isinstance(obs, DetectionObservation) and has_uncertain_objects(obs.data.objects):
                warnings.append("objects_uncertain")
    recapture = None

    def say(text, kind="guidance"):
        parts.append(Segment(kind=kind, language=language, text=text))

    def phrase(key):
        return _COPY[key][("en", "hi", "ta").index(language)]

    if status == "unsupported":
        say(message(language, "currency_disabled") if goal == "recognize_currency"
            else ROUTER_GUIDANCE[language]["unsupported_request"])
        say(phrase("capabilities"))
    elif status == "image_required":
        say(phrase("currency_image" if goal == "recognize_currency" else "image"))
    elif status == "clarification_required" and not evidence:
        say(phrase("capabilities") if clarification == "help" else phrase("choose"))
    elif status == "unavailable":
        if error == "execution_busy":
            say(message(language, "service_busy"))
        elif error == "ocr_weights_unavailable":
            say(message(language, "ocr_weights_unavailable"))
        elif goal == "recognize_currency" and error == "model_unavailable":
            say(message(language, "currency_model_unavailable"))
        else:
            say(phrase("unavailable"))
    elif status in {"timeout", "cancelled"}:
        say(phrase(status))
    elif status == "error":
        say(message(language, "recognition_failed"))
    elif status == "recapture_required":
        recapture = quality[0] if quality else "blurry"
        say(message(language, recapture))
    else:
        if status == "partial":
            say(phrase("partial"), "warning")
        for item in evidence:
            obs = item.step.observation
            if obs is None:
                continue
            if isinstance(obs, OCRObservation):
                if goal == "check_expiry":  # Intermediate evidence, not requested speech.
                    continue
                if targeted_reading is not None:
                    if (
                        targeted_reading.evidence_source == "ocr_text"
                        and targeted_reading.verbatim_ocr_text
                        and targeted_reading.spoken_text.strip() == targeted_reading.verbatim_ocr_text.strip()
                    ):
                        say(phrase("read"), "observation")
                        parts.append(Segment(kind="source", language=None, text=targeted_reading.verbatim_ocr_text))
                        if status == "no_result":
                            status = "completed"
                    else:
                        say(targeted_reading.spoken_text, "observation")
                        if status == "no_result" and not targeted_reading.uncertain:
                            status = "completed"
                    continue
                if not obs.data.text:
                    if goal != "read_text_and_check_expiry" or status == "partial":
                        recapture = quality[0] if quality else "unreadable_text"
                        say(message(language, recapture) if quality else phrase(recapture))
                    continue
                if any(w.code == "low_text_confidence" for w in obs.warnings):
                    say(message(language, "low_text_confidence"), "warning")
                say(phrase("read"), "observation")
                # The OCR profile alone does not establish the source language.
                parts.append(Segment(kind="source", language=None, text=obs.data.text))
            elif isinstance(obs, DetectionObservation):
                if contextual is not None:
                    say(contextual.spoken_text, "observation")
                    if contextual.recapture_reason is not None and not recapture:
                        recapture = contextual.recapture_reason
                    elif status == "no_result" and not contextual.uncertain and bool(contextual.spoken_text.strip()):
                        status = "completed"
                else:
                    if "objects_uncertain" in warnings:
                        say(message(language, "objects_uncertain"), "warning")
                    say(_objects(obs.data, language), "observation")
                    if not obs.data.objects and quality and not recapture:
                        recapture = quality[0]
                        say(message(language, recapture))
            elif isinstance(obs, ExpiryObservation):
                say(spoken_expiry(obs.data, language), "observation")
                if obs.data.normalized_date is None:
                    recapture = "date_label"
            elif isinstance(obs, CurrencyObservation):
                say(spoken_currency(obs.data, language), "observation")
                if obs.data.recognition_status == "rejected" and quality and not recapture:
                    recapture = quality[0]
                    say(message(language, recapture))
        if recapture and status in {"completed", "no_result"}:
            status = "recapture_required"
        if status == "partial":
            if error == "cancelled":
                say(phrase("cancelled"))
            elif error in {"tool_timeout", "execution_timeout"}:
                say(phrase("timeout"))
            else:
                say(message(language, "service_error"))
        if not parts:
            say(message(language, "recognition_failed"))
    image_size = None
    model_used = (
        contextual.model_used if contextual is not None
        else targeted_reading.model_used if targeted_reading is not None
        else None
    )
    evidence_source = (
        contextual.evidence_source if contextual is not None
        else targeted_reading.evidence_source if targeted_reading is not None
        else None
    )
    for item in evidence:
        obs = item.step.observation
        if isinstance(obs, DetectionObservation):
            image_size = obs.data.image_size
            if model_used is None:
                model_used = "YOLO11n"
            if evidence_source is None:
                evidence_source = "uncertain" if "objects_uncertain" in warnings else "object_detector"
        elif isinstance(obs, OCRObservation):
            image_size = image_size or obs.data.image_size
            if model_used is None:
                model_used = "Tesseract OCR"
            if evidence_source is None:
                evidence_source = "ocr_text"
        elif isinstance(obs, ExpiryObservation) and model_used is None:
            model_used = "Tesseract OCR + Expiry Parser"
            if evidence_source is None:
                evidence_source = "ocr_text"
        elif isinstance(obs, CurrencyObservation):
            arch = loaded_architecture() or "torchvision.efficientnet_b0"
            pretty_arch = {
                "torchvision.efficientnet_b0": "EfficientNet-B0",
                "torchvision.mobilenet_v3_large": "MobileNetV3-Large",
                "torchvision.mobilenet_v3_small": "MobileNetV3-Small",
            }.get(arch, arch)
            model_used = f"{pretty_arch} Currency Classifier (Experimental)"
            evidence_source = "currency_classifier" if obs.data.recognition_status == "recognized" else "uncertain"
    return Response(language=language, status=status, goal=goal, observations=evidence, error_code=error,
                    clarification=clarification, recapture=recapture, warnings=tuple(dict.fromkeys(warnings)),
                    speech_segments=tuple(parts), response_text="\n".join(p.text for p in parts),
                    image_size=image_size,
                    focus_region=(
                        contextual.focus_region if contextual is not None
                        else targeted_reading.focus_region if targeted_reading is not None
                        else None
                    ),
                    hand_regions=contextual.hand_regions if contextual is not None else (),
                    model_used=model_used,
                    query_category=(
                        "currency_recognition" if goal == "recognize_currency"
                        else contextual.query_category if contextual is not None
                        else "ocr_text" if targeted_reading is not None
                        else None
                    ),
                    evidence_source=evidence_source,
                    camera_guidance=(
                        contextual.camera_guidance if contextual is not None
                        else targeted_reading.guidance if targeted_reading is not None
                        else None
                    ))
