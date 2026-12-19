"""Evidence-based visual uncertainty handling and hybrid visual understanding adapter.

YOLO11n operates over the fixed 80-class MS COCO vocabulary. Everyday objects
frequently encountered by blind users (earbuds, charging cases, keys, wallets,
medicine strips, spectacles, canes) are outside COCO and can trigger moderate-
confidence false positives on visually similar handheld classes such as `remote`
or `cell phone`.

This module separates high-confidence detections from possible/uncertain
detections so the spoken assistant communicates honest uncertainty rather than
asserting an unverified identity.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image

from ..coco_labels import COCO_LABELS
from ..language import COUNT_WORDS, Language, message
from ..schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions

CertaintyTier = Literal["confident", "possible", "uncertain"]

CONFIDENT_DETECTION_THRESHOLD = 0.65
CONFUSABLE_HANDHELD_THRESHOLD = 0.68
POSSIBLE_DETECTION_THRESHOLD = 0.50

# COCO classes frequently triggered as false positives by unrecognized small handheld items
# (e.g., earbuds charging cases, keys, chargers, inhalers, wallets).
CONFUSABLE_HANDHELD_CLASSES = frozenset({
    "remote",
    "cell phone",
    "mouse",
    "toothbrush",
    "scissors",
    "hair drier",
    "book",
})

COMMON_UNSUPPORTED_EVERYDAY_OBJECTS = (
    "earbuds / earphones / charging case",
    "keys / keychain",
    "wallet / card holder",
    "medicine strip / pill bottle",
    "spectacles / eyeglasses",
    "charger / power bank / cable",
    "white cane / mobility aid",
    "food packet brand / specific snack",
    "Indian banknotes (handled by dedicated currency track, currently disabled)",
)

_POS_EN = {"left": "on your left", "center": "in the center", "right": "on your right"}
_COUNT_EN = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_PLURALS_EN = {
    "person": "people",
    "sheep": "sheep",
    "mouse": "mice",
    "knife": "knives",
    "skis": "pairs of skis",
    "scissors": "pairs of scissors",
}


def assess_object_certainty(label: str, confidence: float) -> CertaintyTier:
    """Classify a single detection's certainty using evidence-based thresholds."""
    confident_cut = (
        CONFUSABLE_HANDHELD_THRESHOLD
        if label in CONFUSABLE_HANDHELD_CLASSES
        else CONFIDENT_DETECTION_THRESHOLD
    )
    if confidence >= confident_cut:
        return "confident"
    if confidence >= POSSIBLE_DETECTION_THRESHOLD:
        return "possible"
    return "uncertain"


def has_uncertain_objects(objects: list[DetectedObject] | list[dict]) -> bool:
    for obj in objects:
        label = obj["label"] if isinstance(obj, dict) else obj.label
        conf = obj["confidence"] if isinstance(obj, dict) else obj.confidence
        if assess_object_certainty(label, conf) != "confident":
            return True
    return False


def _article_label_en(label: str) -> str:
    if label in {"skis", "scissors"}:
        return f"a pair of {label}"
    article = "an" if label[0] in "aeiou" else "a"
    return f"{article} {label}"


def _format_confident_en(objects: list[tuple[str, str]]) -> str:
    groups = Counter(objects)
    sentences = []
    for (label, position), count in groups.most_common(4):
        where = _POS_EN[position]
        if count == 1:
            sentences.append(f"There is {_article_label_en(label)} {where}.")
        else:
            number = _COUNT_EN[count] if count < len(_COUNT_EN) else str(count)
            suffix = "es" if label.endswith(("s", "ch", "sh", "x", "z")) else "s"
            plural = _PLURALS_EN.get(label, label + suffix)
            sentences.append(f"{number.capitalize()} {plural} are visible {where}.")
    if len(groups) > len(sentences):
        sentences.append("Other objects are also visible.")
    return " ".join(sentences)


def _format_confident_localized(objects: list[tuple[str, str]], language: Language) -> str:
    if language == "en":
        return _format_confident_en(objects)
    groups = Counter(objects)
    words = COUNT_WORDS[language]
    phrases = [
        message(
            language,
            "object_group",
            label=COCO_LABELS.get(label, {}).get(language, label),
            count=words[count] if count < len(words) else str(count),
            position=message(language, position),
        )
        for (label, position), count in groups.most_common(4)
    ]
    if len(groups) > 4:
        phrases.append(message(language, "objects_more"))
    return " ".join(phrases)


def describe_scene_evidence(
    objects: list[DetectedObject] | list[dict],
    language: Language = "en",
) -> str:
    """Produce honest, uncertainty-aware spoken descriptions in EN, HI, or TA."""
    if not objects:
        return message(language, "objects_empty")

    confident: list[tuple[str, str]] = []
    uncertain: list[tuple[str, str, CertaintyTier]] = []

    for obj in objects:
        label = obj["label"] if isinstance(obj, dict) else obj.label
        position = obj["position"] if isinstance(obj, dict) else obj.position
        conf = obj["confidence"] if isinstance(obj, dict) else obj.confidence
        tier = assess_object_certainty(label, conf)
        if tier == "confident":
            confident.append((label, position))
        else:
            uncertain.append((label, position, tier))

    if not uncertain:
        return _format_confident_localized(confident, language)

    sentences: list[str] = []
    if confident:
        sentences.append(_format_confident_localized(confident, language))

    top_label, top_pos, _ = uncertain[0]
    local_label = COCO_LABELS.get(top_label, {}).get(language, top_label)
    local_pos = _POS_EN[top_pos] if language == "en" else message(language, top_pos)

    if not confident:
        candidate_summary = _format_confident_localized([(l, p) for l, p, _ in uncertain], language)
        prefix = message(language, "objects_uncertain")
        if language == "hi":
            sentences.append(
                f"{prefix} संभवतः: {candidate_summary} "
                "यह कोई ऐसी सामान्य वस्तु भी हो सकती है जो मेरी पहचान सूची में नहीं है।"
            )
        elif language == "ta":
            sentences.append(
                f"{prefix} ஒருவேளை: {candidate_summary} "
                "இது என்னால் அடையாளம் காண முடியாத அன்றாடப் பொருளாகவும் இருக்கலாம்."
            )
        else:
            sentences.append(
                f"{prefix} Possible match: {candidate_summary} "
                "It may also be an everyday item outside my recognizable object list."
            )
    else:
        if language == "hi":
            sentences.append(
                f"{local_pos} एक अस्पष्ट वस्तु भी है — यह शायद {local_label} हो सकता है, लेकिन मैं पूरी तरह निश्चित नहीं हूँ।"
            )
        elif language == "ta":
            sentences.append(
                f"{local_pos} தெளிவற்ற ஒரு பொருளும் உள்ளது — அது ஒருவேளை {local_label} ஆக இருக்கலாம், ஆனால் உறுதியாகத் தெரியவில்லை."
            )
        else:
            sentences.append(
                f"There is also an unclear object {local_pos} — it might be {_article_label_en(top_label)}, "
                "though I am not sure."
            )
    return " ".join(sentences)


def describe_relative_size(box: BoundingBox, image_size: ImageDimensions) -> Literal["large", "medium", "small"]:
    """Estimate image-relative object size from bounding-box area (never physical distance)."""
    frame_area = max(1, image_size.width * image_size.height)
    box_area = max(0.0, (box.x_max - box.x_min) * (box.y_max - box.y_min))
    ratio = box_area / frame_area
    if ratio >= 0.22:
        return "large"
    if ratio >= 0.05:
        return "medium"
    return "small"


def describe_detailed_scene(
    result: DetectionResult,
    language: Language = "en",
    visible_text: str | None = None,
) -> str:
    """Produce a richer spatial + image-relative scene description grounded strictly in detections and optional OCR."""
    base = describe_scene_evidence(result.objects, language)
    if not result.objects:
        if visible_text and visible_text.strip():
            return f"{base}\n{visible_text.strip()}"
        return base

    extras: list[str] = []
    primary = result.objects[0]
    if assess_object_certainty(primary.label, primary.confidence) == "confident":
        rel_size = describe_relative_size(primary.bounding_box, result.image_size)
        if rel_size == "large":
            local_label = COCO_LABELS.get(primary.label, {}).get(language, primary.label)
            if language == "hi":
                extras.append(f"फ्रेम में सबसे प्रमुख वस्तु {local_label} है।")
            elif language == "ta":
                extras.append(f"படத்தில் மிகப் பெரியதாகத் தெரிவது {local_label}.")
            else:
                extras.append(f"The {primary.label} takes up a large portion of the frame.")

    if visible_text and visible_text.strip():
        snippet = " ".join(visible_text.strip().splitlines()[:3])
        if language == "hi":
            extras.append(f"वस्तु पर छपा टेक्स्ट: {snippet}")
        elif language == "ta":
            extras.append(f"பொருளில் அச்சிடப்பட்ட உரை: {snippet}")
        else:
            extras.append(f"Visible printed text: {snippet}")

    return " ".join([base, *extras])


@dataclass(frozen=True)
class BroadVisualHint:
    """Optional secondary verification output from an open-vocabulary or VLM adapter."""

    description: str
    confidence: float | None = None
    provider: str = "disabled"


class BroadVisualVerifier(Protocol):
    """Pluggable hybrid adapter for broader visual understanding beyond COCO-80."""

    @property
    def enabled(self) -> bool: ...

    def describe_uncertain_scene(self, image: Image.Image, query: str | None = None) -> BroadVisualHint | None: ...


class DisabledBroadVisualVerifier:
    """Default offline adapter keeping VisionAssistant strictly local with zero extra weights."""

    enabled: bool = False

    def describe_uncertain_scene(self, image: Image.Image, query: str | None = None) -> BroadVisualHint | None:
        return None
