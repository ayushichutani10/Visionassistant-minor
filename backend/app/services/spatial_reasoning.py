"""Phases A2 & A3 — Contextual Object Counting & 2D Camera-Relative Spatial Understanding.

Computes strictly evidence-based 2D camera-relative spatial relationships (left, right,
center, above, below, near, overlapping), foreground prominence scoring, occlusion awareness,
and deterministic object counting without ever fabricating metric distances or depth.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from ..coco_labels import COCO_LABELS
from ..language import Language
from ..schemas import BoundingBox, DetectedObject, ImageDimensions
from .visual_query import OBJECT_SYNONYMS

HorizontalPos = Literal["left", "center", "right"]
VerticalPos = Literal["top", "middle", "bottom"]


@dataclass(frozen=True)
class SpatialObjectSummary:
    label: str
    confidence: float
    horizontal: HorizontalPos
    vertical: VerticalPos
    area_ratio: float
    prominence_score: float
    occluded_by_other: bool
    bounding_box: BoundingBox


@dataclass(frozen=True)
class SpatialRelation:
    subject: str
    relation: Literal["left_of", "right_of", "above", "below", "overlapping"]
    reference: str


@dataclass(frozen=True)
class CountOutcome:
    total_count: int
    target_label: str | None
    per_label: dict[str, int]
    spoken_text: str
    needs_vlm_verification: bool


def _box_area(b: BoundingBox) -> float:
    return max(0.0, b.x_max - b.x_min) * max(0.0, b.y_max - b.y_min)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x_min, b.x_min), max(a.y_min, b.y_min)
    ix2, iy2 = min(a.x_max, b.x_max), min(a.y_max, b.y_max)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / max(1e-6, union)


def _center(b: BoundingBox) -> tuple[float, float]:
    return (b.x_min + b.x_max) / 2.0, (b.y_min + b.y_max) / 2.0


def _localized(label: str, lang: Language) -> str:
    return COCO_LABELS.get(label, {}).get(lang, label)


def analyze_spatial_layout(
    detections: list[DetectedObject],
    image_size: ImageDimensions,
    *,
    mirrored: bool = False,
) -> tuple[list[SpatialObjectSummary], list[SpatialRelation]]:
    """Compute camera-relative 2D layout, foreground prominence, occlusion, and pairwise relations."""
    w = max(1, image_size.width)
    h = max(1, image_size.height)
    frame_area = float(w * h)

    summaries: list[SpatialObjectSummary] = []
    for idx, obj in enumerate(detections):
        b = obj.bounding_box
        cx, cy = _center(b)
        nx, ny = cx / w, cy / h
        if mirrored:
            nx = 1.0 - nx
        horiz: HorizontalPos = "left" if nx < 0.36 else "right" if nx > 0.64 else "center"
        vert: VerticalPos = "top" if ny < 0.36 else "bottom" if ny > 0.64 else "middle"
        area_ratio = _box_area(b) / frame_area
        center_dist = ((nx - 0.5) ** 2 + (ny - 0.5) ** 2) ** 0.5
        center_weight = max(0.25, 1.0 - center_dist)
        non_person_bonus = 1.35 if obj.label != "person" else 0.75
        prominence = round(area_ratio * center_weight * non_person_bonus * max(0.3, obj.confidence), 4)

        occluded = any(
            j != idx and _iou(b, other.bounding_box) > 0.22 and _box_area(other.bounding_box) > _box_area(b)
            for j, other in enumerate(detections)
        )
        summaries.append(
            SpatialObjectSummary(
                label=obj.label,
                confidence=obj.confidence,
                horizontal=horiz,
                vertical=vert,
                area_ratio=round(area_ratio, 4),
                prominence_score=prominence,
                occluded_by_other=occluded,
                bounding_box=b,
            )
        )

    summaries.sort(key=lambda s: s.prominence_score, reverse=True)

    relations: list[SpatialRelation] = []
    non_person = [s for s in summaries if s.label != "person"][:5]
    for i in range(len(non_person)):
        for j in range(i + 1, len(non_person)):
            a, b = non_person[i], non_person[j]
            if _iou(a.bounding_box, b.bounding_box) > 0.18:
                relations.append(SpatialRelation(a.label, "overlapping", b.label))
                continue
            acx, acy = _center(a.bounding_box)
            bcx, bcy = _center(b.bounding_box)
            dx = (acx - bcx) / w
            if mirrored:
                dx = -dx
            dy = (acy - bcy) / h
            if abs(dx) >= abs(dy) and abs(dx) > 0.10:
                rel = "left_of" if dx < 0 else "right_of"
                relations.append(SpatialRelation(a.label, rel, b.label))
            elif abs(dy) > 0.10:
                rel = "above" if dy < 0 else "below"
                relations.append(SpatialRelation(a.label, rel, b.label))

    return summaries, relations[:6]


def format_spatial_context_for_vlm(
    summaries: list[SpatialObjectSummary],
    relations: list[SpatialRelation],
) -> str | None:
    """Compact grounded 2D camera-relative summary for VLM prompts (never claims metric distance)."""
    if not summaries:
        return None
    parts = [
        f"{s.label} ({s.horizontal}-{s.vertical}" + (", partially occluded" if s.occluded_by_other else "") + ")"
        for s in summaries[:5]
    ]
    rel_parts = [f"{r.subject} is {r.relation.replace('_', ' ')} {r.reference}" for r in relations[:3]]
    text = "Camera-relative 2D layout: " + ", ".join(parts)
    if rel_parts:
        text += ". Spatial relations: " + "; ".join(rel_parts)
    return text


_COUNT_TARGET_RE = re.compile(
    r"\bhow many\s+([a-z]+)\b|\bcount (?:the )?([a-z]+)\b|\bnumber of\s+([a-z]+)\b|"
    r"(?:कितने|कितनी|kitne|kitni)\s+(\S+)|(?:எத்தனை|eththanai|ethana|evlo)\s+(\S+)",
    re.I,
)

_MULTILINGUAL_COUNT_ALIASES: dict[str, tuple[str | None, bool]] = {
    # Generic object words -> count all confident objects
    "object": (None, True), "objects": (None, True), "item": (None, True), "items": (None, True),
    "thing": (None, True), "things": (None, True), "चीज़": (None, True), "चीज़ें": (None, True),
    "चीज": (None, True), "चीजें": (None, True), "वस्तु": (None, True), "वस्तुएँ": (None, True),
    "वस्तुएं": (None, True), "cheez": (None, True), "cheezein": (None, True), "vastu": (None, True),
    "பொருள்": (None, True), "பொருட்கள்": (None, True), "பொருள்கள்": (None, True),
    "porul": (None, True), "porulkal": (None, True), "porulgal": (None, True),
    # Person (COCO)
    "people": ("person", True), "person": ("person", True), "persons": ("person", True),
    "human": ("person", True), "humans": ("person", True), "man": ("person", True),
    "men": ("person", True), "woman": ("person", True), "women": ("person", True),
    "लोग": ("person", True), "व्यक्ति": ("person", True), "इंसान": ("person", True),
    "आदमी": ("person", True), "महिला": ("person", True),
    "log": ("person", True), "logon": ("person", True), "aadmi": ("person", True),
    "vyakti": ("person", True), "insaan": ("person", True),
    "நபர்": ("person", True), "நபர்கள்": ("person", True), "பேர்": ("person", True),
    "மக்கள்": ("person", True), "ஆள்": ("person", True), "ஆட்கள்": ("person", True),
    "per": ("person", True), "peru": ("person", True), "peyar": ("person", True),
    "aal": ("person", True), "aalkal": ("person", True), "makkal": ("person", True),
    # Bottle (COCO)
    "बोतल": ("bottle", True), "बोतलें": ("bottle", True), "botal": ("bottle", True),
    "botalein": ("bottle", True), "பாட்டில்": ("bottle", True), "பாட்டில்கள்": ("bottle", True),
    "paattil": ("bottle", True),
    # Cup / Mug (COCO)
    "कप": ("cup", True), "मग": ("cup", True), "கப்": ("cup", True),
    "கோப்பை": ("cup", True), "கோப்பைகள்": ("cup", True), "koppai": ("cup", True),
    # Chair (COCO)
    "कुर्सी": ("chair", True), "कुर्सियाँ": ("chair", True), "kursi": ("chair", True),
    "kursiyan": ("chair", True), "நாற்காலி": ("chair", True), "நாற்காலிகள்": ("chair", True),
    "narkali": ("chair", True),
    # Book / Car / Bus / Phone / Bag (COCO)
    "किताब": ("book", True), "किताबें": ("book", True), "kitab": ("book", True), "புத்தகம்": ("book", True),
    "कार": ("car", True), "गाड़ी": ("car", True), "gaadi": ("car", True), "கார்": ("car", True),
    "बस": ("bus", True), "பேருந்து": ("bus", True), "பஸ்": ("bus", True),
    "फ़ोन": ("cell phone", True), "फोन": ("cell phone", True), "मोबाइल": ("cell phone", True),
    "போன்": ("cell phone", True), "மொபைல்": ("cell phone", True),
    "बैग": ("handbag", True), "थैला": ("handbag", True), "பை": ("handbag", True),
}

_LEFT_SIDE_RE = re.compile(r"\b(?:on the left|on my left|left side|leftmost|left|bain|baayin|idathu)\b|बाईं|बाएँ|இடது", re.I)
_RIGHT_SIDE_RE = re.compile(r"\b(?:on the right|on my right|right side|rightmost|right|dain|daayin|valathu)\b|दाईं|दाएँ|வலது", re.I)
_CENTER_SIDE_RE = re.compile(r"\b(?:in the middle|middle|in the center|in the centre|center|centre|beech|naduvil)\b|बीच|मध्य|நடுவில்|மையத்தில்", re.I)


def extract_spatial_side(query: str | None, *, mirrored: bool = False) -> HorizontalPos | None:
    """Detect whether the user is asking specifically about the left, center, or right side of the frame."""
    q = (query or "").strip()
    if not q:
        return None
    has_left = bool(_LEFT_SIDE_RE.search(q))
    has_right = bool(_RIGHT_SIDE_RE.search(q))
    has_center = bool(_CENTER_SIDE_RE.search(q))
    # Ignore disambiguation questions like "left or right?" where both sides are named.
    if has_left and has_right:
        return None
    side: HorizontalPos | None = "left" if has_left else "right" if has_right else "center" if has_center else None
    if side in ("left", "right") and mirrored:
        side = "right" if side == "left" else "left"
    return side


def spatial_band_box(side: HorizontalPos, width: int, height: int) -> BoundingBox:
    """Return a clean camera-relative bounding box for the requested horizontal third."""
    if side == "left":
        x1, x2 = 0.0, width * 0.38
    elif side == "right":
        x1, x2 = width * 0.62, float(width)
    else:
        x1, x2 = width * 0.30, width * 0.70
    return BoundingBox(
        x_min=round(x1, 1),
        y_min=round(height * 0.08, 1),
        x_max=round(x2, 1),
        y_max=round(height * 0.92, 1),
    )


def extract_count_target(query: str) -> tuple[str | None, bool | None]:
    """Extract requested countable noun and whether it maps to COCO-80 across EN/HI/Hinglish/TA/Tanglish."""
    m = _COUNT_TARGET_RE.search(query or "")
    if not m:
        return None, None
    raw_token = next((g for g in m.groups() if g), "").strip().lower()
    raw_token = re.sub(r"[?!.,।]+$", "", raw_token)
    if raw_token in _MULTILINGUAL_COUNT_ALIASES:
        return _MULTILINGUAL_COUNT_ALIASES[raw_token]
    raw = raw_token.rstrip("s")
    if raw in _MULTILINGUAL_COUNT_ALIASES:
        return _MULTILINGUAL_COUNT_ALIASES[raw]
    if raw in OBJECT_SYNONYMS:
        return OBJECT_SYNONYMS[raw]
    if raw + "s" in OBJECT_SYNONYMS:
        return OBJECT_SYNONYMS[raw + "s"]
    return (raw or None), False


def count_objects_from_detections(
    query: str,
    detections: list[DetectedObject],
    language: Language = "en",
) -> CountOutcome:
    """Deterministically count detected objects with honest VLM-verification flag for non-COCO items."""
    target, in_coco = extract_count_target(query)
    confident = [d for d in detections if d.confidence >= 0.45]

    if target is not None and in_coco is False:
        return CountOutcome(
            total_count=0,
            target_label=target,
            per_label={},
            spoken_text="",
            needs_vlm_verification=True,
        )

    if target is not None:
        matched = [d for d in confident if d.label == target]
        n = len(matched)
        loc = _localized(target, language)
        if language == "hi":
            txt = f"इस तस्वीर में {n} {loc} दिखाई दे रहे हैं।" if n else f"इस तस्वीर में कोई {loc} स्पष्ट रूप से दिखाई नहीं दे रहा है।"
        elif language == "ta":
            txt = f"இந்தப் படத்தில் {n} {loc} தெரிகின்றன." if n else f"இந்தப் படத்தில் எந்த {loc} தெளிவாகத் தெரியவில்லை."
        else:
            plural = target if n == 1 else f"{target}s"
            txt = f"I can see {n} {plural} in the camera view." if n else f"I cannot clearly see any {target} in the camera view."
        return CountOutcome(
            total_count=n,
            target_label=target,
            per_label={target: n} if n else {},
            spoken_text=txt,
            needs_vlm_verification=(n == 0),
        )

    counts = Counter(d.label for d in confident)
    total = sum(counts.values())
    if not total:
        if language == "hi":
            txt = "इस तस्वीर में कोई स्पष्ट वस्तु गिनी नहीं जा सकी।"
        elif language == "ta":
            txt = "இந்தப் படத்தில் எந்தப் பொருளையும் தெளிவாக எண்ண முடியவில்லை."
        else:
            txt = "I cannot clearly count any recognizable objects in this view."
        return CountOutcome(0, None, {}, txt, needs_vlm_verification=True)

    breakdown = ", ".join(f"{n} {_localized(lbl, language)}" for lbl, n in counts.most_common(4))
    if language == "hi":
        txt = f"मुझे कुल {total} वस्तुएँ दिखाई दे रही हैं: {breakdown}।"
    elif language == "ta":
        txt = f"மொத்தம் {total} பொருட்கள் தெரிகின்றன: {breakdown}."
    else:
        txt = f"I can see {total} recognizable {'object' if total == 1 else 'objects'}: {breakdown}."
    return CountOutcome(
        total_count=total,
        target_label=None,
        per_label=dict(counts),
        spoken_text=txt,
        needs_vlm_verification=False,
    )
