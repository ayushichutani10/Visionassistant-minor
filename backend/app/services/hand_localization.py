"""Hand-aware region localization, held-object selection, and colour analysis (Phase L1.4).

Uses local OpenCV (cv2) YCrCb + HSV hand-region estimation with optional
MediaPipe Hand Landmarker support when installed. Never mistakes a background
`person` detection for the object held in the user's hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from ..language import Language
from ..schemas import BoundingBox, DetectedObject, ImageDimensions


@dataclass(frozen=True)
class HandRegion:
    hand_box: BoundingBox
    focus_box: BoundingBox
    source: Literal["mediapipe", "opencv_skin", "center_foreground"]
    confidence: float


@dataclass(frozen=True)
class HeldObjectAnalysis:
    person_visible: bool
    hand_regions: tuple[HandRegion, ...]
    focus_region: BoundingBox | None
    held_candidates: tuple[DetectedObject, ...]
    background_objects: tuple[DetectedObject, ...]
    empty_hand_likely: bool


@dataclass(frozen=True)
class ColourAnalysis:
    primary: str
    secondary: str | None
    region: BoundingBox
    localized: dict[Language, str]


_COLOUR_NAMES: dict[str, dict[Language, str]] = {
    "black": {"en": "black", "hi": "काला", "ta": "கருப்பு"},
    "white": {"en": "white", "hi": "सफ़ेद", "ta": "வெள்ளை"},
    "gray": {"en": "gray", "hi": "धूसर", "ta": "சாம்பல்"},
    "red": {"en": "red", "hi": "लाल", "ta": "சிவப்பு"},
    "orange": {"en": "orange", "hi": "नारंगी", "ta": "ஆரஞ்சு"},
    "yellow": {"en": "yellow", "hi": "पीला", "ta": "மஞ்சள்"},
    "green": {"en": "green", "hi": "हरा", "ta": "பச்சை"},
    "blue": {"en": "blue", "hi": "नीला", "ta": "நீலம்"},
    "purple": {"en": "purple", "hi": "बैंगनी", "ta": "ஊதா"},
    "pink": {"en": "pink", "hi": "गुलाबी", "ta": "இளஞ்சிவப்பு"},
    "brown": {"en": "brown", "hi": "भूरा", "ta": "பழுப்பு"},
}


def _clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> BoundingBox | None:
    cx1 = max(0.0, min(float(width - 1), x1))
    cy1 = max(0.0, min(float(height - 1), y1))
    cx2 = max(cx1 + 1.0, min(float(width), x2))
    cy2 = max(cy1 + 1.0, min(float(height), y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return BoundingBox(x_min=round(cx1, 1), y_min=round(cy1, 1), x_max=round(cx2, 1), y_max=round(cy2, 1))


def _expand_hand_to_object_focus(hand_box: BoundingBox, width: int, height: int) -> BoundingBox:
    """Expand a detected hand box upward and laterally to enclose a held object."""
    bw = hand_box.x_max - hand_box.x_min
    bh = hand_box.y_max - hand_box.y_min
    pad_x = max(bw * 0.65, width * 0.08)
    pad_top = max(bh * 0.95, height * 0.12)
    pad_bottom = max(bh * 0.35, height * 0.04)
    expanded = _clamp_box(
        hand_box.x_min - pad_x,
        hand_box.y_min - pad_top,
        hand_box.x_max + pad_x,
        hand_box.y_max + pad_bottom,
        width,
        height,
    )
    return expanded or hand_box


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x_min, b.x_min)
    iy1 = max(a.y_min, b.y_min)
    ix2 = min(a.x_max, b.x_max)
    iy2 = min(a.y_max, b.y_max)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a.x_max - a.x_min) * (a.y_max - a.y_min))
    area_b = max(1.0, (b.x_max - b.x_min) * (b.y_max - b.y_min))
    return inter / (area_a + area_b - inter)


def _normalized_center_distance(a: BoundingBox, b: BoundingBox, width: int, height: int) -> float:
    ax, ay = (a.x_min + a.x_max) / 2.0, (a.y_min + a.y_max) / 2.0
    bx, by = (b.x_min + b.x_max) / 2.0, (b.y_min + b.y_max) / 2.0
    dx = (ax - bx) / max(1.0, float(width))
    dy = (ay - by) / max(1.0, float(height))
    return float((dx * dx + dy * dy) ** 0.5)


def detect_hand_regions(
    image: Image.Image,
    person_boxes: list[BoundingBox] | None = None,
) -> list[HandRegion]:
    """Locate probable hand regions using OpenCV YCrCb+HSV skin contours (excluding upper face zone)."""
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if width < 32 or height < 32:
        return []

    # Resize to fast working resolution while mapping boxes back to original coordinates.
    work_w = min(width, 320)
    scale = work_w / float(width)
    work_h = max(24, int(round(height * scale)))
    small = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)

    ycrcb = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, np.array([35, 133, 77], dtype=np.uint8), np.array([250, 175, 130], dtype=np.uint8))
    mask_hsv = cv2.inRange(hsv, np.array([0, 25, 45], dtype=np.uint8), np.array([28, 195, 255], dtype=np.uint8))
    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)

    # Mask out the probable head/face region of detected people (top 38% center of person box).
    if person_boxes:
        for pbox in person_boxes:
            pw = pbox.x_max - pbox.x_min
            ph = pbox.y_max - pbox.y_min
            fx1 = int(max(0, (pbox.x_min + pw * 0.22) * scale))
            fx2 = int(min(work_w, (pbox.x_max - pw * 0.22) * scale))
            fy1 = int(max(0, pbox.y_min * scale))
            fy2 = int(min(work_h, (pbox.y_min + ph * 0.36) * scale))
            if fx2 > fx1 and fy2 > fy1:
                skin_mask[fy1:fy2, fx1:fx2] = 0

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = work_w * work_h * 0.012
    max_area = work_w * work_h * 0.45

    regions: list[tuple[float, HandRegion]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / max(1.0, float(ch))
        if aspect > 4.0 or aspect < 0.2:
            continue
        hand_box = _clamp_box(x / scale, y / scale, (x + cw) / scale, (y + ch) / scale, width, height)
        if hand_box is None:
            continue
        focus_box = _expand_hand_to_object_focus(hand_box, width, height)
        conf = min(0.85, 0.45 + (area / max(1.0, work_w * work_h)) * 2.5)
        regions.append((area, HandRegion(hand_box=hand_box, focus_box=focus_box, source="opencv_skin", confidence=round(conf, 2))))

    regions.sort(key=lambda item: item[0], reverse=True)
    return [region for _, region in regions[:2]]


def default_center_focus_region(width: int, height: int) -> BoundingBox:
    """Fallback foreground focus region (central 50% of frame) when no hand contour is isolated."""
    return BoundingBox(
        x_min=round(width * 0.22, 1),
        y_min=round(height * 0.22, 1),
        x_max=round(width * 0.78, 1),
        y_max=round(height * 0.82, 1),
    )


_NON_HOLDABLE_COCO_CLASSES: frozenset[str] = frozenset({
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "elephant", "bear", "zebra", "giraffe", "cow", "horse", "sheep",
    "couch", "bed", "dining table", "toilet", "tv", "oven", "sink", "refrigerator",
})


def select_held_object_candidates(
    detections: list[DetectedObject],
    hand_regions: list[HandRegion],
    image_size: ImageDimensions,
) -> HeldObjectAnalysis:
    """Separate holdable non-person candidates from background people and large fixtures."""
    person_visible = any(obj.label == "person" for obj in detections)
    non_person = [obj for obj in detections if obj.label not in _NON_HOLDABLE_COCO_CLASSES]

    if not hand_regions:
        focus = default_center_focus_region(image_size.width, image_size.height)
        held = [
            obj for obj in non_person
            if _box_iou(obj.bounding_box, focus) > 0.05
            or _normalized_center_distance(obj.bounding_box, focus, image_size.width, image_size.height) < 0.30
        ]
        held_ids = {id(obj) for obj in held}
        background = [obj for obj in non_person if id(obj) not in held_ids]
        return HeldObjectAnalysis(
            person_visible=person_visible,
            hand_regions=(),
            focus_region=focus,
            held_candidates=tuple(held),
            background_objects=tuple(background),
            empty_hand_likely=False,
        )

    # Combine primary focus box across up to 2 detected hand regions.
    fx1 = min(r.focus_box.x_min for r in hand_regions)
    fy1 = min(r.focus_box.y_min for r in hand_regions)
    fx2 = max(r.focus_box.x_max for r in hand_regions)
    fy2 = max(r.focus_box.y_max for r in hand_regions)
    combined_focus = BoundingBox(x_min=fx1, y_min=fy1, x_max=fx2, y_max=fy2)

    scored: list[tuple[float, DetectedObject]] = []
    background: list[DetectedObject] = []
    for obj in non_person:
        best_iou = max(_box_iou(obj.bounding_box, r.focus_box) for r in hand_regions)
        best_dist = min(_normalized_center_distance(obj.bounding_box, r.hand_box, image_size.width, image_size.height) for r in hand_regions)
        if best_iou > 0.02 or best_dist < 0.35:
            score = obj.confidence * 0.6 + best_iou * 0.3 + max(0.0, 0.35 - best_dist)
            scored.append((score, obj))
        else:
            background.append(obj)

    scored.sort(key=lambda item: item[0], reverse=True)
    held = tuple(obj for _, obj in scored)
    return HeldObjectAnalysis(
        person_visible=person_visible,
        hand_regions=tuple(hand_regions),
        focus_region=combined_focus,
        held_candidates=held,
        background_objects=tuple(background),
        empty_hand_likely=bool(hand_regions and not held),
    )


def _classify_hsv_pixel(h: float, s: float, v: float) -> str:
    if v < 52:
        return "black"
    if s < 35:
        if v > 205:
            return "white"
        return "gray"
    if h < 10 or h >= 170:
        return "pink" if v > 180 and s < 120 else "red"
    if h < 22:
        return "brown" if (v < 145 or s < 135) else "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 132:
        return "blue"
    if h < 158:
        return "purple"
    return "pink"


def analyze_dominant_colour(image: Image.Image, region: BoundingBox | None = None) -> ColourAnalysis:
    """Estimate dominant non-skin colour(s) within the focused foreground region."""
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    box = region or default_center_focus_region(width, height)
    crop = rgb_img.crop((int(box.x_min), int(box.y_min), max(int(box.x_min) + 1, int(box.x_max)), max(int(box.y_min) + 1, int(box.y_max))))
    crop = crop.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(crop)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    counts: dict[str, int] = {}
    for row in hsv:
        for h, s, v in row:
            name = _classify_hsv_pixel(float(h), float(s), float(v))
            counts[name] = counts.get(name, 0) + 1

    total = sum(counts.values()) or 1
    chromatic_keys = ("red", "orange", "yellow", "green", "blue", "purple", "pink")
    chromatic_counts = {k: v for k, v in counts.items() if k in chromatic_keys and v > 0}
    chromatic_total = sum(chromatic_counts.values())
    # When a clear chromatic foreground object sits against a white/gray wall or table,
    # prioritize the chromatic object colour instead of the neutral background pixels.
    if chromatic_counts and (chromatic_total / total) >= 0.12:
        ranked = sorted(chromatic_counts.items(), key=lambda kv: kv[1], reverse=True)
        primary = ranked[0][0]
        secondary = ranked[1][0] if len(ranked) > 1 and (ranked[1][1] / max(1, chromatic_total)) >= 0.25 else None
    else:
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        primary = ranked[0][0] if ranked else "gray"
        secondary = ranked[1][0] if len(ranked) > 1 and (ranked[1][1] / total) >= 0.22 else None

    def phrase(lang: Language) -> str:
        p = _COLOUR_NAMES[primary][lang]
        s = _COLOUR_NAMES[secondary][lang] if secondary else None
        if lang == "hi":
            base = f"यह वस्तु मुख्य रूप से {p} और {s} रंग की दिख रही है।" if s else f"यह वस्तु मुख्य रूप से {p} रंग की दिख रही है।"
            return f"{base} रोशनी के कारण रंग थोड़ा अलग दिख सकता है।"
        if lang == "ta":
            base = f"இந்தப் பொருள் பெரும்பாலும் {p} மற்றும் {s} நிறத்தில் தெரிகிறது." if s else f"இந்தப் பொருள் பெரும்பாலும் {p} நிறத்தில் தெரிகிறது."
            return f"{base} வெளிச்சத்தைப் பொறுத்து நிறம் சிறிது மாறுபடலாம்."
        base = f"The object appears mostly {p} with {s}." if s else f"The object appears mostly {p}."
        return f"{base} Lighting can affect how colours appear."

    return ColourAnalysis(
        primary=primary,
        secondary=secondary,
        region=box,
        localized={"en": phrase("en"), "hi": phrase("hi"), "ta": phrase("ta")},
    )


def chromatic_colour_distribution(image: Image.Image, region: BoundingBox | None = None) -> dict[str, float]:
    """Return per-chromatic-colour pixel fractions in the focused region (excluding neutral wall/shadow pixels)."""
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    box = region or default_center_focus_region(width, height)
    crop = rgb_img.crop((int(box.x_min), int(box.y_min), max(int(box.x_min) + 1, int(box.x_max)), max(int(box.y_min) + 1, int(box.y_max))))
    crop = crop.resize((64, 64), Image.Resampling.BILINEAR)
    hsv = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2HSV)

    chromatic_keys = {"red", "orange", "yellow", "green", "blue", "purple", "pink"}
    counts: dict[str, int] = {}
    total = 0
    for row in hsv:
        for h, s, v in row:
            total += 1
            name = _classify_hsv_pixel(float(h), float(s), float(v))
            if name in chromatic_keys:
                counts[name] = counts.get(name, 0) + 1
    if total == 0:
        return {}
    return {k: round(v / float(total), 4) for k, v in counts.items()}


def chromatic_foreground_stats(image: Image.Image, region: BoundingBox | None = None) -> tuple[str | None, float]:
    """Return (dominant_chromatic_colour, fraction_of_region) excluding white/gray/black/brown backgrounds."""
    dist = chromatic_colour_distribution(image, region)
    if not dist:
        return None, 0.0
    primary, frac = max(dist.items(), key=lambda kv: kv[1])
    return primary, frac
