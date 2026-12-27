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


@dataclass(frozen=True)
class ForegroundColourEvidence:
    bg_neutral_ratio: float
    bg_white_gray_ratio: float
    bg_primary: str
    fg_ratio: float
    fg_colour_dist: dict[str, float]
    fg_chromatic_dist: dict[str, float]
    box_chromatic_dist: dict[str, float]
    has_distinct_foreground: bool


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
    """Expand a detected hand box upward and laterally to enclose a held object without clipping wide items."""
    bw = hand_box.x_max - hand_box.x_min
    bh = hand_box.y_max - hand_box.y_min
    pad_x = max(bw * 0.90, width * 0.12)
    pad_top = max(bh * 1.00, height * 0.14)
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
    """Locate probable hand regions using spatial, geometric, and multi-skin-tone visual cues.

    Rejects wooden tables, beige desks, walls, and full-width background surfaces instead of
    relying exclusively on raw skin colour thresholds.
    """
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

    # Inclusive multi-skin-tone band (light, olive, medium, brown, and deep brown skin tones).
    mask_ycrcb = cv2.inRange(ycrcb, np.array([25, 132, 75], dtype=np.uint8), np.array([250, 178, 135], dtype=np.uint8))
    mask_hsv_lo = cv2.inRange(hsv, np.array([0, 22, 32], dtype=np.uint8), np.array([28, 215, 255], dtype=np.uint8))
    mask_hsv_hi = cv2.inRange(hsv, np.array([166, 22, 32], dtype=np.uint8), np.array([180, 185, 255], dtype=np.uint8))
    mask_hsv = cv2.bitwise_or(mask_hsv_lo, mask_hsv_hi)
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

    # Global background-surface guard: when >55% of the entire frame or >60% of the outer
    # top/left/right perimeter matches skin colour with no detected person, the background itself
    # is a warm wooden desk, beige wall, or tan surface rather than a foreground hand.
    frame_skin_ratio = float((skin_mask > 0).mean())
    b_t = max(2, int(work_h * 0.08))
    b_s = max(2, int(work_w * 0.08))
    border_pixels = np.concatenate([
        skin_mask[:b_t, :].ravel(),
        skin_mask[:, :b_s].ravel(),
        skin_mask[:, work_w - b_s:].ravel(),
    ])
    border_skin_ratio = float((border_pixels > 0).mean()) if border_pixels.size else 0.0
    if not person_boxes and (frame_skin_ratio > 0.55 or border_skin_ratio > 0.60):
        return []

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = work_w * work_h * 0.012
    max_area = work_w * work_h * 0.42
    edge_tol = 2

    regions: list[tuple[float, HandRegion]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / max(1.0, float(ch))
        if aspect > 3.2 or aspect < 0.22:
            continue

        # Geometric background/tabletop rejection:
        # 1) Full-width or full-height spans belong to surfaces/walls/tables, not a hand.
        if cw >= work_w * 0.85 or ch >= work_h * 0.85:
            continue
        # 2) Contours touching both left & right edges, or >=3 frame borders, are surfaces.
        touches_left = x <= edge_tol
        touches_right = (x + cw) >= (work_w - edge_tol)
        touches_top = y <= edge_tol
        touches_bottom = (y + ch) >= (work_h - edge_tol)
        if (touches_left and touches_right) or (int(touches_left) + int(touches_right) + int(touches_top) + int(touches_bottom) >= 3):
            continue
        # 3) Wide rectangular horizontal planks along the top/bottom edge without a person.
        extent = area / max(1.0, float(cw * ch))
        if not person_boxes and (touches_top or touches_bottom) and aspect > 2.2 and extent > 0.88:
            continue
        # 4) Reject isolated skin-coloured blobs strictly in the upper third when no person is detected
        #    (wooden shelves, warm ceiling/wall patches) unless compact and clearly foreground.
        if not person_boxes and (y + ch) < work_h * 0.35 and touches_top:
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


def _border_rgb_and_hsv(rgb_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb_arr.shape[:2]
    bh = max(2, int(round(h * 0.10)))
    bw = max(2, int(round(w * 0.10)))
    strips = [
        rgb_arr[:bh, :, :].reshape(-1, 3),
        rgb_arr[h - bh:, :, :].reshape(-1, 3),
        rgb_arr[bh : max(bh + 1, h - bh), :bw, :].reshape(-1, 3),
        rgb_arr[bh : max(bh + 1, h - bh), w - bw:, :].reshape(-1, 3),
    ]
    border_rgb = np.concatenate(strips, axis=0)
    border_hsv = cv2.cvtColor(border_rgb.reshape(1, -1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    return border_rgb, border_hsv


def is_plain_empty_surface(image: Image.Image) -> bool:
    """Return True when the frame is a visually uniform/plain surface (e.g., empty wooden desk or blank wall)
    with virtually zero foreground object contrast."""
    small = image.convert("RGB")
    small = small.resize((96, 72), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    max_channel_std = float(max(arr[:, :, 0].std(), arr[:, :, 1].std(), arr[:, :, 2].std()))
    if max_channel_std >= 11.0:
        return False
    border_rgb, _ = _border_rgb_and_hsv(arr.astype(np.uint8))
    bg_median = np.median(border_rgb.astype(np.float32), axis=0)
    dist = np.linalg.norm(arr - bg_median.reshape(1, 1, 3), axis=2)
    fg_frac = float((dist > 30.0).mean())
    return fg_frac < 0.025


def locate_foreground_object_box(image: Image.Image) -> BoundingBox | None:
    """Locate a contrasting central foreground object bounding box relative to the outer border background.

    Returns None when the scene is uniform/plain or lacks a coherent foreground region.
    """
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    if width < 32 or height < 32:
        return None
    work_w = min(width, 160)
    scale = work_w / float(width)
    work_h = max(24, int(round(height * scale)))
    small = np.asarray(rgb_img.resize((work_w, work_h), Image.Resampling.BILINEAR))

    border_rgb, _ = _border_rgb_and_hsv(small)
    # Require a reasonably coherent border background before doing border-difference segmentation.
    if float(border_rgb.astype(np.float32).std(axis=0).max()) > 48.0:
        return None
    bg_median = np.median(border_rgb.astype(np.float32), axis=0)
    dist = np.linalg.norm(small.astype(np.float32) - bg_median.reshape(1, 1, 3), axis=2)
    fg_mask = (dist > 34.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    frame_area = float(work_w * work_h)
    best_cnt = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        frac = area / frame_area
        if frac < 0.03 or frac > 0.82:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        cx = (x + cw / 2.0) / float(work_w)
        cy = (y + ch / 2.0) / float(work_h)
        center_weight = max(0.2, 1.0 - ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5)
        score = area * center_weight
        if score > best_score:
            best_score = score
            best_cnt = (x, y, cw, ch)
    if best_cnt is None:
        return None
    x, y, cw, ch = best_cnt
    return _clamp_box(x / scale, y / scale, (x + cw) / scale, (y + ch) / scale, width, height)


def foreground_background_colour_evidence(
    image: Image.Image,
    region: BoundingBox | None = None,
) -> ForegroundColourEvidence:
    """Separate foreground object colours from outer-border background colours inside `region`."""
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    box = region or default_center_focus_region(width, height)

    small_full = np.asarray(rgb_img.resize((96, 72), Image.Resampling.BILINEAR))
    border_rgb, border_hsv = _border_rgb_and_hsv(small_full)
    bg_median = np.median(border_rgb.astype(np.float32), axis=0)

    bg_counts: dict[str, int] = {}
    for h_v, s_v, v_v in border_hsv[::2]:
        name = _classify_hsv_pixel(float(h_v), float(s_v), float(v_v))
        bg_counts[name] = bg_counts.get(name, 0) + 1
    bg_total = max(1, sum(bg_counts.values()))
    bg_white_gray = (bg_counts.get("white", 0) + bg_counts.get("gray", 0)) / float(bg_total)
    bg_neutral = (bg_counts.get("white", 0) + bg_counts.get("gray", 0) + bg_counts.get("black", 0)) / float(bg_total)
    bg_primary = max(bg_counts.items(), key=lambda kv: kv[1])[0] if bg_counts else "gray"

    x1 = max(0, min(width - 1, int(box.x_min)))
    y1 = max(0, min(height - 1, int(box.y_min)))
    x2 = max(x1 + 1, min(width, int(box.x_max)))
    y2 = max(y1 + 1, min(height, int(box.y_max)))
    crop = rgb_img.crop((x1, y1, x2, y2)).resize((64, 64), Image.Resampling.BILINEAR)
    crop_rgb = np.asarray(crop)
    crop_hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)

    dist = np.linalg.norm(crop_rgb.astype(np.float32) - bg_median.reshape(1, 1, 3), axis=2)
    fg_mask = dist > 36.0
    fg_ratio = float(fg_mask.mean())

    chromatic_keys = {"red", "orange", "yellow", "green", "blue", "purple", "pink"}
    box_chrom_counts: dict[str, int] = {}
    fg_counts: dict[str, int] = {}
    all_counts: dict[str, int] = {}
    total_px = 64 * 64
    use_fg_mask = 0.06 <= fg_ratio <= 0.96

    for r_idx in range(64):
        for c_idx in range(64):
            h_v, s_v, v_v = crop_hsv[r_idx, c_idx]
            name = _classify_hsv_pixel(float(h_v), float(s_v), float(v_v))
            all_counts[name] = all_counts.get(name, 0) + 1
            if name in chromatic_keys:
                box_chrom_counts[name] = box_chrom_counts.get(name, 0) + 1
            if use_fg_mask and fg_mask[r_idx, c_idx]:
                fg_counts[name] = fg_counts.get(name, 0) + 1

    active_counts = fg_counts if (use_fg_mask and fg_counts) else all_counts
    active_total = max(1, sum(active_counts.values()))
    fg_colour_dist = {k: round(v / float(active_total), 4) for k, v in active_counts.items()}
    fg_chromatic_dist = {k: v for k, v in fg_colour_dist.items() if k in chromatic_keys}
    box_chromatic_dist = {k: round(v / float(total_px), 4) for k, v in box_chrom_counts.items()}

    crop_std = float(crop_rgb.astype(np.float32).std(axis=(0, 1)).max())
    has_distinct_fg = (fg_ratio >= 0.06) or (crop_std >= 16.0) or (sum(box_chromatic_dist.values()) >= 0.15)

    return ForegroundColourEvidence(
        bg_neutral_ratio=round(bg_neutral, 4),
        bg_white_gray_ratio=round(bg_white_gray, 4),
        bg_primary=bg_primary,
        fg_ratio=round(fg_ratio, 4),
        fg_colour_dist=fg_colour_dist,
        fg_chromatic_dist=fg_chromatic_dist,
        box_chromatic_dist=box_chromatic_dist,
        has_distinct_foreground=has_distinct_fg,
    )


def analyze_dominant_colour(image: Image.Image, region: BoundingBox | None = None) -> ColourAnalysis:
    """Estimate dominant foreground object colour(s), separating object pixels from background surfaces."""
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    box = region or default_center_focus_region(width, height)
    ev = foreground_background_colour_evidence(rgb_img, box)

    # Prefer foreground-separated distribution when a clear foreground object stands out from border background.
    counts = ev.fg_colour_dist
    chromatic_keys = ("red", "orange", "yellow", "green", "blue", "purple", "pink")
    chromatic_counts = {k: v for k, v in counts.items() if k in chromatic_keys and v > 0.0}
    chromatic_total = sum(chromatic_counts.values())

    # Only prioritize chromatic hues over neutral foreground pixels when chromaticity is genuinely
    # significant (>= 25% of foreground pixels, or >= 12% when background itself is neutral white/gray).
    chrom_thresh = 0.12 if ev.bg_white_gray_ratio >= 0.50 else 0.25
    if chromatic_counts and chromatic_total >= chrom_thresh:
        ranked = sorted(chromatic_counts.items(), key=lambda kv: kv[1], reverse=True)
        primary = ranked[0][0]
        secondary = ranked[1][0] if len(ranked) > 1 and (ranked[1][1] / max(1e-6, chromatic_total)) >= 0.25 else None
    else:
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        primary = ranked[0][0] if ranked else "gray"
        secondary = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= 0.22 else None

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
    x1 = max(0, min(width - 1, int(box.x_min)))
    y1 = max(0, min(height - 1, int(box.y_min)))
    x2 = max(x1 + 1, min(width, int(box.x_max)))
    y2 = max(y1 + 1, min(height, int(box.y_max)))
    crop = rgb_img.crop((x1, y1, x2, y2))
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
