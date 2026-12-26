"""Phases A11 & A12 — Continuous Visual Intelligence & Bounded Proactive Accessibility Engine.

Provides fast, bounded, per-session continuous frame observation without ever invoking the
expensive local VLM on passive frames:
- Perceptual dHash (64-bit) frame deduplication skips redundant YOLO runs on unchanged views.
- Stale-frame timestamp rejection prevents out-of-order async uploads from regressing state.
- Conservative 2D IoU object tracking reports `appeared`, `moved`, and `outside_view_possible`.
- Lightweight OpenCV edge-density heuristic estimates whether readable text is likely visible.
- Optional, disabled-by-default proactive events (`proactive_enabled=False`) with strict
  cooldowns and deduplication (`target_object_found`, `text_visible`, `scene_changed`,
  `capture_ready`) — never claiming obstacle-free paths or safe navigation.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from ..language import Language
from ..schemas import BoundingBox, DetectedObject, ImageDimensions
from .image_quality import assess_image_quality
from .spatial_reasoning import analyze_spatial_layout

MAX_OBSERVE_SESSIONS = 64
OBSERVE_TTL_SECONDS = 900.0
DHASH_DUPLICATE_BITS = 5
PROACTIVE_COOLDOWN_SECONDS = 8.0

ProactiveEventKind = Literal["target_object_found", "text_visible", "scene_changed", "capture_ready"]


def compute_dhash(image: Image.Image) -> int:
    """Compute a fast 64-bit perceptual difference hash (9x8 grayscale)."""
    small = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def estimate_text_presence(image: Image.Image) -> bool:
    """Fast edge-density heuristic indicating whether printed text/signage is likely in view."""
    work = image.convert("L")
    work.thumbnail((256, 256))
    arr = np.asarray(work)
    if arr.mean() < 30.0:
        return False
    lap = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    if lap < 45.0:
        return False
    sobel_x = cv2.Sobel(arr, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(arr, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(sobel_x, sobel_y)
    strong_edges = float((mag > 90.0).mean())
    # Printed text produces concentrated medium-high stroke edge density (not solid flat or pure noise).
    return 0.035 <= strong_edges <= 0.42


@dataclass
class _TrackedObj:
    track_id: str
    label: str
    box: BoundingBox
    position: str
    last_seen: float


@dataclass
class _SessionObserveState:
    last_touch: float = field(default_factory=monotonic)
    last_client_ts_ms: int = 0
    last_request_seq: int = 0
    last_dhash: int | None = None
    duplicate_streak: int = 0
    stable_frame_streak: int = 0
    next_track_num: int = 0
    tracks: list[_TrackedObj] = field(default_factory=list)
    last_signature: str = ""
    last_announced_signature: str = ""
    last_proactive_at: dict[str, float] = field(default_factory=dict)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x_min, b.x_min), max(a.y_min, b.y_min)
    ix2, iy2 = min(a.x_max, b.x_max), min(a.y_max, b.y_max)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a.x_max - a.x_min) * max(0.0, a.y_max - a.y_min)
    ba = max(0.0, b.x_max - b.x_min) * max(0.0, b.y_max - b.y_min)
    return inter / max(1e-6, aa + ba - inter)


class ContinuousVisionManager:
    """Thread-safe bounded continuous observation manager (per authenticated session)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionObserveState] = {}

    def _evict_locked(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if now - v.last_touch > OBSERVE_TTL_SECONDS]
        for k in expired:
            del self._sessions[k]
        while len(self._sessions) >= MAX_OBSERVE_SESSIONS:
            oldest = min(self._sessions, key=lambda k: self._sessions[k].last_touch)
            del self._sessions[oldest]

    def _get_locked(self, session_id: str, now: float) -> _SessionObserveState:
        self._evict_locked(now)
        st = self._sessions.get(session_id)
        if st is None:
            st = _SessionObserveState(last_touch=now)
            self._sessions[session_id] = st
        else:
            st.last_touch = now
        return st

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def check_frame_admission(
        self,
        session_id: str,
        image: Image.Image,
        *,
        client_timestamp_ms: int | None = None,
        request_seq: int | None = None,
    ) -> tuple[bool, bool, int, int]:
        """Return (stale_or_superseded_rejected, duplicate_skipped, dhash_val, recommended_next_ms)."""
        now = monotonic()
        dhash = compute_dhash(image)
        with self._lock:
            st = self._get_locked(session_id, now)
            if request_seq is not None and request_seq > 0:
                if request_seq < st.last_request_seq:
                    return True, False, dhash, 2500
                st.last_request_seq = request_seq
            if client_timestamp_ms is not None and client_timestamp_ms > 0:
                if client_timestamp_ms < st.last_client_ts_ms:
                    return True, False, dhash, 2500
                st.last_client_ts_ms = client_timestamp_ms
            if st.last_dhash is not None and hamming_distance(st.last_dhash, dhash) <= DHASH_DUPLICATE_BITS:
                st.duplicate_streak += 1
                next_ms = min(8000, 3500 + st.duplicate_streak * 1200)
                return False, True, dhash, next_ms
            st.last_dhash = dhash
            st.duplicate_streak = 0
            return False, False, dhash, 3000

    def update_after_detection(
        self,
        session_id: str,
        image: Image.Image,
        detections: list[DetectedObject],
        image_size: ImageDimensions,
        *,
        language: Language = "en",
        mirrored: bool = False,
        proactive_enabled: bool = False,
        watch_object: str | None = None,
    ) -> dict:
        """Update conservative object tracks, quality guidance, and bounded proactive events."""
        now = monotonic()
        iq = assess_image_quality(image, detections, mirrored=mirrored)
        guidance = iq.to_structured_guidance(language)
        text_likely = estimate_text_presence(image)
        summaries, relations = analyze_spatial_layout(detections, image_size, mirrored=mirrored)

        confident = [d for d in detections if d.confidence >= 0.60]
        events: list[dict] = []
        proactive_notifications: list[dict] = []

        with self._lock:
            st = self._get_locked(session_id, now)
            matched_prev: set[str] = set()
            next_tracks: list[_TrackedObj] = []

            for obj in confident[:8]:
                best = None
                best_iou = 0.0
                for prev in st.tracks:
                    if prev.label == obj.label and prev.track_id not in matched_prev:
                        ov = _iou(prev.box, obj.bounding_box)
                        if ov > best_iou:
                            best_iou = ov
                            best = prev
                pos = {"left": "right", "right": "left"}.get(obj.position, obj.position) if mirrored else obj.position
                if best is not None and best_iou >= 0.15:
                    matched_prev.add(best.track_id)
                    if best.position != pos:
                        events.append({"kind": "moved", "label": obj.label, "position": pos, "track_id": best.track_id})
                    next_tracks.append(_TrackedObj(best.track_id, obj.label, obj.bounding_box, pos, now))
                else:
                    st.next_track_num += 1
                    tid = f"t{st.next_track_num}"
                    events.append({"kind": "appeared", "label": obj.label, "position": pos, "track_id": tid})
                    next_tracks.append(_TrackedObj(tid, obj.label, obj.bounding_box, pos, now))

            for prev in st.tracks:
                if prev.track_id not in matched_prev:
                    events.append({"kind": "outside_view_possible", "label": prev.label, "track_id": prev.track_id})

            st.tracks = next_tracks
            labels = sorted({t.label for t in next_tracks if t.label != "person"})
            signature = "|".join(labels)
            scene_changed = signature != st.last_signature and bool(signature or st.last_signature)
            st.last_signature = signature
            if scene_changed:
                st.stable_frame_streak = 0
            else:
                st.stable_frame_streak += 1

            def _can_emit(kind: ProactiveEventKind, key: str) -> bool:
                ck = f"{kind}:{key}"
                last_t = st.last_proactive_at.get(ck, -1e9)
                if now - last_t < PROACTIVE_COOLDOWN_SECONDS:
                    return False
                st.last_proactive_at[ck] = now
                return True

            if proactive_enabled:
                watch_clean = (watch_object or "").strip().lower()
                if watch_clean:
                    hit = next((t for t in next_tracks if t.label.lower() == watch_clean), None)
                    if hit and _can_emit("target_object_found", watch_clean):
                        proactive_notifications.append({
                            "kind": "target_object_found",
                            "label": hit.label,
                            "position": hit.position,
                            "message": f"The {hit.label} is visible on your {hit.position}." if hit.position != "center" else f"The {hit.label} is visible in the center.",
                        })
                # Suppress repeated announcements of unchanged surroundings even across lighting jitter.
                if scene_changed and labels and signature != st.last_announced_signature and _can_emit("scene_changed", signature):
                    st.last_announced_signature = signature
                    proactive_notifications.append({
                        "kind": "scene_changed",
                        "labels": labels[:3],
                        "message": f"Visible objects changed: {', '.join(labels[:3])}.",
                    })
                if text_likely and guidance["capture_ready"] and _can_emit("text_visible", "text"):
                    proactive_notifications.append({
                        "kind": "text_visible",
                        "message": "Printed text appears visible in the frame if you would like me to read it.",
                    })

            # Thermal-aware adaptive backoff on Apple Silicon M4 when surroundings remain stable.
            recommended_next_ms = 2500 if scene_changed else min(7500, 4500 + st.stable_frame_streak * 750)

        return {
            "skipped_duplicate": False,
            "stale_rejected": False,
            "scene_changed": scene_changed,
            "text_likely_visible": text_likely,
            "recommended_next_ms": recommended_next_ms,
            "tracks": [
                {"track_id": t.track_id, "label": t.label, "position": t.position}
                for t in next_tracks
            ],
            "tracking_events": events,
            "spatial_relations": [
                {"subject": r.subject, "relation": r.relation, "reference": r.reference}
                for r in relations
            ],
            "guidance": guidance,
            "proactive_enabled": proactive_enabled,
            "proactive_notifications": proactive_notifications,
        }


continuous_vision_manager = ContinuousVisionManager()
