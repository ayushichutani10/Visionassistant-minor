"""Phases A35–A39 Automated Unit, Integration & Adversarial Regression Tests."""

from __future__ import annotations

import io
import math
import struct
import wave
from datetime import date

import pytest
from PIL import Image, ImageDraw

from backend.app.agent.followups import READ
from backend.app.config import ExpirySettings
from backend.app.schemas import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    ImageDimensions,
    OCRResult,
    TextRegion,
)
from backend.app.services.continuous_vision import ContinuousVisionManager, compute_dhash
from backend.app.services.document_understanding import extract_structured_document
from backend.app.services.expiry_dates import resolve_expiry
from backend.app.services.hand_localization import chromatic_foreground_stats
from backend.app.services.hybrid_visual import evaluate_contextual_scene
from backend.app.services.image_quality import assess_image_quality
from backend.app.services.local_stt import _normalize_pcm_wav_if_quiet, validate_wav_audio
from backend.app.services.spatial_reasoning import spatial_band_box
from backend.app.services.visual_memory import VisualMemory
from backend.app.services.visual_query import classify_visual_query
from backend.app.services.vlm_provider import ContextualVisualResult


def _ocr_from_lines(lines: list[str], conf: float = 0.92) -> OCRResult:
    regions = [
        TextRegion(
            text=ln,
            confidence=conf,
            bounding_box=BoundingBox(x_min=10, y_min=10 + i * 32, x_max=400, y_max=34 + i * 32),
        )
        for i, ln in enumerate(lines)
    ]
    return OCRResult(text="\n".join(lines), regions=regions, image_size=ImageDimensions(width=640, height=480), languages=["en"])


def _make_wav(duration_s: float = 0.4, amplitude: int = 1200, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(sample_rate * duration_s)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n)]
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


# ── Phase A35: Advanced Expiry & Document Intelligence ───────────────────────


def test_a35_same_line_mfg_exp_abbreviations_and_safety_guard():
    settings = ExpirySettings()
    today = date(2026, 12, 25)

    # Valid same-line Indian packaging abbreviations (not expired)
    r_ok = resolve_expiry(_ocr_from_lines(["MFG.DT.: 01/2025  |  EXP.DT.: 12/2028"]), today, settings)
    assert r_ok.status == "not_expired" and r_ok.normalized_date == "2028-12"

    # Valid same-line expired product
    r_exp = resolve_expiry(_ocr_from_lines(["MFD: 01/2023   EXP: 01/2024"]), today, settings)
    assert r_exp.status == "expired" and r_exp.normalized_date == "2024-01"

    # Contradictory MFG > EXP MUST stay safely rejected as ambiguous (`reference_after_expiry`)
    r_bad = resolve_expiry(_ocr_from_lines(["MFG: 02/2026   EXP: 01/2024"]), today, settings)
    assert r_bad.status == "ambiguous" and r_bad.reason == "reference_after_expiry"

    # Ambiguous DD/MM vs MM/DD format must NEVER guess
    r_amb = resolve_expiry(_ocr_from_lines(["EXP: 04/05/2028"]), today, settings)
    assert r_amb.status == "ambiguous" and r_amb.reason == "ambiguous_format"


def test_a35_multilingual_relative_best_before_and_receipt_line_items():
    settings = ExpirySettings()
    today = date(2026, 5, 1)

    r_en = resolve_expiry(_ocr_from_lines(["MFD: 01/2026", "Best before 12 months from mfd"]), today, settings)
    assert r_en.status == "not_expired" and r_en.normalized_date == "2027-01"

    r_hi = resolve_expiry(_ocr_from_lines(["निर्माण तिथि: 01/2026", "सर्वोत्तम उपयोग निर्माण तिथि से 6 महीने"]), today, settings)
    assert r_hi.status == "not_expired" and r_hi.normalized_date == "2026-07"

    r_ta = resolve_expiry(_ocr_from_lines(["தயாரிப்பு தேதி: 01/2026", "சிறந்த பயன்பாட்டு தயாரிப்பு தேதியிலிருந்து 12 மாதங்கள்"]), today, settings)
    assert r_ta.status == "not_expired" and r_ta.normalized_date == "2027-01"

    receipt = (
        "METRO MART\n"
        "2x Filter Coffee   Rs. 180.00\n"
        "Oats 500g          Rs. 140.00\n"
        "SUBTOTAL: Rs. 320.00\n"
        "GST 5%: Rs. 16.00\n"
        "GRAND TOTAL: Rs. 336.00\n"
    )
    doc = extract_structured_document(receipt, "Summarize this receipt", ocr_confidence=0.93)
    assert doc.document_kind == "receipt"
    assert doc.subtotal_amount == "320.00"
    assert doc.tax_amount == "16.00"
    assert doc.total_amount == "336.00"
    assert len(doc.line_items) == 2
    assert doc.line_items[0]["quantity"] == "2"


# ── Phase A36: Visual Generalization & Grounding ─────────────────────────────


def test_a36_chromatic_foreground_cross_check_fixes_white_wall_without_breaking_white_shirt():
    # Blue bottle on white wall -> chromatic ratio >= 0.15 triggers grounded blue correction
    img_blue_bottle = Image.new("RGB", (600, 400), (246, 246, 246))
    ImageDraw.Draw(img_blue_bottle).rectangle([420, 90, 540, 340], fill=(28, 88, 210))
    col, ratio = chromatic_foreground_stats(img_blue_bottle, spatial_band_box("right", 600, 400))
    assert col == "blue" and ratio >= 0.15

    # Genuinely white shirt on light gray background -> chromatic ratio ~0.0 -> keeps "white"
    img_white_shirt = Image.new("RGB", (600, 400), (210, 212, 215))
    ImageDraw.Draw(img_white_shirt).rectangle([400, 70, 560, 350], fill=(250, 250, 252))
    col_w, ratio_w = chromatic_foreground_stats(img_white_shirt, spatial_band_box("right", 600, 400))
    assert ratio_w < 0.05

    class _WhiteWallVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, *args, **kwargs):
            return ContextualVisualResult("வெள்ளை (white)", None, "moderate", "ollama_local", "qwen2.5vl:3b", 50.0)

    det_empty = DetectionResult(count=0, objects=[], image_size=ImageDimensions(width=600, height=400))
    out_blue = evaluate_contextual_scene(
        "வலது பக்கத்தில் உள்ள பாட்டில் என்ன நிறம்?", det_empty, "ta", image=img_blue_bottle, vlm_provider=_WhiteWallVLM()
    )
    assert out_blue is not None and "நீலம்" in out_blue.spoken_text

    out_white = evaluate_contextual_scene(
        "வலது பக்கத்தில் உள்ள சட்டை என்ன நிறம்?", det_empty, "ta", image=img_white_shirt, vlm_provider=_WhiteWallVLM()
    )
    assert out_white is not None and "வெள்ளை" in out_white.spoken_text


def test_a36_non_hand_held_prompt_does_not_force_imaginary_hand():
    seen_hints: list[str] = []

    class _CaptureVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, image, query, **kwargs):
            seen_hints.append(kwargs.get("focus_hint") or "")
            return ContextualVisualResult("यह एक काला चश्मा है।", None, "moderate", "ollama_local", "qwen2.5vl:3b", 50.0)

    # Pure cool gray/black eyeglasses drawing (no skin-tone hand contours)
    img = Image.new("RGB", (600, 400), (225, 228, 232))
    ImageDraw.Draw(img).rectangle([160, 150, 440, 250], outline=(20, 20, 25), width=10)
    det_empty = DetectionResult(count=0, objects=[], image_size=ImageDimensions(width=600, height=400))
    out = evaluate_contextual_scene("मेरे हाथ में क्या है?", det_empty, "hi", image=img, vlm_provider=_CaptureVLM())
    assert out is not None and "चश्मा" in out.spoken_text
    assert seen_hints and "do NOT invent a hand" in seen_hints[0]


# ── Phase A37: Conversational Visual Intelligence & Stale-Context Prevention ─


def test_a37_visual_memory_detects_scene_switch_via_dhash_and_blocks_stale_context():
    mem = VisualMemory()
    # Frame 1: dark top / bright bottom pattern
    im1 = Image.new("RGB", (160, 120), (20, 20, 20))
    ImageDraw.Draw(im1).rectangle([0, 60, 160, 120], fill=(240, 240, 240))
    h1 = compute_dhash(im1)
    mem.register_frame(frame_dhash=h1)
    mem.record_turn(query="What am I holding?", response_text="A green water bottle.", detected_objects=("bottle",), frame_dhash=h1)

    # Frame 2: completely different alternating high-contrast checkerboard pattern -> big dHash jump
    im2 = Image.new("RGB", (160, 120), (240, 240, 240))
    d2 = ImageDraw.Draw(im2)
    for x in range(0, 160, 20):
        for y in range(0, 120, 20):
            if ((x // 20) + (y // 20)) % 2 == 0:
                d2.rectangle([x, y, x + 20, y + 20], fill=(15, 15, 15))
    h2 = compute_dhash(im2)
    assert mem.is_context_switched(h2) is True

    seen_hist: list[tuple] = []

    class _HistCheckVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, image, query, **kwargs):
            seen_hist.append(kwargs.get("conversation_history", ()))
            return ContextualVisualResult("A black keyboard.", None, "moderate", "ollama_local", "qwen2.5vl:3b", 40.0)

    det_empty = DetectionResult(count=0, objects=[], image_size=ImageDimensions(width=160, height=120))
    evaluate_contextual_scene(
        "What colour is it?",
        det_empty,
        "en",
        image=im2,
        conversation_history=mem.as_pairs(),
        visual_memory=mem,
        vlm_provider=_HistCheckVLM(),
    )
    # Stale prior bottle history MUST be cleared on unrelated scene switch!
    assert seen_hist == [()]
    assert "can you read the label again" in READ
    assert classify_visual_query("Is its cap open?").refers_to_active_subject is True
    assert classify_visual_query("What is beside it?").refers_to_active_subject is True


# ── Phase A38 & A39: Quiet-PCM Normalization, Request Preemption & Ready Cue ─


def test_a38_quiet_pcm_normalization_and_a39_continuous_vision_controls():
    quiet_wav = _make_wav(0.4, amplitude=900)
    rep_before = validate_wav_audio(quiet_wav)
    assert rep_before.valid is True and rep_before.is_silence is False and rep_before.rms_normalized < 0.08

    boosted = _normalize_pcm_wav_if_quiet(quiet_wav, rep_before)
    rep_after = validate_wav_audio(boosted)
    assert rep_after.valid is True and rep_after.rms_normalized > rep_before.rms_normalized * 2.0

    # Phase A39: Request-sequence preemption & unchanged-scene suppression
    mgr = ContinuousVisionManager()
    im_a = Image.new("RGB", (320, 240), (140, 145, 150))
    ImageDraw.Draw(im_a).rectangle([60, 60, 200, 190], fill=(30, 80, 180))
    stale1, dup1, _, _ = mgr.check_frame_admission("s1", im_a, client_timestamp_ms=1000, request_seq=5)
    assert stale1 is False and dup1 is False
    # Out-of-order superseded sequence 4 < 5 MUST be rejected even with newer timestamp!
    stale2, _, _, _ = mgr.check_frame_admission("s1", im_a, client_timestamp_ms=2000, request_seq=4)
    assert stale2 is True

    # Phase A39: General ready guidance cue populated in EN/HI/TA
    sharp = Image.new("RGB", (320, 240), (160, 165, 170))
    d = ImageDraw.Draw(sharp)
    for x in range(20, 300, 30):
        d.rectangle([x, 40, x + 15, 200], fill=(30, 40, 50))
    iq = assess_image_quality(sharp, [])
    sg = iq.to_structured_guidance("en", task="general")
    assert sg["capture_ready"] is True and bool(sg["spoken_guidance"])
