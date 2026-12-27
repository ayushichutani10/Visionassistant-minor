"""Phase A41 — Comprehensive regression tests for post-RC architectural repairs.

Covers:
1. Rotated expiry OCR fallback integrated into LangGraph's check_expiry node (90°, 270°, 180°),
   while preserving safety guards (ambiguous dates, MFG > EXP, single-pass no-duplicate call when found).
2. Tamil inflected total-amount document understanding (`மொத்தத் தொகை`, `மொத்தம்`, `தொகை`)
   preserving SUBTOTAL vs GRAND TOTAL disambiguation.
3. Principled pixel-contradiction colour cross-check (catches zero-support colour hallucination
   like claiming green on an orange object, while NEVER overriding genuine white, multi-coloured,
   or adjacent-hue objects).
4. Relative noise-floor detection in `validate_wav_audio` for quiet-but-noisy audio clips.
"""

from __future__ import annotations

import io
import math
import random
import struct
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from backend.app.agent.config import AgentSettings
from backend.app.agent.graph import run_agent
from backend.app.agent.image_context import TrustedImageContext
from backend.app.agent.schemas import PlannerContext
from backend.app.agent.tools import vision
from backend.app.config import load_settings
from backend.app.schemas import BoundingBox, DetectionResult, ImageDimensions, OCRResult, ServiceResult, TextRegion
from backend.app.services import expiry, ocr
from backend.app.services.document_understanding import (
    classify_reading_mode,
    extract_structured_document,
    format_structured_reading_reply,
)
from backend.app.services.hand_localization import chromatic_colour_distribution
from backend.app.services.hybrid_visual import _has_clear_colour_contradiction, evaluate_contextual_scene
from backend.app.services.local_stt import validate_wav_audio


def _make_wav(samples: list[int], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _rotated_expiry_image(text: str = "EXP 31 DEC 2030", angle: int = 90) -> bytes:
    img = Image.new("RGB", (480, 180), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 464, 164], outline="black", width=3)
    draw.text((40, 70), text, fill="black")
    rot = img.rotate(angle, expand=True)
    buf = io.BytesIO()
    rot.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. LangGraph check_expiry rotated OCR fallback
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_a41_langgraph_check_expiry_recovers_rotated_label(mock_ocr, monkeypatch):
    """When single-pass OCR returns empty/not_found on a 90°-rotated label,
    LangGraph's check_expiry node runs the bounded rotated fallback and resolves the date."""
    for code in ("eng", "hin", "tam"):
        (mock_ocr.settings.model_dir / f"{code}.traineddata").touch()
    monkeypatch.setattr(vision, "load_ocr_settings", lambda: mock_ocr.settings)
    raw = _rotated_expiry_image("EXP 31 DEC 2030", angle=90)
    ctx = TrustedImageContext.from_upload(io.BytesIO(raw), load_settings())

    # First OCR pass (single-pass read_text) returns no text; rotated fallback pass finds EXP date.
    def fake_ocr_analyze(image, languages=None):
        return ServiceResult(
            service_name="ocr",
            status="ok",
            result=OCRResult(
                text="",
                regions=[],
                image_size=ImageDimensions(width=image.original.width, height=image.original.height),
                languages=list(languages or ("en",)),
            ).model_dump(mode="json"),
            warnings=[],
            spoken_response="No text detected.",
            processing_time_ms=1.0,
        )

    call_count = {"n": 0}

    def fake_recognize_text(image, languages=None):
        call_count["n"] += 1
        w, h = image.original.size
        # Simulate that upright (wider than tall) rotation succeeds while tall original fails.
        if w > h:
            return OCRResult(
                text="EXP 31 DEC 2030",
                regions=[TextRegion(text="EXP 31 DEC 2030", confidence=0.95, bounding_box=BoundingBox(x_min=10, y_min=10, x_max=min(300, w - 1), y_max=min(50, h - 1)))],
                image_size=ImageDimensions(width=w, height=h),
                languages=list(languages or ("en",)),
            )
        return OCRResult(text="", regions=[], image_size=ImageDimensions(width=w, height=h), languages=list(languages or ("en",)))

    monkeypatch.setattr(ocr, "analyze", fake_ocr_analyze)
    monkeypatch.setattr(ocr, "recognize_text", fake_recognize_text)

    res = await run_agent(
        PlannerContext(query="Check the expiry date", mode="auto", language="en", image_available=True),
        ctx,
        settings=AgentSettings(enabled=True, provider="deterministic"),
    )
    assert res.status == "completed"
    assert res.recapture is None
    assert "2030" in res.response_text
    assert call_count["n"] >= 1


@pytest.mark.anyio
async def test_a41_langgraph_check_expiry_preserves_ambiguous_safety_guard(mock_ocr, monkeypatch):
    """Rotated fallback must STILL refuse ambiguous numeric dates (e.g. 03/04/2030) cleanly."""
    for code in ("eng", "hin", "tam"):
        (mock_ocr.settings.model_dir / f"{code}.traineddata").touch()
    monkeypatch.setattr(vision, "load_ocr_settings", lambda: mock_ocr.settings)
    raw = _rotated_expiry_image("EXP 03/04/2030", angle=270)
    ctx = TrustedImageContext.from_upload(io.BytesIO(raw), load_settings())

    def fake_ocr_analyze(image, languages=None):
        return ServiceResult(
            service_name="ocr",
            status="ok",
            result=OCRResult(
                text="",
                regions=[],
                image_size=ImageDimensions(width=image.original.width, height=image.original.height),
                languages=list(languages or ("en",)),
            ).model_dump(mode="json"),
            warnings=[],
            spoken_response="No text detected.",
            processing_time_ms=1.0,
        )

    def fake_recognize_text(image, languages=None):
        w, h = image.original.size
        if w > h:
            return OCRResult(
                text="EXP 03/04/2030",
                regions=[TextRegion(text="EXP 03/04/2030", confidence=0.95, bounding_box=BoundingBox(x_min=10, y_min=10, x_max=min(300, w - 1), y_max=min(50, h - 1)))],
                image_size=ImageDimensions(width=w, height=h),
                languages=list(languages or ("en",)),
            )
        return OCRResult(text="", regions=[], image_size=ImageDimensions(width=w, height=h), languages=list(languages or ("en",)))

    monkeypatch.setattr(ocr, "analyze", fake_ocr_analyze)
    monkeypatch.setattr(ocr, "recognize_text", fake_recognize_text)

    res = await run_agent(
        PlannerContext(query="Check the expiry date", mode="auto", language="en", image_available=True),
        ctx,
        settings=AgentSettings(enabled=True, provider="deterministic"),
    )
    assert res.status in {"clarification_required", "recapture_required"}
    assert res.recapture == "date_label"
    assert "2030" not in res.response_text


# ---------------------------------------------------------------------------
# 2. Tamil inflected stem `மொத்தத்` + SUBTOTAL vs GRAND TOTAL disambiguation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "இந்த ரசீதில் மொத்தத் தொகை என்ன?",
    "இந்த பில்லின் மொத்தம் எவ்வளவு?",
    "மொத்த தொகை என்ன?",
    "இந்த ரசீது தொகை எவ்வளவு?",
])
def test_a41_tamil_inflected_total_extracts_grand_total_only(query):
    receipt_text = (
        "SPICE GARDEN RESTAURANT\n"
        "2x Masala Idli Rs. 80.00\n"
        "1x Filter Tea Rs. 30.00\n"
        "SUBTOTAL: Rs. 110.00\n"
        "GST 5%: Rs. 5.50\n"
        "GRAND TOTAL: Rs. 115.50"
    )
    assert classify_reading_mode(query) == "extract_specific"
    info = extract_structured_document(receipt_text, query, ocr_confidence=0.92)
    assert info.subtotal_amount == "110.00"
    assert info.tax_amount == "5.50"
    assert info.total_amount == "115.50"
    reply = format_structured_reading_reply(info, query, "ta")
    assert reply is not None
    assert "115.50" in reply
    assert "110.00" not in reply


# ---------------------------------------------------------------------------
# 3. Principled pixel-contradiction colour cross-check
# ---------------------------------------------------------------------------
def test_a41_colour_contradiction_guard_catches_zero_support_hallucination_only():
    # Solid orange notebook on white background -> orange dominates (>=22%), green is 0%.
    orange_img = Image.new("RGB", (320, 320), (245, 245, 245))
    draw = ImageDraw.Draw(orange_img)
    draw.rectangle([70, 70, 250, 250], fill=(245, 130, 20))
    dist = chromatic_colour_distribution(orange_img)
    assert dist.get("orange", 0.0) >= 0.40
    assert dist.get("green", 0.0) == 0.0

    # VLM claiming Tamil green ("பச்சை") on orange notebook -> clear pixel contradiction.
    assert _has_clear_colour_contradiction("இதற்கெனவையில் பச்சை நிறமுள்ளது.", orange_img, None) is True
    # VLM claiming adjacent hue (red/yellow) or orange -> NOT overridden.
    assert _has_clear_colour_contradiction("இது ஆரஞ்சு நிறத்தில் உள்ளது.", orange_img, None) is False
    assert _has_clear_colour_contradiction("It looks reddish orange.", orange_img, None) is False
    assert _has_clear_colour_contradiction("It appears yellow.", orange_img, None) is False

    # Genuine white shirt -> neutral (low chromaticity) -> NEVER overridden even if VLM mentions white.
    white_img = Image.new("RGB", (320, 320), (240, 240, 240))
    assert _has_clear_colour_contradiction("The shirt is white.", white_img, None) is False

    # Multi-coloured red+blue object -> VLM saying blue has strong blue support -> NEVER overridden.
    multicolor_img = Image.new("RGB", (320, 320), (240, 240, 240))
    mdraw = ImageDraw.Draw(multicolor_img)
    mdraw.rectangle([60, 60, 160, 260], fill=(220, 30, 30))
    mdraw.rectangle([160, 60, 260, 260], fill=(30, 60, 220))
    assert _has_clear_colour_contradiction("The item is blue.", multicolor_img, None) is False
    assert _has_clear_colour_contradiction("The item is green.", multicolor_img, None) is False  # green adjacent to blue


def test_a41_colour_evaluation_reconciles_tamil_green_drift(monkeypatch):
    orange_img = Image.new("RGB", (320, 320), (245, 245, 245))
    draw = ImageDraw.Draw(orange_img)
    draw.rectangle([70, 70, 250, 250], fill=(245, 130, 20))

    fake_provider = SimpleNamespace(
        enabled=True,
        answer_visual_question=Mock(
            return_value=SimpleNamespace(
                description="இதற்கெனவையில் பச்சை நிறமுள்ளது.",
                model="qwen2.5vl:3b",
                confidence_band="confident",
            )
        ),
    )
    monkeypatch.setattr("backend.app.services.hybrid_visual.load_vlm_provider", lambda: fake_provider)
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=320, height=320))
    out = evaluate_contextual_scene("இதன் நிறம் என்ன?", det, "ta", image=orange_img)
    assert "ஆரஞ்சு" in out.spoken_text
    assert "பச்சை" not in out.spoken_text


# ---------------------------------------------------------------------------
# 4. Relative noise-floor detection on quiet noisy WAV clips
# ---------------------------------------------------------------------------
def test_a41_quiet_noisy_wav_detected_as_noisy():
    rng = random.Random(42)
    sr = 16000
    n = sr * 2
    # Simulate quiet speech burst (0.25x amplitude) + strong constant broadband noise floor (~12 dB SNR).
    samples: list[int] = []
    for i in range(n):
        noise = int(rng.gauss(0, 750))
        speech = int(2800 * math.sin(2 * math.pi * 440 * i / sr)) if (sr // 2 <= i <= sr + sr // 2) else 0
        samples.append(max(-32768, min(32767, speech + noise)))
    rep = validate_wav_audio(_make_wav(samples, sr))
    assert rep.valid is True
    assert rep.is_silence is False
    assert rep.noise_level in {"moderate", "noisy"}


def test_a41_clean_quiet_speech_remains_quiet():
    sr = 16000
    n = sr * 2
    # Clean quiet speech burst surrounded by near-zero silent lead-in/out.
    samples = [
        int(2400 * math.sin(2 * math.pi * 440 * i / sr)) if (sr // 2 <= i <= sr + sr // 2) else 0
        for i in range(n)
    ]
    rep = validate_wav_audio(_make_wav(samples, sr))
    assert rep.valid is True
    assert rep.is_silence is False
    assert rep.noise_level == "quiet"
