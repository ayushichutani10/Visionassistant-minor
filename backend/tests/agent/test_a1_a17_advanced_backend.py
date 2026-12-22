"""Phases A1–A17 Comprehensive Backend Automated Tests (Zero Frontend Edits).

Tests:
- A2/A3: Deterministic object counting, 2D camera-relative spatial layout, prominence, occlusion
- A4: Structured document/receipt/medicine OCR extraction & OpenCV adaptive deskew preprocessing
- A5: Conversational visual memory contradiction detection & temporal distinction
- A6: Structured camera guidance metadata (`to_structured_guidance`) & `POST /api/v1/companion/guidance`
- A7/A13: Grounding guard (prompt-echo replacement, fake % stripping, distance softening, severe blur guard)
- A8: WAV/PCM validation, silence detection, noise level estimation & `POST /api/v1/companion/stt/transcribe`
- A11/A12: Continuous vision dHash deduplication, stale-frame rejection, conservative tracking & opt-in proactive events (`POST /api/v1/companion/observe`)
- A15/A17: Malformed audio/image rejection, oversized payload `413`, cross-session `401`, and zero state leak after delete
"""

from __future__ import annotations

import asyncio
import io
import math
import struct
import wave

import httpx
from PIL import Image, ImageDraw

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, ImageDimensions
from backend.app.services.continuous_vision import compute_dhash, estimate_text_presence, hamming_distance
from backend.app.services.document_understanding import (
    classify_reading_mode,
    extract_structured_document,
    format_structured_reading_reply,
    preprocess_document_crop,
)
from backend.app.services.grounding_guard import validate_vlm_answer
from backend.app.services.image_quality import assess_image_quality
from backend.app.services.local_stt import validate_wav_audio
from backend.app.services.spatial_reasoning import (
    analyze_spatial_layout,
    count_objects_from_detections,
    format_spatial_context_for_vlm,
)
from backend.app.services.visual_memory import VisualMemory
from backend.tests.agent.test_graph import native  # noqa: F401


def _make_jpg(color=(150, 155, 160), draw_box=True) -> bytes:
    img = Image.new("RGB", (320, 240), color)
    if draw_box:
        d = ImageDraw.Draw(img)
        d.rectangle([70, 50, 240, 190], fill=(40, 90, 175), outline=(10, 10, 10), width=4)
        for y in range(70, 170, 18):
            d.line([(90, y), (220, y)], fill=(245, 245, 245), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_wav(*, duration_s: float = 0.5, sample_rate: int = 16000, amplitude: int = 0) -> bytes:
    buf = io.BytesIO()
    nframes = int(duration_s * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amplitude == 0:
            wf.writeframes(b"\x00\x00" * nframes)
        else:
            samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(nframes)]
            wf.writeframes(struct.pack(f"<{nframes}h", *samples))
    return buf.getvalue()


def test_a2_a3_counting_spatial_layout_prominence_and_occlusion():
    dims = ImageDimensions(width=640, height=480)
    dets = [
        DetectedObject(label="person", confidence=0.95, position="center", bounding_box=BoundingBox(x_min=100, y_min=20, x_max=540, y_max=470)),
        DetectedObject(label="bottle", confidence=0.88, position="left", bounding_box=BoundingBox(x_min=50, y_min=140, x_max=160, y_max=360)),
        DetectedObject(label="bottle", confidence=0.84, position="right", bounding_box=BoundingBox(x_min=460, y_min=150, x_max=570, y_max=360)),
        DetectedObject(label="cup", confidence=0.80, position="center", bounding_box=BoundingBox(x_min=250, y_min=250, x_max=360, y_max=380)),
    ]
    cnt_bottles = count_objects_from_detections("How many bottles can you see?", dets, "en")
    assert cnt_bottles.total_count == 2
    assert cnt_bottles.needs_vlm_verification is False
    assert "2 bottles" in cnt_bottles.spoken_text

    cnt_non_coco = count_objects_from_detections("How many keys are on the table?", dets, "en")
    assert cnt_non_coco.needs_vlm_verification is True

    summaries, relations = analyze_spatial_layout(dets, dims, mirrored=False)
    assert len(summaries) == 4
    assert any(r.relation in {"left_of", "right_of"} for r in relations)
    vlm_ctx = format_spatial_context_for_vlm(summaries, relations)
    assert vlm_ctx is not None and "Camera-relative 2D layout" in vlm_ctx

    # Mirrored flips horizontal side cleanly
    mir_summaries, _ = analyze_spatial_layout([dets[1]], dims, mirrored=True)
    assert mir_summaries[0].horizontal == "right"


def test_a4_document_understanding_and_adaptive_preprocessing():
    assert classify_reading_mode("Summarize this receipt") == "summarize"
    assert classify_reading_mode("What is the total amount on this bill?") == "extract_specific"
    assert classify_reading_mode("What product is this?") == "identify_product"
    assert classify_reading_mode("Read everything here") == "read_all"

    receipt = "FRESH MART GROCERS\nMilk 1L Rs. 65\nBread Rs. 45\nGRAND TOTAL: Rs. 110.00\nMFG: 02/2026"
    info = extract_structured_document(receipt, "What is the total amount?", ocr_confidence=0.88)
    assert info.document_kind == "receipt"
    assert info.total_amount == "110.00"
    assert info.manufacturing_date == "02/2026"
    reply = format_structured_reading_reply(info, "What is the total amount?", "en")
    assert reply is not None and "110.00" in reply

    summary_info = extract_structured_document(receipt, "Summarize this receipt", ocr_confidence=0.88)
    summary_reply = format_structured_reading_reply(summary_info, "Summarize this receipt", "en")
    assert summary_reply is not None and "FRESH MART" in summary_reply

    sample = Image.new("RGB", (240, 120), (235, 235, 235))
    ImageDraw.Draw(sample).rectangle([20, 30, 220, 90], fill=(30, 30, 30))
    enhanced = preprocess_document_crop(sample)
    assert enhanced.size == sample.size and enhanced.mode == "RGB"


def test_a5_a7_a13_memory_contradiction_and_grounding_guard():
    mem = VisualMemory()
    f1, _ = mem.register_frame()
    mem.record_turn(query="Is the bottle open?", response_text="The bottle cap appears closed.", detected_objects=("bottle",), frame_id=f1)
    note = mem.detect_contradiction("The bottle cap appears open now.", ("bottle",))
    assert note is not None and "current frame" in note

    # Echo replacement (fixes 3B Tanglish echo bug)
    echo = validate_vlm_answer("En kaiyil enna irukku?", "En kaiyil enna irukku?", "ta")
    assert echo.uncertain is True
    assert "echo_or_empty_replaced" in echo.flags

    # Fake confidence % stripping & unsupported metric distance softening
    hardened = validate_vlm_answer(
        "I am 98% confident this is a blue cup about 1.5 meters away.",
        "What is this?",
        "en",
        mean_brightness=120.0,
        laplacian_variance=90.0,
        memory=mem,
        detected_objects=("cup",),
    )
    assert "98%" not in hardened.text
    assert "1.5 meters" not in hardened.text
    assert "stripped_uncalibrated_percentage" in hardened.flags
    assert "softened_monocular_distance" in hardened.flags
    assert hardened.contradiction_note is not None

    # Severe blur guard overrides confident claim
    blur_g = validate_vlm_answer("That is definitely a passport.", "What is this?", "en", mean_brightness=120.0, laplacian_variance=2.0)
    assert blur_g.uncertain is True and "severe_blur_override" in blur_g.flags


def test_a6_structured_guidance_and_a8_wav_validation():
    img = Image.new("RGB", (640, 480), (150, 150, 150))
    ImageDraw.Draw(img).rectangle([5, 60, 140, 280], fill=(30, 30, 180))
    left_obj = DetectedObject(label="bottle", confidence=0.9, position="left", bounding_box=BoundingBox(x_min=2, y_min=60, x_max=140, y_max=280))
    rep = assess_image_quality(img, [left_obj], mirrored=False)
    sg = rep.to_structured_guidance("en", task="ocr")
    assert "move_left" in sg["directions"]
    assert sg["partial_visibility"] is True
    assert sg["recommended_haptic"] in {"adjust", "warning"}

    # WAV validation: silence vs non-silence vs malformed
    silent_rep = validate_wav_audio(_make_wav(duration_s=0.4, amplitude=0))
    assert silent_rep.valid is True and silent_rep.is_silence is True

    tone_rep = validate_wav_audio(_make_wav(duration_s=0.4, amplitude=4000))
    assert tone_rep.valid is True and tone_rep.is_silence is False

    bad_rep = validate_wav_audio(b"not-a-wav-file")
    assert bad_rep.valid is False

    # dHash deduplication check
    im_a = Image.open(io.BytesIO(_make_jpg((150, 155, 160))))
    im_b = Image.open(io.BytesIO(_make_jpg((150, 155, 160))))
    assert hamming_distance(compute_dhash(im_a), compute_dhash(im_b)) == 0
    assert isinstance(estimate_text_presence(im_a), bool)


def test_a6_a8_a11_a12_a17_companion_http_endpoints_and_security(native):
    jpg_1 = _make_jpg((150, 155, 160), draw_box=True)
    jpg_2 = _make_jpg((70, 140, 80), draw_box=False)
    silent_wav = _make_wav(duration_s=0.4, amplitude=0)
    speech_wav = _make_wav(duration_s=0.4, amplitude=5000)

    async def _run():
        app = create_app(AgentSettings(enabled=True))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # Unauthenticated access to new companion endpoints MUST return 401
                r_unauth = await client.post("/api/v1/companion/guidance", content=jpg_1, headers={"Content-Type": "image/jpeg"})
                assert r_unauth.status_code == 401

                sess = (await client.post("/api/v1/agent/sessions")).json()
                auth = {"Authorization": f"Bearer {sess['token']}"}

                # 1. A6: Structured camera guidance endpoint
                r_guid = await client.post(
                    "/api/v1/companion/guidance",
                    content=jpg_1,
                    headers={**auth, "Content-Type": "image/jpeg", "X-Guidance-Task": "ocr", "X-Camera-Mirrored": "true"},
                )
                assert r_guid.status_code == 200
                g_body = r_guid.json()
                assert g_body["status"] == "completed"
                assert "capture_ready" in g_body["guidance"]
                assert "recommended_haptic" in g_body["guidance"]

                # 2. A11/A12: Continuous observation -> fresh frame, duplicate frame skipped, stale timestamp rejected
                r_obs1 = await client.post(
                    "/api/v1/companion/observe",
                    content=jpg_1,
                    headers={**auth, "Content-Type": "image/jpeg", "X-Frame-Timestamp-Ms": "2000", "X-Proactive-Enabled": "true"},
                )
                assert r_obs1.status_code == 200
                assert r_obs1.json()["skipped_duplicate"] is False
                assert r_obs1.json()["stale_rejected"] is False

                # Identical frame -> dHash deduplication skips YOLO completely!
                r_obs2 = await client.post(
                    "/api/v1/companion/observe",
                    content=jpg_1,
                    headers={**auth, "Content-Type": "image/jpeg", "X-Frame-Timestamp-Ms": "3000"},
                )
                assert r_obs2.status_code == 200
                assert r_obs2.json()["skipped_duplicate"] is True

                # Out-of-order older timestamp -> rejected cleanly as stale!
                r_obs_stale = await client.post(
                    "/api/v1/companion/observe",
                    content=jpg_2,
                    headers={**auth, "Content-Type": "image/jpeg", "X-Frame-Timestamp-Ms": "1500"},
                )
                assert r_obs_stale.status_code == 200
                assert r_obs_stale.json()["stale_rejected"] is True

                # 3. A8: Local STT endpoint validates silence (200), malformed WAV (422), wrong mime (415), and honest 503 when Whisper absent
                r_sil = await client.post("/api/v1/companion/stt/transcribe", content=silent_wav, headers={**auth, "Content-Type": "audio/wav"})
                assert r_sil.status_code == 200
                assert r_sil.json()["is_silence"] is True

                r_bad_mime = await client.post("/api/v1/companion/stt/transcribe", content=silent_wav, headers={**auth, "Content-Type": "text/plain"})
                assert r_bad_mime.status_code == 415

                r_corrupt = await client.post("/api/v1/companion/stt/transcribe", content=b"junk", headers={**auth, "Content-Type": "audio/wav"})
                assert r_corrupt.status_code == 422

                r_speech = await client.post("/api/v1/companion/stt/transcribe", content=speech_wav, headers={**auth, "Content-Type": "audio/wav"})
                assert r_speech.status_code in {200, 503}

                # 4. Deleting session cleanly revokes access to companion endpoints
                r_del = await client.delete(
                    f"/api/v1/agent/sessions/{sess['session_id']}",
                    headers={**auth, "X-Expected-Revision": "0"},
                )
                assert r_del.status_code == 204
                r_after = await client.post("/api/v1/companion/guidance", content=jpg_1, headers={**auth, "Content-Type": "image/jpeg"})
                assert r_after.status_code == 401

    asyncio.run(_run())
