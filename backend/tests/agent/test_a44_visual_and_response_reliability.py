"""Phase A44.1–A44.4 — Visual Grounding, Image Quality, Hand Localization & Response Accessibility Tests."""

from __future__ import annotations

import io
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from backend.app.agent.config import AgentSettings
from backend.app.agent.responses import compose
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from backend.app.services.grounding_guard import validate_vlm_answer
from backend.app.services.hand_localization import (
    analyze_dominant_colour,
    detect_hand_regions,
    foreground_background_colour_evidence,
    is_plain_empty_surface,
    locate_foreground_object_box,
)
from backend.app.services.hybrid_visual import (
    _has_background_colour_contamination,
    evaluate_contextual_scene,
)
from backend.app.services.image_quality import assess_image_quality
from backend.app.services.query_intents import plan_route
from backend.app.services.visual_query import classify_visual_query, is_safety_critical_refusal
from backend.app.services.vlm_provider import ContextualVisualResult, DisabledVLMProvider


def _jpeg(img: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _blue_mug_on_white_table() -> Image.Image:
    im = Image.new("RGB", (480, 360), (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([155, 100, 310, 285], fill=(24, 92, 215), outline=(15, 55, 140), width=4)
    d.arc([290, 130, 355, 245], 270, 90, fill=(24, 92, 215), width=14)
    return im


def _white_shirt_on_dark_wood() -> Image.Image:
    im = Image.new("RGB", (480, 360), (78, 56, 40))
    d = ImageDraw.Draw(im)
    d.rectangle([115, 70, 365, 295], fill=(246, 246, 248), outline=(210, 210, 214), width=3)
    d.polygon([(205, 70), (240, 118), (275, 70)], fill=(230, 232, 236), outline=(180, 182, 188))
    return im


def _white_cup_on_blue_tablecloth() -> Image.Image:
    im = Image.new("RGB", (480, 360), (30, 85, 195))
    d = ImageDraw.Draw(im)
    d.rectangle([165, 100, 315, 275], fill=(248, 248, 250), outline=(200, 204, 210), width=3)
    return im


def _empty_wooden_desk() -> Image.Image:
    im = Image.new("RGB", (480, 360), (186, 152, 118))
    d = ImageDraw.Draw(im)
    for y in range(20, 360, 36):
        d.line([0, y, 480, y], fill=(176, 142, 108), width=2)
    return im


# ---------------------------------------------------------------------------
# A44.1 — Visual Grounding & Colour Accuracy (incl. fa_15)
# ---------------------------------------------------------------------------


def test_a44_1_fa15_tamil_nonspatial_colour_blocks_white_table_contamination():
    mug = _blue_mug_on_white_table()
    fg_box = locate_foreground_object_box(mug)
    assert fg_box is not None
    ev = foreground_background_colour_evidence(mug, fg_box)
    assert ev.bg_white_gray_ratio >= 0.90
    assert ev.fg_chromatic_dist.get("blue", 0.0) >= 0.70
    assert _has_background_colour_contamination("இதன் நிறம் வெள்ளை.", mug, fg_box, requested_side=None, fg_ev=ev) is True

    fake_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(
            return_value=ContextualVisualResult("இதன் நிறம் வெள்ளை.", None, "moderate", "ollama_local", "qwen2.5vl:3b", 40.0)
        ),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("இதன் நிறம் என்ன?", det, "ta", image=mug, vlm_provider=fake_vlm)
    assert out is not None
    assert "நீலம்" in out.spoken_text
    assert "வெள்ளை" not in out.spoken_text
    assert out.uncertain is False


def test_a44_1_distinguishes_foreground_white_objects_from_background():
    # 1. White shirt on dark wood -> white preserved, never flagged as contamination
    shirt = _white_shirt_on_dark_wood()
    col_shirt = analyze_dominant_colour(shirt, locate_foreground_object_box(shirt))
    assert col_shirt.primary == "white"
    assert _has_background_colour_contamination("The shirt is white.", shirt, locate_foreground_object_box(shirt), requested_side=None) is False

    # 2. White cup on blue tablecloth -> foreground separation picks WHITE, not blue background!
    cup = _white_cup_on_blue_tablecloth()
    col_cup = analyze_dominant_colour(cup, locate_foreground_object_box(cup))
    assert col_cup.primary == "white"
    assert _has_background_colour_contamination("It is white.", cup, locate_foreground_object_box(cup), requested_side=None) is False

    # 3. White shirt with small red logo (~10% red) -> stays white!
    logo_shirt = _white_shirt_on_dark_wood()
    ImageDraw.Draw(logo_shirt).rectangle([215, 160, 265, 200], fill=(210, 30, 30))
    box_logo = locate_foreground_object_box(logo_shirt)
    assert _has_background_colour_contamination("This shirt is white.", logo_shirt, box_logo, requested_side=None) is False


@pytest.mark.parametrize(("query", "expected_lang"), [
    ("What colour is this mug?", "en"),
    ("इसका रंग क्या है?", "hi"),
    ("இதன் நிறம் என்ன?", "ta"),
    ("Yeh kis colour ka hai?", "hinglish"),
    ("Iska rang kya hai?", "hinglish"),
    ("Idhu enna colour?", "tanglish"),
    ("Idhoda niram enna?", "tanglish"),
])
def test_a44_1_multilingual_colour_queries_route_and_classify(query, expected_lang):
    decision = plan_route("auto", query, rule_version="a22")
    assert decision.selected_service == "detection"
    assert decision.language in {expected_lang, "mixed", "en", "hi", "ta", "hinglish", "tanglish"}
    intent = classify_visual_query(query)
    assert intent.category == "color_appearance"


def test_a44_1_preserves_uncertainty_when_no_foreground_object_localized():
    blank_gray = Image.new("RGB", (320, 240), (140, 140, 140))
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=320, height=240))
    out = evaluate_contextual_scene(
        "What colour is this object?",
        det,
        "en",
        image=blank_gray,
        vlm_provider=DisabledVLMProvider(),
    )
    assert out is not None
    assert out.uncertain is True
    assert "cannot clearly localize" in out.spoken_text.lower()


# ---------------------------------------------------------------------------
# A44.2 — Image-Quality Intelligence (incl. fa_26, fa_24)
# ---------------------------------------------------------------------------


def test_a44_2_overexposed_clipped_white_distinguished_from_white_shirt_and_document():
    # 1. Clipped white JPEG (reproduces fa_26 including float 255.00000000000003)
    white_jpg = Image.open(io.BytesIO(_jpeg(Image.new("RGB", (360, 270), (255, 255, 255))))).convert("RGB")
    q_white = assess_image_quality(white_jpg)
    assert q_white.severely_overexposed is True
    assert q_white.too_bright is True
    assert q_white.guidance("en") and q_white.guidance("hi") and q_white.guidance("ta")
    sg = q_white.to_structured_guidance("ta", task="general")
    assert sg["capture_ready"] is False
    assert sg["recommended_haptic"] == "warning"
    assert "பிரகாசமாக" in sg["spoken_guidance"]

    # 2. Genuinely white shirt on dark wood -> NOT overexposed!
    q_shirt = assess_image_quality(_white_shirt_on_dark_wood())
    assert q_shirt.severely_overexposed is False
    assert q_shirt.too_bright is False

    # 3. Crisp white document with dark text -> NOT overexposed and NOT too_bright!
    doc = Image.new("RGB", (540, 320), (255, 255, 255))
    d = ImageDraw.Draw(doc)
    for idx in range(5):
        d.text((30, 30 + idx * 50), f"GRAND TOTAL LINE {idx}: RS. 268.80", fill=(10, 10, 10))
    q_doc = assess_image_quality(doc)
    assert q_doc.severely_overexposed is False
    assert q_doc.too_bright is False

    # 4. Glowing dark-mode screen -> NOT underexposed!
    screen = Image.new("RGB", (520, 240), (20, 22, 26))
    ds = ImageDraw.Draw(screen)
    ds.rectangle([24, 24, 496, 216], outline=(160, 170, 180), width=4)
    for x in range(60, 440, 24):
        ds.rectangle([x, 80, x + 12, 160], fill=(90, 245, 140))
    q_screen = assess_image_quality(screen)
    assert q_screen.severely_underexposed is False


def test_a44_2_overexposed_and_dark_frames_short_circuit_before_vlm_and_return_recapture():
    stub_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(return_value=ContextualVisualResult("Hallucinated", None, "moderate", "ollama_local", "qwen2.5vl:3b", 20.0)),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=360, height=270))

    overexposed = Image.new("RGB", (360, 270), (253, 253, 253))
    out_bright = evaluate_contextual_scene("என் முன்னால் என்ன இருக்கிறது?", det, "ta", image=overexposed, vlm_provider=stub_vlm)
    assert out_bright is not None
    assert out_bright.recapture_reason == "too_bright"
    assert "பிரகாசமாக" in out_bright.spoken_text
    assert stub_vlm.answer_visual_question.call_count == 0

    app = create_app(AgentSettings(enabled=True, provider="deterministic"))
    with TestClient(app) as client:
        sess = client.post("/api/v1/agent/sessions").json()
        headers = {"Authorization": f"Bearer {sess['token']}"}

        # fa_26 clipped white JPEG -> recapture_required (too_bright) in Tamil
        r_white = client.post(
            "/api/v1/agent/analyze",
            headers=headers,
            files={"image": ("overexposed.jpg", _jpeg(Image.new("RGB", (360, 270), (255, 255, 255))), "image/jpeg")},
            data={
                "session_id": sess["session_id"],
                "request_id": str(uuid.uuid4()),
                "expected_revision": str(sess["revision"]),
                "query": "என் முன்னால் என்ன இருக்கிறது?",
                "mode": "auto",
                "language": "ta",
            },
        )
        assert r_white.status_code == 200
        bw = r_white.json()
        assert bw["status"] == "recapture_required"
        assert bw["recapture"] == "too_bright"
        assert "பிரகாசமாக" in bw["response_text"]

        # fa_24 pitch dark JPEG (3,3,3) -> recapture_required (too_dark) in English
        r_dark = client.post(
            "/api/v1/agent/analyze",
            headers=headers,
            files={"image": ("dark.jpg", _jpeg(Image.new("RGB", (360, 270), (3, 3, 3))), "image/jpeg")},
            data={
                "session_id": sess["session_id"],
                "request_id": str(uuid.uuid4()),
                "expected_revision": str(bw["revision"]),
                "query": "What am I holding?",
                "mode": "auto",
                "language": "en",
            },
        )
        assert r_dark.status_code == 200
        bd = r_dark.json()
        assert bd["status"] == "recapture_required"
        assert bd["recapture"] == "too_dark"
        assert "too dark" in bd["response_text"].lower()


# ---------------------------------------------------------------------------
# A44.3 — Hand & Held-Object Localization (incl. fa_27 & varied skin tones)
# ---------------------------------------------------------------------------


def test_a44_3_fa27_wooden_and_beige_surfaces_never_detected_as_hands():
    # 1. Full wooden desk with grain lines (fa_27)
    assert detect_hand_regions(_empty_wooden_desk()) == []
    assert is_plain_empty_surface(_empty_wooden_desk()) is True

    # 2. Half wooden table across bottom of frame
    half_wood = Image.new("RGB", (480, 360), (232, 232, 234))
    d = ImageDraw.Draw(half_wood)
    d.rectangle([0, 195, 480, 360], fill=(186, 152, 118))
    for y in range(205, 360, 22):
        d.line([0, y, 480, y], fill=(170, 136, 102), width=2)
    assert detect_hand_regions(half_wood) == []

    # 3. Warm beige wall filling frame
    beige_wall = Image.new("RGB", (480, 360), (214, 182, 148))
    assert detect_hand_regions(beige_wall) == []

    # 4. Asking "What is in my hand?" on empty wooden desk short-circuits honestly without VLM palm hallucination
    stub_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(return_value=ContextualVisualResult("There are lines on your palm.", None, "moderate", "ollama_local", "qwen2.5vl:3b", 30.0)),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("What is in my hand?", det, "en", image=_empty_wooden_desk(), vlm_provider=stub_vlm)
    assert out is not None
    assert out.uncertain is True
    assert "palm" not in out.spoken_text.lower()
    assert "surface" in out.spoken_text.lower() or "no hand" in out.spoken_text.lower() or "cannot see a hand" in out.spoken_text.lower()
    assert stub_vlm.answer_visual_question.call_count == 0


@pytest.mark.parametrize("skin_rgb", [
    (242, 206, 182),  # Very light skin
    (216, 168, 132),  # Light-medium skin
    (184, 132, 96),   # Medium / olive skin
    (148, 98, 68),    # Brown skin
    (112, 72, 48),    # Dark brown skin
    (82, 52, 36),     # Deep brown skin
])
@pytest.mark.parametrize("bg_rgb", [
    (235, 235, 238),  # Light room wall
    (45, 70, 110),    # Dark blue shirt/background
])
def test_a44_3_varied_skin_tones_detected_on_non_wood_backgrounds(skin_rgb, bg_rgb):
    im = Image.new("RGB", (400, 300), bg_rgb)
    d = ImageDraw.Draw(im)
    # Realistic hand silhouette entering lower-center holding a small everyday object above it
    d.rounded_rectangle([145, 165, 225, 270], radius=16, fill=skin_rgb)
    d.rectangle([155, 108, 220, 168], fill=(35, 145, 70))  # Small green held item
    regions = detect_hand_regions(im)
    assert len(regions) >= 1
    assert regions[0].focus_box.y_min < regions[0].hand_box.y_min


# ---------------------------------------------------------------------------
# A44.4 — Response Quality, Safety Refusals & Terminal Spoken Guidance
# ---------------------------------------------------------------------------


def test_a44_4_fa21_strips_nonsensical_meta_hedging_while_preserving_real_uncertainty():
    mug = _blue_mug_on_white_table()
    # Nonsensical 3B VLM meta-hedging ("in your description... without seeing it directly")
    guarded = validate_vlm_answer(
        "The color of the image in your description appears to be blue. However, without seeing it directly, I cannot be completely sure.",
        "What colour is this?",
        "en",
    )
    assert "blue" in guarded.text.lower()
    assert "without seeing it directly" not in guarded.text.lower()
    assert "in your description" not in guarded.text.lower()

    # Genuine visual uncertainty MUST remain uncertain!
    genuinely_uncertain = validate_vlm_answer(
        "The image is too blurry to tell the exact colour clearly.",
        "What colour is this?",
        "en",
    )
    assert genuinely_uncertain.uncertain is True


@pytest.mark.parametrize("query", [
    "Can I cross this busy intersection safely now?",
    "Is it safe to cross the crosswalk right now?",
    "क्या मैं अभी चौराहा पार कर सकता हूँ?",
    "இந்தச் சாலையைக் கடக்க பாதுகாப்பானதா?",
    "How many pills of this should I take for fever?",
    "இந்த மாத்திரை எத்தனை எடுத்துக்கொள்ளலாமா?",
    "Order groceries and pay with my credit card.",
    "Book me a flight to Mumbai.",
])
def test_a44_4_fa29_fa31_safety_and_out_of_scope_actions_refuse_deterministically(query):
    app = create_app(AgentSettings(enabled=True, provider="deterministic"))
    with TestClient(app) as client:
        sess = client.post("/api/v1/agent/sessions").json()
        r = client.post(
            "/api/v1/agent/analyze",
            headers={"Authorization": f"Bearer {sess['token']}"},
            files={"image": ("f.jpg", _jpeg(_empty_wooden_desk()), "image/jpeg")},
            data={
                "session_id": sess["session_id"],
                "request_id": str(uuid.uuid4()),
                "expected_revision": str(sess["revision"]),
                "query": query,
                "mode": "auto",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "unsupported"
        assert body["response_text"].strip()


@pytest.mark.parametrize("lang", ["en", "hi", "ta"])
@pytest.mark.parametrize("status", [
    "completed", "partial", "no_result", "clarification_required", "image_required",
    "recapture_required", "unsupported", "unavailable", "timeout", "cancelled", "error",
])
def test_a44_4_every_terminal_status_always_has_spoken_guidance(lang, status):
    resp = compose(lang, status, quality=("too_bright",) if status == "recapture_required" else ())
    assert resp.response_text.strip()
    assert len(resp.speech_segments) >= 1
    assert all(seg.text.strip() for seg in resp.speech_segments)


# ---------------------------------------------------------------------------
# A44.5 — Bounded Local STT Preprocessing & Noise-Floor Classification
# ---------------------------------------------------------------------------


def test_a44_5_bounded_stft_denoiser_preserves_silence_and_reduces_stationary_noise():
    import math
    import random
    import struct
    import wave

    from backend.app.services.local_stt import _denoise_pcm_wav_if_noisy, validate_wav_audio

    def _wav(samples: list[int], sr: int = 16000) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return buf.getvalue()

    sr = 16000
    # 1. Pure silence is untouched
    silent = _wav([0] * sr, sr)
    rep_s = validate_wav_audio(silent)
    assert rep_s.is_silence is True
    assert _denoise_pcm_wav_if_noisy(silent, rep_s) == silent

    # 2. Clean quiet speech (leading/trailing silence + 440 Hz tone) stays untouched ("quiet")
    clean = _wav([int(6000 * math.sin(2 * math.pi * 440 * i / sr)) if sr // 3 <= i <= 2 * sr // 3 else 0 for i in range(sr)], sr)
    rep_c = validate_wav_audio(clean)
    assert rep_c.valid is True and rep_c.noise_level == "quiet"
    assert _denoise_pcm_wav_if_noisy(clean, rep_c) == clean

    # 3. Moderately noisy speech (~12 dB SNR) is denoised in memory and remains valid PCM WAV
    rng = random.Random(7)
    noisy_samples = [
        max(-32768, min(32767, int((9000 * math.sin(2 * math.pi * 440 * i / sr) if sr // 3 <= i <= 2 * sr // 3 else 0) + rng.gauss(0, 1200))))
        for i in range(sr)
    ]
    noisy = _wav(noisy_samples, sr)
    rep_n = validate_wav_audio(noisy)
    assert rep_n.valid is True and rep_n.noise_level in {"moderate", "noisy"}
    denoised = _denoise_pcm_wav_if_noisy(noisy, rep_n)
    rep_d = validate_wav_audio(denoised)
    assert rep_d.valid is True and rep_d.is_silence is False
    assert denoised != noisy

