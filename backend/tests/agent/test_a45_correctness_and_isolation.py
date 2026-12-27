"""Phase A45 — Targeted Correctness & Evidence-Aware Isolation Regression Suite.

Covers:
1. A45.1: Scene-epoch temporal context isolation (prevents pre-switch observations from
   leaking into immediate post-switch temporal confirmation queries like a44_31 / fa_23,
   preserves legitimate preferences and explicit earlier-scene references, and returns
   honest multilingual uncertainty when temporal references cannot be resolved).
2. A45.2: Multilingual colour semantic validation across EN/HI/TA/Hinglish/Tanglish
   (catches corrupted non-colour output like a44_05, catches 2-primary compound misnaming
   like rc_15 'लाल-पीले' on solid orange while preserving genuinely multi-coloured items,
   and preserves uncertainty when foreground colour evidence is weak).
3. A45.3: Visual grounding & honest abstention (wider hand-focus box avoids clipping
   wide held items, non-leading held prompt avoids example-list hallucination priming,
   and bare VLM 'nothing' on a clearly localized foreground object falls back to honest
   uncertainty instead of falsely claiming the surface is empty).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from backend.app.schemas import BoundingBox, DetectionResult, ImageDimensions
from backend.app.services.continuous_vision import compute_dhash
from backend.app.services.hand_localization import (
    detect_hand_regions,
    foreground_background_colour_evidence,
    locate_foreground_object_box,
)
from backend.app.services.hybrid_visual import (
    _has_clear_colour_contradiction,
    _is_malformed_colour_reply,
    evaluate_contextual_scene,
)
from backend.app.services.visual_memory import VisualMemory
from backend.app.services.vlm_provider import ContextualVisualResult


def _scene_a() -> Image.Image:
    im = Image.new("RGB", (320, 240), (245, 245, 245))
    ImageDraw.Draw(im).rectangle([100, 60, 220, 190], fill=(24, 152, 68))
    return im


def _scene_b() -> Image.Image:
    im = Image.new("RGB", (320, 240), (38, 42, 48))
    d = ImageDraw.Draw(im)
    for x in range(0, 320, 40):
        for y in range(0, 240, 40):
            if ((x // 40) + (y // 40)) % 2 == 0:
                d.rectangle([x, y, x + 40, y + 40], fill=(212, 32, 36))
    return im


# ---------------------------------------------------------------------------
# A45.1 — Temporal Context Isolation Across EN / HI / TA
# ---------------------------------------------------------------------------


def test_a45_1_scene_epoch_isolates_pre_switch_turns_and_preserves_preferences():
    mem = VisualMemory()
    mem.preferred_language = "ta"
    im_a = _scene_a()
    im_b = _scene_b()
    h_a = compute_dhash(im_a)
    h_b = compute_dhash(im_b)
    assert (h_a ^ h_b).bit_count() >= 18

    # Turns 1 & 2 on Scene A (epoch 0)
    mem.register_frame(frame_dhash=h_a)
    mem.record_turn(query="What colour is this?", response_text="green", frame_dhash=h_a)
    mem.register_frame(frame_dhash=h_a)
    mem.record_turn(query="Is it on a light surface?", response_text="white background", frame_dhash=h_a)
    assert mem.current_scene_epoch == 0
    assert len(mem.as_pairs(current_scene_only=True)) == 2

    # Turn 3 switches to Scene B -> increments scene_epoch to 1 while preserving preferred_language!
    mem.register_frame(frame_dhash=h_b)
    mem.record_turn(query="What colour is it now?", response_text="red", frame_dhash=h_b)
    assert mem.current_scene_epoch == 1
    assert mem.preferred_language == "ta"

    # Current-scene-only pairs MUST exclude pre-switch 'green' / 'white background'!
    curr_pairs = mem.as_pairs(current_scene_only=True)
    assert len(curr_pairs) == 1
    assert "red" in curr_pairs[0][1]
    assert all("green" not in ans for _, ans in curr_pairs)

    # Explicit historical_pairs still distinguishes [EARLIER SCENE] vs [CURRENT SCENE]!
    hist = mem.historical_pairs()
    assert any("EARLIER SCENE" in q for q, _ in hist)
    assert any("CURRENT SCENE" in q for q, _ in hist)


@pytest.mark.parametrize(("lang", "query"), [
    ("en", "Is this the same object?"),
    ("hi", "क्या अब बेहतर दिख रहा है?"),
    ("ta", "இப்போது நன்றாக தெரிகிறதா?"),
])
def test_a45_1_immediate_post_switch_temporal_confirmation_receives_current_scene_only(lang, query):
    mem = VisualMemory()
    im_a = _scene_a()
    im_b = _scene_b()
    h_a = compute_dhash(im_a)
    h_b = compute_dhash(im_b)

    mem.register_frame(frame_dhash=h_a)
    mem.record_turn(query="What colour is this?", response_text="green", frame_dhash=h_a)
    mem.register_frame(frame_dhash=h_b)
    mem.record_turn(query="What colour is it now?", response_text="red", frame_dhash=h_b)

    captured: list[dict] = []

    class _CaptureVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, image, q, **kwargs):
            captured.append(kwargs)
            return ContextualVisualResult("Yes, it is the same red object.", None, "moderate", "ollama_local", "qwen2.5vl:3b", 25.0)

    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=320, height=240))
    # Turn 4: same Scene B frame -> must NOT pass pre-switch 'green' turn and must provide continuity hint!
    out = evaluate_contextual_scene(
        query,
        det,
        lang,
        image=im_b,
        conversation_history=mem.as_pairs(current_scene_only=False),
        visual_memory=mem,
        vlm_provider=_CaptureVLM(),
    )
    assert out is not None
    assert len(captured) == 1
    sent_hist = captured[0]["conversation_history"]
    assert all("green" not in ans for _, ans in sent_hist)
    assert any("red" in ans for _, ans in sent_hist)
    assert "closely matches the immediately preceding frame" in captured[0]["focus_hint"]


@pytest.mark.parametrize(("lang", "query", "expected_snippet"), [
    ("en", "Is this the same object?", "earlier photo"),
    ("hi", "Kya yeh wahi cheez hai?", "पिछली तस्वीर"),
    ("ta", "Is this the same object?", "முந்தைய படம்"),
])
def test_a45_1_temporal_query_without_prior_frame_returns_honest_uncertainty(lang, query, expected_snippet):
    mem = VisualMemory()
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=320, height=240))
    stub_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(return_value=ContextualVisualResult("Yes", None, "moderate", "ollama_local", "qwen2.5vl:3b", 10.0)),
    )
    out = evaluate_contextual_scene(query, det, lang, image=_scene_a(), visual_memory=mem, vlm_provider=stub_vlm)
    assert out is not None
    assert out.uncertain is True
    assert expected_snippet in out.spoken_text
    assert stub_vlm.answer_visual_question.call_count == 0


# ---------------------------------------------------------------------------
# A45.2 — Multilingual Colour Semantic Validation (a44_05 & rc_15)
# ---------------------------------------------------------------------------


def test_a45_2_a44_05_corrupted_non_colour_tamil_output_reconciled_only_when_evidence_strong():
    # Purple umbrella on light gray -> strong foreground purple evidence
    umbrella = Image.new("RGB", (480, 360), (228, 230, 234))
    d = ImageDraw.Draw(umbrella)
    d.pieslice([105, 58, 375, 270], 180, 360, fill=(138, 44, 188), outline=(78, 22, 112), width=4)
    assert _is_malformed_colour_reply("கொடியம் சாத்தி.", "Idhoda niram enna?", is_uncertain=False) is True
    assert _is_malformed_colour_reply("இது ஊதா நிறம்.", "Idhoda niram enna?", is_uncertain=False) is False

    fake_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(
            return_value=ContextualVisualResult("கொடியம் சாத்தி.", None, "moderate", "ollama_local", "qwen2.5vl:3b", 35.0)
        ),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("Idhoda niram enna?", det, "ta", image=umbrella, vlm_provider=fake_vlm)
    assert out is not None
    assert "ஊதா" in out.spoken_text
    assert "கொடியம்" not in out.spoken_text
    assert out.uncertain is False

    # Weak/no localized foreground object + corrupted output -> MUST stay uncertain (never fabricate colour!)
    blank = Image.new("RGB", (320, 240), (140, 140, 140))
    det_blank = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=320, height=240))
    out_unc = evaluate_contextual_scene("Idhoda niram enna?", det_blank, "ta", image=blank, vlm_provider=fake_vlm)
    assert out_unc is not None
    assert out_unc.uncertain is True
    assert "கொடியம்" not in out_unc.spoken_text


def test_a45_2_rc15_two_primary_compound_on_solid_orange_vs_true_multicolour():
    # Solid orange notebook -> red < 5%, yellow < 5%, orange dominates -> catches Hindi 'लाल-पीले'
    orange_nb = Image.new("RGB", (480, 360), (235, 235, 238))
    ImageDraw.Draw(orange_nb).rectangle([120, 60, 360, 300], fill=(232, 118, 28))
    fg_box = locate_foreground_object_box(orange_nb)
    ev = foreground_background_colour_evidence(orange_nb, fg_box)
    assert _has_clear_colour_contradiction("लाल-पीले", orange_nb, fg_box, fg_ev=ev) is True

    fake_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(
            return_value=ContextualVisualResult("लाल-पीले", None, "moderate", "ollama_local", "qwen2.5vl:3b", 35.0)
        ),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("इसका रंग क्या है?", det, "hi", image=orange_nb, vlm_provider=fake_vlm)
    assert out is not None
    assert "नारंगी" in out.spoken_text

    # Truly red-and-yellow striped object -> BOTH red and yellow present -> MUST NOT override!
    red_yellow = Image.new("RGB", (480, 360), (235, 235, 238))
    dr = ImageDraw.Draw(red_yellow)
    dr.rectangle([100, 60, 240, 300], fill=(220, 28, 32))
    dr.rectangle([240, 60, 380, 300], fill=(242, 210, 25))
    fg_ry = locate_foreground_object_box(red_yellow)
    ev_ry = foreground_background_colour_evidence(red_yellow, fg_ry)
    assert _has_clear_colour_contradiction("लाल-पीले", red_yellow, fg_ry, fg_ev=ev_ry) is False


# ---------------------------------------------------------------------------
# A45.3 — Visual Grounding & Honest Abstention (a44_09 & a44_13)
# ---------------------------------------------------------------------------


def test_a45_3_wide_held_object_focus_box_and_non_leading_prompt():
    # Deep-brown hand holding wide black eyeglasses (x: 115..365)
    im = Image.new("RGB", (480, 360), (228, 230, 234))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([185, 205, 285, 345], radius=22, fill=(92, 58, 38))
    d.ellipse([115, 110, 225, 205], outline=(18, 20, 24), width=9)
    d.ellipse([255, 110, 365, 205], outline=(18, 20, 24), width=9)
    d.line([225, 152, 255, 152], fill=(18, 20, 24), width=8)

    regions = detect_hand_regions(im)
    assert len(regions) == 1
    # Wider lateral padding encloses full eyeglasses width without clipping outer rims
    assert regions[0].focus_box.x_min <= 115.0
    assert regions[0].focus_box.x_max >= 365.0

    seen_prompts: list[str] = []

    class _CaptureVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, image, q, **kwargs):
            seen_prompts.append(kwargs.get("focus_hint") or "")
            return ContextualVisualResult("मैं इसे स्पष्ट रूप से नहीं पहचान पा रहा हूँ।", None, "uncertain", "ollama_local", "qwen2.5vl:3b", 30.0)

    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("मेरे हाथ में क्या है?", det, "hi", image=im, vlm_provider=_CaptureVLM())
    assert out is not None
    assert out.uncertain is True
    # Held prompt must NOT prime the 3B VLM with an example object list like "phone"
    assert seen_prompts and "phone" not in seen_prompts[0].lower()


def test_a45_3_a44_13_bare_nothing_on_localized_foreground_object_returns_honest_uncertainty():
    # White earbuds case on dark wood desk -> clear foreground box localized
    desk_case = Image.new("RGB", (480, 360), (74, 52, 36))
    d = ImageDraw.Draw(desk_case)
    d.rounded_rectangle([175, 115, 305, 255], radius=28, fill=(244, 244, 246), outline=(196, 198, 204), width=3)
    d.ellipse([235, 185, 245, 195], fill=(45, 198, 86))
    assert locate_foreground_object_box(desk_case) is not None

    fake_vlm = SimpleNamespace(
        enabled=True,
        provider_name="ollama_local",
        model_name="qwen2.5vl:3b",
        answer_visual_question=Mock(
            return_value=ContextualVisualResult("nothing", None, "moderate", "ollama_local", "qwen2.5vl:3b", 25.0)
        ),
    )
    det = DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=480, height=360))
    out = evaluate_contextual_scene("What is on the desk?", det, "en", image=desk_case, vlm_provider=fake_vlm)
    assert out is not None
    assert out.uncertain is True
    assert "white" in out.spoken_text.lower()
    assert "cannot identify it clearly" in out.spoken_text.lower()
