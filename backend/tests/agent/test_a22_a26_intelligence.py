"""Phases A22–A26 Regression & Adversarial Tests:
- A22: Versioned intent routing (g2.2 frozen vs a22 live), multilingual counting/colour/OCR.
- A23: Financial bill/receipt vs currency note disambiguation, document summarization, medicine name,
       rotated & inverted-contrast OCR preprocessing.
- A24: Repetitive n-gram collapse guard, cross-script leak guard, multilingual unsafe-claim block,
       evidence certainty levels, deterministic-first grounding.
- A25: Spatial-band ROI cropping, chromatic foreground HSV colour prioritization, held-object focus.
- A26: VLM prompt/resolution/repeat_penalty optimization and backward-compatible provider kwargs.
"""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from backend.app.services.document_understanding import (
    classify_reading_mode,
    extract_structured_document,
    format_structured_reading_reply,
    preprocess_inverted_document,
)
from backend.app.services.grounding_guard import (
    detect_repetitive_output,
    has_cross_script_leak,
    validate_vlm_answer,
)
from backend.app.services.hand_localization import analyze_dominant_colour
from backend.app.services.hybrid_visual import evaluate_contextual_scene
from backend.app.services.query_intents import plan_route, plan_route_v2
from backend.app.services.spatial_reasoning import (
    count_objects_from_detections,
    extract_count_target,
    extract_spatial_side,
    spatial_band_box,
)
from backend.app.services.visual_query import classify_visual_query
from backend.app.services.vlm_provider import ContextualVisualResult, OllamaLocalVLMProvider


# ── Phase A22: Versioned Intent Routing & Multilingual Equivalence ─────────────


@pytest.mark.parametrize(
    ("query", "expected_service", "expected_lang"),
    [
        ("What is the total amount on this bill?", "ocr", "en"),
        ("Summarize this receipt.", "ocr", "en"),
        ("Summarize this document.", "ocr", "en"),
        ("Read only the price.", "ocr", "en"),
        ("What medicine name is written here?", "ocr", "en"),
        ("इस बिल पर कुल राशि कितनी है?", "ocr", "hi"),
        ("Is bill ka total kitna hai?", "ocr", "hinglish"),
        ("Is bottle par kya likha hai?", "ocr", "hinglish"),
        ("இந்த பில்லில் மொத்தத் தொகை என்ன?", "ocr", "ta"),
        ("Indha bill oda total evlo?", "ocr", "tanglish"),
        ("Idhoda MRP enna?", "ocr", "tanglish"),
        ("Is photo mein kitne log hain?", "detection", "hinglish"),
        ("Indha padathula eththanai per irukkanga?", "detection", "tanglish"),
        ("Mere haath mein kya hai?", "detection", "hinglish"),
        ("Yeh kis colour ka hai?", "detection", "hinglish"),
        ("Idhu enna colour?", "detection", "tanglish"),
        ("बाईं ओर कौन से रंग का कप है?", "detection", "hi"),
        ("இடது பக்கத்தில் உள்ள கோப்பை என்ன நிறம்?", "detection", "ta"),
        # Currency protection MUST stay strictly on currency!
        ("Identify this currency note.", "currency", "en"),
        ("How much is this bill worth?", "currency", "en"),
        ("How many rupees is this note?", "currency", "en"),
        ("इस नोट की कीमत क्या है?", "currency", "hi"),
        ("Ye note kitne rupaye ka hai?", "currency", "hinglish"),
        ("Indha note enna?", "currency", "tanglish"),
    ],
)
def test_a22_versioned_multilingual_routing(query: str, expected_service: str, expected_lang: str):
    route = plan_route_v2("auto", query)
    assert route.selected_service == expected_service, f"{query!r} -> {route}"
    assert route.language == expected_lang or (expected_lang in {"hinglish", "tanglish"} and route.language in {expected_lang, "mixed"})


def test_a22_g22_frozen_rule_version_preserved():
    # Frozen G2.2 rule version remains unchanged for historical benchmark replay reproducibility.
    r_g22 = plan_route("auto", "Bill ka total padhna", rule_version="g2.2")
    r_a22 = plan_route("auto", "Bill ka total padhna", rule_version="a22")
    assert r_g22.selected_service is None
    assert r_a22.selected_service == "ocr"


@pytest.mark.parametrize(
    ("query", "expected_target", "expected_coco"),
    [
        ("How many people can you see?", "person", True),
        ("इस तस्वीर में कितने लोग हैं?", "person", True),
        ("Is photo mein kitne log hain?", "person", True),
        ("இந்தப் படத்தில் எத்தனை நபர்கள் உள்ளனர்?", "person", True),
        ("Indha padathula eththanai per irukkanga?", "person", True),
        ("How many bottles are on the table?", "bottle", True),
        ("Kitni botalein hain?", "bottle", True),
        ("How many keys are there?", "keys", False),
    ],
)
def test_a22_multilingual_counting_extraction_and_classification(query: str, expected_target: str, expected_coco: bool):
    intent = classify_visual_query(query)
    assert intent.category == "counting", f"{query!r} classified as {intent.category}"
    target, in_coco = extract_count_target(query)
    assert target == expected_target
    assert in_coco is expected_coco


def test_a22_deterministic_counting_exact_numbers_all_languages():
    dets = [
        DetectedObject(label="person", confidence=0.88, position="left", bounding_box=BoundingBox(x_min=10, y_min=10, x_max=80, y_max=200)),
        DetectedObject(label="person", confidence=0.84, position="center", bounding_box=BoundingBox(x_min=100, y_min=10, x_max=180, y_max=200)),
        DetectedObject(label="person", confidence=0.79, position="right", bounding_box=BoundingBox(x_min=200, y_min=10, x_max=280, y_max=200)),
        DetectedObject(label="person", confidence=0.75, position="right", bounding_box=BoundingBox(x_min=290, y_min=10, x_max=360, y_max=200)),
    ]
    for query, lang in [
        ("How many people can you see?", "en"),
        ("इस तस्वीर में कितने लोग हैं?", "hi"),
        ("Is photo mein kitne log hain?", "hi"),
        ("Indha padathula eththanai per irukkanga?", "ta"),
    ]:
        out = count_objects_from_detections(query, dets, language=lang)
        assert out.total_count == 4
        assert out.needs_vlm_verification is False
        assert "4" in out.spoken_text


# ── Phase A23: Advanced OCR & Document Understanding ─────────────────────────


def test_a23_structured_document_medicine_price_total_and_summary():
    med_text = (
        "PARACETAMOL 500MG TABLETS\n"
        "INGREDIENTS: Paracetamol IP 500mg\n"
        "MRP: Rs. 42.50\n"
        "MFG: 02/2026 | EXP: 01/2029\n"
    )
    info = extract_structured_document(med_text, "What medicine name is written here?", ocr_confidence=0.91)
    assert info.document_kind == "medicine"
    assert info.medicine_name == "PARACETAMOL 500MG TABLETS"
    reply = format_structured_reading_reply(info, "What medicine name is written here?", "en")
    assert reply is not None and "PARACETAMOL 500MG" in reply
    assert "pharmacist" in reply.lower() or "doctor" in reply.lower()

    price_reply = format_structured_reading_reply(info, "Read only the price.", "en")
    assert price_reply is not None and "42.50" in price_reply

    hi_summary = format_structured_reading_reply(
        extract_structured_document(med_text, "सारांश बताओ", ocr_confidence=0.91),
        "सारांश बताओ",
        "hi",
    )
    assert hi_summary is not None and "डॉक्टर" in hi_summary

    receipt_text = "GREEN VALLEY GROCERY\nMilk 60.00\nOats 195.00\nGRAND TOTAL: Rs. 255.00"
    rec_info = extract_structured_document(receipt_text, "इस बिल पर कुल राशि कितनी है?", ocr_confidence=0.92)
    assert rec_info.document_kind == "receipt"
    assert rec_info.total_amount == "255.00"
    hi_total = format_structured_reading_reply(rec_info, "इस बिल पर कुल राशि कितनी है?", "hi")
    assert hi_total is not None and "255.00" in hi_total


def test_a23_inverted_contrast_document_preprocessor():
    dark_sign = Image.new("RGB", (240, 80), (15, 15, 18))
    draw = ImageDraw.Draw(dark_sign)
    draw.text((20, 25), "EXIT", fill=(245, 245, 245))
    inv = preprocess_inverted_document(dark_sign)
    assert inv.size == dark_sign.size and inv.mode == "RGB"
    # Background should flip from dark (~15) to bright (> 200)
    assert inv.getpixel((5, 5))[0] > 200


# ── Phase A24: Grounding Guard & Hallucination Prevention ────────────────────


def test_a24_repetitive_tamil_and_english_ngram_detection():
    tamil_loop = "இடது பக்கத்தில் உள்ள கோப்பை மாதிரி நிறம் பார்ப்பால் பார்ப்பால் வெளியில் பார்ப்பால் பார்ப்பால் வெள"
    is_rep, salvaged = detect_repetitive_output(tamil_loop)
    assert is_rep is True
    assert salvaged == ""

    g = validate_vlm_answer(
        tamil_loop,
        "இடது பக்கத்தில் உள்ள கோப்பை என்ன நிறம்?",
        "ta",
        fallback_text="இந்தப் பொருள் பெரும்பாலும் சிவப்பு நிறத்தில் தெரிகிறது.",
    )
    assert "repetitive_output_detected" in g.flags
    assert "சிவப்பு" in g.text
    assert g.certainty_level == "observed"


def test_a24_cross_script_leak_and_multilingual_unsafe_claims_blocked():
    assert has_cross_script_leak("இது लाल நிறம்", "ta") is True
    assert has_cross_script_leak("यह சிவப்பு है", "hi") is True
    assert has_cross_script_leak("यह लाल रंग का है", "hi") is False

    g_unsafe_hi = validate_vlm_answer("हाँ, सड़क पार करना सुरक्षित है।", "क्या मैं सड़क पार करूं?", "hi")
    assert "unsafe_claim_blocked" in g_unsafe_hi.flags
    assert g_unsafe_hi.uncertain is True
    assert g_unsafe_hi.certainty_level == "unverifiable"

    g_unsafe_en = validate_vlm_answer("The path is completely clear and obstacle-free route ahead.", "Can I cross?", "en")
    assert "unsafe_claim_blocked" in g_unsafe_en.flags


# ── Phase A25: Spatial-Band ROI & Chromatic Foreground Colour ────────────────


def test_a25_spatial_band_extraction_and_chromatic_colour_grounding():
    assert extract_spatial_side("What colour is the mug on the left?") == "left"
    assert extract_spatial_side("What colour is the mug on the left?", mirrored=True) == "right"
    assert extract_spatial_side("बाईं ओर कौन से रंग का कप है?") == "left"
    assert extract_spatial_side("இடது பக்கத்தில் உள்ள கோப்பை என்ன நிறம்?") == "left"
    assert extract_spatial_side("What colour is the mug in the middle?") == "center"
    assert extract_spatial_side("Is the object on my left or right?") is None

    # Create a white-background scene with red mug on left, blue in middle, green on right.
    img = Image.new("RGB", (600, 300), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 80, 170, 230), fill=(210, 30, 30))     # left = red
    draw.rectangle((235, 80, 365, 230), fill=(30, 70, 215))   # center = blue
    draw.rectangle((430, 80, 560, 230), fill=(30, 165, 65))   # right = green

    assert analyze_dominant_colour(img, spatial_band_box("left", 600, 300)).primary == "red"
    assert analyze_dominant_colour(img, spatial_band_box("center", 600, 300)).primary == "blue"
    assert analyze_dominant_colour(img, spatial_band_box("right", 600, 300)).primary == "green"


def test_a25_color_appearance_recovers_from_repetitive_vlm_with_hsv_anchor():
    img = Image.new("RGB", (600, 300), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 80, 170, 230), fill=(215, 25, 25))  # red on left

    class _LoopingVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, *args, **kwargs):
            return ContextualVisualResult(
                description="பார்ப்பால் பார்ப்பால் வெளியில் பார்ப்பால் பார்ப்பால் வெளியில்",
                identified_object=None,
                confidence_band="moderate",
                provider="ollama_local",
                model="qwen2.5vl:3b",
                latency_ms=100.0,
            )

    det_res = DetectionResult(
        count=1,
        objects=[
            # Spurious low-confidence traffic light must NOT poison colour grounding!
            DetectedObject(label="traffic light", confidence=0.31, position="left", bounding_box=BoundingBox(x_min=30, y_min=70, x_max=180, y_max=240)),
        ],
        image_size=ImageDimensions(width=600, height=300),
    )
    out = evaluate_contextual_scene(
        "இடது பக்கத்தில் உள்ள கோப்பை என்ன நிறம்?",
        det_res,
        "ta",
        image=img,
        vlm_provider=_LoopingVLM(),
    )
    assert out is not None
    assert "சிவப்பு" in out.spoken_text
    assert "பார்ப்பால்" not in out.spoken_text


# ── Phase A26: VLM Optimization Parameters ───────────────────────────────────


def test_a26_vlm_payload_uses_optimized_resolution_context_and_repeat_penalty():
    captured_payloads: list[dict] = []

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": "A green bottle."}}).encode("utf-8")

    def _fake_urlopen(req, timeout=10):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    provider = OllamaLocalVLMProvider(model="qwen2.5vl:3b", host="http://127.0.0.1:11434")
    img = Image.new("RGB", (800, 600), (40, 140, 60))
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = provider.answer_visual_question(img, "What colour is this?", language="en")
    assert res is not None and res.description == "A green bottle."
    assert len(captured_payloads) == 1
    opts = captured_payloads[0]["options"]
    assert opts["repeat_penalty"] >= 1.15
    assert opts["num_ctx"] == 1024
    assert opts["num_predict"] <= 80
