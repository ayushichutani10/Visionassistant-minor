"""Regression tests for Phases K4, K5, K8, K9, K10 (scene sizing, product OCR extraction, help response, expiry formats)."""

from datetime import date
from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image
import pytest

from backend.app.agent.config import AgentSettings
from backend.app.config import load_expiry_settings
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions, OCRResult, TextRegion
from backend.app.services.expiry_dates import resolve_expiry
from backend.app.services.product_ocr import enhance_for_ocr, extract_product_section
from backend.app.services.query_intents import plan_route
from backend.app.services.visual_intelligence import describe_detailed_scene, describe_relative_size
from backend.tests.agent.test_graph import native  # noqa: F401

pytestmark = pytest.mark.anyio


def test_k5_image_relative_sizing_and_ocr_assisted_detailed_scene():
    img_size = ImageDimensions(width=640, height=480)
    large_box = BoundingBox(x_min=100, y_min=60, x_max=540, y_max=420)
    small_box = BoundingBox(x_min=10, y_min=10, x_max=40, y_max=40)

    assert describe_relative_size(large_box, img_size) == "large"
    assert describe_relative_size(small_box, img_size) == "small"

    det = DetectionResult(
        image_size=img_size,
        count=1,
        objects=[DetectedObject(label="bottle", confidence=0.91, bounding_box=large_box, position="center")],
    )
    en = describe_detailed_scene(det, "en", visible_text="WHOLE MILK\nEXP 31 DEC 2030")
    assert "bottle in the center" in en
    assert "large portion of the frame" in en
    assert "WHOLE MILK" in en
    # Never claims physical distance in meters/feet.
    assert "meter" not in en.lower() and "feet" not in en.lower()

    hi = describe_detailed_scene(det, "hi", visible_text="WHOLE MILK")
    assert "प्रमुख वस्तु" in hi and "WHOLE MILK" in hi

    ta = describe_detailed_scene(det, "ta", visible_text="WHOLE MILK")
    assert "பெரியதாகத்" in ta and "WHOLE MILK" in ta


def test_k8_product_ocr_enhancement_and_verbatim_section_extraction():
    low_contrast = Image.new("RGB", (120, 60), (110, 110, 110))
    enhanced = enhance_for_ocr(low_contrast)
    assert enhanced.mode == "RGB"
    assert enhanced.size == (120, 60)

    label = (
        "AMUL TAZA TONED MILK\n"
        "MRP Rs. 28\n"
        "Ingredients: Milk solids, Water, Vitamin A & D\n"
        "Directions: Store in a cool dry place. Boil before use.\n"
        "EXP 12/2030"
    )
    name = extract_product_section(label, "What is the product name?")
    assert name and name.found and name.extracted_text == "AMUL TAZA TONED MILK"

    ing = extract_product_section(label, "Read the ingredients")
    assert ing and ing.found and "Milk solids" in ing.extracted_text

    inst = extract_product_section(label, "Read the instructions")
    assert inst and inst.found and "Boil before use." in inst.extracted_text

    price = extract_product_section(label, "What is the MRP?")
    assert price and price.found and "28" in price.extracted_text

    imp = extract_product_section(label, "Read only the important information")
    assert imp and imp.found and "EXP 12/2030" in imp.extracted_text

    # Missing section is reported honestly as found=False, never fabricated.
    missing = extract_product_section("EXIT ONLY", "Read the ingredients")
    assert missing and missing.found is False and missing.extracted_text == ""


@pytest.mark.parametrize(
    "query",
    [
        "What is the product name?",
        "Read the ingredients",
        "Read the instructions",
        "Read everything",
        "Read only the important information",
    ],
)
def test_k8_product_label_queries_route_to_ocr(query):
    route = plan_route("auto", query)
    assert route.selected_service == "ocr"


@pytest.mark.parametrize(
    "text,expected_status",
    [
        ("EXP 31/12/2030", "not_expired"),
        ("EXP 01/01/2020", "expired"),
        ("BEST BEFORE 12/2030", "not_expired"),
        ("PKD 01/01/2025\nBEST BEFORE 6 MONTHS FROM PACKAGING", "expired"),
        ("MFG 01/01/2025\nBEST BEFORE 6 MONTHS FROM PACKAGING", "unknown"),
        ("MFG 01/01/2025", "not_found"),
    ],
)
def test_k9_expiry_formats_and_relative_best_before(text, expected_status):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    regions = [
        TextRegion(text=line, confidence=0.95, bounding_box=BoundingBox(x_min=10, y_min=10 + i * 25, x_max=300, y_max=30 + i * 25))
        for i, line in enumerate(lines)
    ]
    ocr_res = OCRResult(
        image_size=ImageDimensions(width=400, height=200),
        text=text,
        languages=["en"],
        region_count=len(regions),
        regions=regions,
    )
    outcome = resolve_expiry(ocr_res, today=date(2026, 12, 20), settings=load_expiry_settings())
    assert outcome.status == expected_status


async def test_k10_help_query_speaks_capabilities_not_generic_choose(native):
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            session = (await client.post("/api/v1/agent/sessions")).json()
            resp = await client.post(
                "/api/v1/agent/followup",
                headers={"Authorization": f"Bearer {session['token']}"},
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 0,
                    "query": "What can you do?",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "clarification_required"
            assert "I can read text, check an expiry date, or identify objects." in body["response_text"]
