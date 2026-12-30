"""Controlled currency recognition integration tests for the LangGraph agent & API."""

from io import BytesIO
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from backend.app.agent.config import AgentSettings
from backend.app.agent.graph import run_agent
from backend.app.agent.image_context import TrustedImageContext
from backend.app.agent.schemas import PlannerContext
from backend.app.config import CurrencySettings
from backend.app.main import create_app
from backend.app.schemas import ImageQuality
from backend.app.services import currency
from backend.app.services.currency_model import Prediction
from backend.app.services.preprocessing import PreprocessedImage
from backend.app.services.query_intents import plan_route_v2


def _make_jpeg_bytes(color=(160, 120, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (160, 120), color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_image_context(color=(160, 120, 180)) -> TrustedImageContext:
    img = Image.new("RGB", (160, 120), color)
    prep = PreprocessedImage(
        img, img, ImageQuality(laplacian_variance=220.0, mean_brightness=145.0, warnings=[])
    )
    return TrustedImageContext(prep)


@pytest.mark.parametrize("query", [
    "What note is this?",
    "How much money am I holding?",
    "Identify this currency.",
    "Is this a 100 rupee note?",
    "Which denomination is this?",
    "What is the value of this note?",
    "Hey Vision, which note am I holding?",
    "Yeh kitne ka note hai?",
    "Mere haath mein kitne ka note hai?",
    "यह कितने का नोट है?",
    "मेरे हाथ में कितने का नोट है?",
    "Idhu evvalavu roobai nottu?",
    "இது எத்தனை ரூபாய் நோட்டு?",
])
def test_natural_language_currency_queries_route_to_currency(query):
    route = plan_route_v2("auto", query)
    assert route.selected_service == "currency", f"Expected currency for {query!r}, got {route}"
    assert route.intent == "currency_recognition"


def test_english_rupee_note_query_stays_english():
    route = plan_route_v2("auto", "Is this a 100 rupee note?")
    assert route.selected_service == "currency"
    assert route.language == "en"


@pytest.mark.anyio
async def test_agent_currency_disabled_by_default_remains_unsupported(monkeypatch):
    disabled = CurrencySettings(enabled=False)
    monkeypatch.setattr("backend.app.agent.graph.load_currency_settings", lambda: disabled)
    ctx = _make_image_context()
    resp = await run_agent(
        PlannerContext(query="What note is this?", mode="auto", image_available=True),
        ctx,
        settings=AgentSettings(enabled=True),
    )
    assert resp.status == "unsupported"
    assert resp.goal == "recognize_currency"
    assert resp.error_code == "tool_unavailable"


@pytest.mark.anyio
async def test_agent_currency_enabled_routes_to_classifier_without_vlm_override(monkeypatch, tmp_path):
    ckpt = tmp_path / "currency.pth"
    ckpt.write_bytes(b"placeholder")
    enabled = CurrencySettings(enabled=True, model_path=ckpt, device="cpu", confidence_threshold=0.90)
    monkeypatch.setattr("backend.app.agent.graph.load_currency_settings", lambda: enabled)
    monkeypatch.setattr("backend.app.agent.tools.vision.load_currency_settings", lambda: enabled)
    monkeypatch.setattr(currency, "load_currency_settings", lambda: enabled)

    # Guarantee VLM is never called on currency turns, even on abstention
    vlm_called = Mock(side_effect=AssertionError("VLM must never override currency classifier"))
    monkeypatch.setattr("backend.app.agent.graph.evaluate_contextual_scene", vlm_called)

    # 1. Accepted recognition
    clf = Mock()
    clf.predict.return_value = Prediction("100", 0.98, 0.01, 14.2, normalized_entropy=0.05)
    clf.architecture = "torchvision.efficientnet_b0"
    monkeypatch.setattr(currency, "_classifier", lambda s: clf)

    resp = await run_agent(
        PlannerContext(query="Hey Vision, which note am I holding?", mode="auto", image_available=True),
        _make_image_context(),
        settings=AgentSettings(enabled=True),
    )
    assert resp.status == "completed"
    assert resp.goal == "recognize_currency"
    assert "100 rupee note" in resp.response_text
    assert resp.evidence_source == "currency_classifier"
    assert resp.query_category == "currency_recognition"
    vlm_called.assert_not_called()

    # 2. Classifier abstention (low confidence) must NOT be overridden by VLM
    clf.predict.return_value = Prediction("100", 0.62, 0.30, 14.0, normalized_entropy=0.45)
    resp_abstain = await run_agent(
        PlannerContext(query="Yeh kitne ka note hai?", mode="auto", image_available=True),
        _make_image_context(),
        settings=AgentSettings(enabled=True),
    )
    assert resp_abstain.status == "clarification_required"
    assert resp_abstain.language == "hi"
    assert "100" not in resp_abstain.response_text
    assert resp_abstain.evidence_source == "uncertain"
    vlm_called.assert_not_called()

    # 3. Background rejection returns safe no_result
    clf.predict.return_value = Prediction("background", 0.99, 0.005, 13.0, normalized_entropy=0.02)
    resp_bg = await run_agent(
        PlannerContext(query="What note is this?", mode="auto", image_available=True),
        _make_image_context(),
        settings=AgentSettings(enabled=True),
    )
    assert resp_bg.status == "no_result"
    assert "couldn't detect a currency note" in resp_bg.response_text.lower()
    vlm_called.assert_not_called()

    # 4. Without an image, requests a note photo
    resp_no_img = await run_agent(
        PlannerContext(query="What note is this?", mode="auto", image_available=False),
        None,
        settings=AgentSettings(enabled=True),
    )
    assert resp_no_img.status == "image_required"
    assert "hold one note" in resp_no_img.response_text.lower()


@pytest.mark.anyio
async def test_capabilities_reflects_controlled_currency_opt_in(monkeypatch, tmp_path):
    ckpt = tmp_path / "currency.pth"
    ckpt.write_bytes(b"placeholder")
    enabled = CurrencySettings(enabled=True, model_path=ckpt, device="cpu", confidence_threshold=0.90)
    monkeypatch.setattr("backend.app.agent.api.load_currency_settings", lambda: enabled)
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.get("/api/v1/agent/capabilities")
            assert res.status_code == 200
            assert res.json()["currency"] is True
