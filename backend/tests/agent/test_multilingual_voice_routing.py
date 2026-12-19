"""Regression tests for natural-language multilingual voice routing through backend + LangGraph agent."""

from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image
import pytest

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.services.query_intents import plan_route
from backend.tests.agent.test_graph import native  # noqa: F401

pytestmark = pytest.mark.anyio


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (120, 80), (140, 140, 140)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "query,expected_intent,expected_service,expected_lang",
    [
        ("yah picture Mein Kya Hai", "scene_description", "detection", "hinglish"),
        ("yeh photo mein kya hai", "scene_description", "detection", "hinglish"),
        ("mere saamne kya hai", "scene_description", "detection", "hinglish"),
        ("is photo mein kya dikh raha hai", "scene_description", "detection", "hinglish"),
        ("what is in this picture", "scene_description", "detection", "en"),
        ("describe this image", "scene_description", "detection", "en"),
        ("इस फोटो में क्या है", "scene_description", "detection", "hi"),
        ("इस पैकेट पर क्या लिखा है", "text_recognition", "ocr", "hi"),
        ("ye packet expire toh nahi hua", "expiry_recognition", "expiry", "hinglish"),
        ("இந்த படத்தில் என்ன இருக்கிறது", "scene_description", "detection", "ta"),
        ("indha photo la enna irukku", "scene_description", "detection", "tanglish"),
        ("is note ki value kya hai", "currency_recognition", "currency", "hinglish"),
        ("idhu enna note", "currency_recognition", "currency", "tanglish"),
    ],
)
def test_multilingual_natural_language_intent_routing(query, expected_intent, expected_service, expected_lang):
    route = plan_route("auto", query)
    assert route.intent == expected_intent
    assert route.selected_service == expected_service
    assert route.language == expected_lang
    assert route.ambiguous is False


@pytest.mark.parametrize(
    "query,expected_tool,expected_lang",
    [
        ("yah picture Mein Kya Hai", "detect_objects", "hi"),
        ("yeh photo mein kya hai", "detect_objects", "hi"),
        ("mere saamne kya hai", "detect_objects", "hi"),
        ("is photo mein kya dikh raha hai", "detect_objects", "hi"),
        ("what is in this picture", "detect_objects", "en"),
        ("describe this image", "detect_objects", "en"),
        ("इस फोटो में क्या है", "detect_objects", "hi"),
        ("इस पैकेट पर क्या लिखा है", "read_text", "hi"),
        ("ye packet expire toh nahi hua", "check_expiry", "hi"),
        ("இந்த படத்தில் என்ன இருக்கிறது", "detect_objects", "ta"),
        ("indha photo la enna irukku", "detect_objects", "ta"),
    ],
)
async def test_agent_analyze_executes_multilingual_voice_queries(native, query, expected_tool, expected_lang):
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            session = (await client.post("/api/v1/agent/sessions")).json()
            resp = await client.post(
                "/api/v1/agent/analyze",
                headers={"Authorization": f"Bearer {session['token']}"},
                data={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": "0",
                    "query": query,
                },
                files={"image": ("capture.png", _png_bytes(), "image/png")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "completed"
            assert body["language"] == expected_lang
            tools = [obs["tool"] for obs in body["observations"]]
            assert expected_tool in tools
            assert body["response_text"].strip()
            assert len(body["speech_segments"]) >= 1


@pytest.mark.parametrize(
    "query,expected_status",
    [
        ("yah picture Mein Kya Hai", "image_required"),
        ("इस पैकेट पर क्या लिखा है", "image_required"),
        ("ye packet expire toh nahi hua", "image_required"),
        ("இந்த படத்தில் என்ன இருக்கிறது", "image_required"),
        ("is note ki value kya hai", "unsupported"),
        ("idhu enna note", "unsupported"),
        ("Don't take a photo", "clarification_required"),
    ],
)
async def test_agent_followup_without_image_distinguishes_visual_vs_disabled_vs_negated(native, query, expected_status):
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
                    "query": query,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == expected_status
