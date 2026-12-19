"""Regression tests for Phase R7 visual uncertainty handling and Phase R8 multilingual queries."""

from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image
import pytest

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.services.query_intents import plan_route
from backend.app.services.visual_intelligence import (
    DisabledBroadVisualVerifier,
    assess_object_certainty,
    describe_scene_evidence,
    has_uncertain_objects,
)
from backend.tests.agent.test_graph import native  # noqa: F401

pytestmark = pytest.mark.anyio


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (120, 80), (140, 140, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_confusable_handheld_at_56_7_percent_is_flagged_possible_not_confident():
    assert assess_object_certainty("remote", 0.567) == "possible"
    assert assess_object_certainty("cell phone", 0.60) == "possible"
    assert assess_object_certainty("person", 0.88) == "confident"
    assert assess_object_certainty("remote", 0.72) == "confident"
    assert assess_object_certainty("bottle", 0.42) == "uncertain"

    mixed = [
        {"label": "person", "position": "center", "confidence": 0.88},
        {"label": "remote", "position": "left", "confidence": 0.567},
    ]
    assert has_uncertain_objects(mixed) is True
    text_en = describe_scene_evidence(mixed, "en")
    assert "person in the center" in text_en
    assert "not sure" in text_en
    assert "might be a remote" in text_en

    only_uncertain = [{"label": "remote", "position": "center", "confidence": 0.567}]
    text_only = describe_scene_evidence(only_uncertain, "en")
    assert "uncertain" in text_only.lower()
    assert "outside my recognizable object list" in text_only

    text_hi = describe_scene_evidence(mixed, "hi")
    assert "निश्चित नहीं" in text_hi
    text_ta = describe_scene_evidence(mixed, "ta")
    assert "உறுதியாகத் தெரியவில்லை" in text_ta


def test_disabled_broad_visual_verifier_defaults_offline():
    verifier = DisabledBroadVisualVerifier()
    assert verifier.enabled is False
    assert verifier.describe_uncertain_scene(Image.new("RGB", (32, 32)), "what is this") is None


@pytest.mark.parametrize(
    "query,expected_service",
    [
        ("What is in front of me?", "detection"),
        ("What about the photo?", "detection"),
        ("What am I holding?", "detection"),
        ("Can you describe this?", "detection"),
        ("Yeh kya hai?", "detection"),
        ("Yah picture mein kya hai?", "detection"),
        ("Mere saamne kya rakha hai?", "detection"),
        ("Is packet pe kya likha hai?", "ocr"),
        ("Expiry kab hai?", "expiry"),
        ("What else can you see?", "detection"),
    ],
)
def test_phase_r8_natural_multilingual_queries_route_deterministically(query, expected_service):
    route = plan_route("auto", query)
    assert route.selected_service == expected_service
    assert route.ambiguous is False


async def test_phase_r8_conversational_followups_tell_me_in_hindi_and_read_that_again(native):
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            session = (await client.post("/api/v1/agent/sessions")).json()
            auth = {"Authorization": f"Bearer {session['token']}"}

            first = await client.post(
                "/api/v1/agent/analyze",
                headers=auth,
                data={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": "0",
                    "query": "Is packet pe kya likha hai?",
                },
                files={"image": ("label.png", _png_bytes(), "image/png")},
            )
            assert first.status_code == 200
            assert first.json()["status"] == "completed"

            repeat = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 1,
                    "query": "Read that again.",
                },
            )
            assert repeat.status_code == 200
            assert repeat.json()["status"] == "completed"

            hindi = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 2,
                    "query": "Tell me in Hindi.",
                },
            )
            assert hindi.status_code == 200
            assert hindi.json()["language"] == "hi"
            assert hindi.json()["status"] == "completed"
