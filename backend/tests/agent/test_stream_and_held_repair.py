"""Regression tests for iOS physical QA repairs:
- SSE immediate status + keepalive + guaranteed terminal final/error event
- Tailscale HTTPS origin authorization vs unauthorized cross-origin 403
- Wake-phrase normalization in query routing and visual query classification
- Held-object VLM focus isolation (ignoring background laptop/screen OCR text)
"""

import io
import json
import uuid
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.agent.config import AgentSettings
from backend.app.config import PreprocessingSettings, Settings
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from backend.app.services.hybrid_visual import evaluate_contextual_scene
from backend.app.services.query_intents import plan_route
from backend.app.services.visual_query import classify_visual_query
from backend.app.services.vlm_provider import ContextualVisualResult


def _jpeg_bytes() -> bytes:
    img = Image.new("RGB", (320, 240), (180, 180, 180))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_wake_phrase_stripped_in_query_routing_and_visual_classification():
    route = plan_route("auto", "Hey Vision, check the expiry date")
    assert route.selected_service == "expiry"

    intent = classify_visual_query("Hey Vision, what is in my hand?")
    assert intent.category == "held_object"

    intent_hi = classify_visual_query("हे विज़न, मेरे हाथ में क्या है?")
    assert intent_hi.category == "held_object"


def test_held_object_vlm_excludes_unrelated_background_ocr_and_mentions_ignore_screens():
    captured_kwargs = {}

    class FakeVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"

        def answer_visual_question(self, image, query, **kwargs):
            captured_kwargs.update(kwargs)
            return ContextualVisualResult(
                description="It appears to be a blue pen.",
                identified_object="blue pen",
                confidence_band="moderate",
                provider="ollama_local",
                model="qwen2.5vl:3b",
                latency_ms=42.0,
                used_crop=kwargs.get("used_crop", False),
            )

    img = Image.new("RGB", (640, 480), (40, 60, 140))
    det = DetectionResult(
        count=1,
        objects=[
            DetectedObject(
                label="laptop",
                confidence=0.88,
                bounding_box=BoundingBox(x_min=10, y_min=10, x_max=600, y_max=450),
                position="center",
            )
        ],
        image_size=ImageDimensions(width=640, height=480),
    )
    outcome = evaluate_contextual_scene(
        "Hey Vision, what is in my hand?",
        det,
        "en",
        image=img,
        ocr_text="VS Code terminal git log background screen text",
        vlm_provider=FakeVLM(),
    )
    assert outcome is not None
    assert "blue pen" in outcome.spoken_text.lower()
    # Background laptop-screen OCR text must NOT pollute held-object VLM prompt!
    assert captured_kwargs.get("ocr_text") is None
    assert "laptop" in (captured_kwargs.get("focus_hint") or "").lower()


def test_tailscale_https_origin_allowed_when_configured_and_stream_emits_analyzing_and_final():
    tailscale_origin = "https://ayushis-macbook-air.tail68ec8c.ts.net"
    app_settings = Settings(
        cors_origins=("http://127.0.0.1:5500", tailscale_origin),
        log_level="WARNING",
        max_upload_bytes=10 * 1024 * 1024,
        preprocessing=PreprocessingSettings(2048, 2048, 100.0, 45.0, 215.0),
        model_warmup=False,
    )
    app = create_app(AgentSettings(enabled=True), app_settings=app_settings)

    with TestClient(app) as client:
        # Unauthorized origin still blocked with 403 origin_denied
        r_bad = client.post("/api/v1/agent/sessions", headers={"Origin": "https://evil.example.com"})
        assert r_bad.status_code == 403
        assert r_bad.json()["code"] == "origin_denied"

        # Configured Tailscale HTTPS origin succeeds cleanly (201)
        r_sess = client.post("/api/v1/agent/sessions", headers={"Origin": tailscale_origin})
        assert r_sess.status_code == 201
        sess = r_sess.json()

        # SSE stream emits immediate stage=analyzing status followed by terminal event: final
        with client.stream(
            "POST",
            "/api/v1/companion/analyze/stream",
            headers={
                "Origin": tailscale_origin,
                "Authorization": f"Bearer {sess['token']}",
                "Accept": "text/event-stream",
            },
            files={"image": ("pen.jpg", _jpeg_bytes(), "image/jpeg")},
            data={
                "session_id": sess["session_id"],
                "request_id": str(uuid.uuid4()),
                "expected_revision": str(sess["revision"]),
                "query": "Hey Vision, is it safe to cross this busy road?",
                "mode": "auto",
                "language": "en",
            },
        ) as stream_res:
            assert stream_res.status_code == 200
            raw = "".join(stream_res.iter_text())

        assert "event: status" in raw
        assert '"stage": "analyzing"' in raw
        assert "event: final" in raw
        final_line = raw.split("event: final\ndata: ", 1)[1].split("\n\n")[0]
        payload = json.loads(final_line)
        assert payload["status"] == "unsupported"
        assert payload["revision"] == 1
