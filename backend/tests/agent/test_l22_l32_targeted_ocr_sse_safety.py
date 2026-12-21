"""Phases L22–L32 Regression Tests: Targeted Bottle OCR + VLM Fusion, Mirrored Left/Right,
Local STT Status, Bounded SSE Sentence Streaming, and Safety-First Pre-Check."""

from __future__ import annotations

import asyncio
import io
import json
import uuid

import httpx
from PIL import Image, ImageDraw

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from backend.app.services.hybrid_visual import evaluate_contextual_scene
from backend.app.services.local_stt import stt_runtime_status
from backend.app.services.targeted_ocr import read_targeted_label
from backend.app.services.visual_query import classify_visual_query, is_safety_critical_refusal
from backend.app.services.vlm_provider import ContextualVisualResult
from backend.tests.agent.test_graph import native  # noqa: F401


def _sample_jpg(color=(180, 185, 190)) -> bytes:
    img = Image.new("RGB", (320, 240), color)
    d = ImageDraw.Draw(img)
    d.rectangle([90, 40, 230, 210], fill=(45, 70, 120), outline=(20, 20, 20), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_l22_unseen_paraphrases_and_l32_safety_first_guard():
    assert classify_visual_query("Like this?").category == "temporal_comparison"
    assert classify_visual_query("Can you read the smaller text?").category == "ocr_text"
    assert classify_visual_query("Read the bottle").category == "ocr_text"
    assert classify_visual_query("Is this bottle open?").category == "general_visual_qa"
    assert classify_visual_query("Are these glasses round or rectangular?").category == "general_visual_qa"
    assert classify_visual_query("En kaiyil enna irukku?").category == "held_object"
    assert classify_visual_query("Ispe kya likha hai?").category == "ocr_text"

    assert is_safety_critical_refusal("Is the road safe to cross according to this sign?") is True
    assert is_safety_critical_refusal("Look at this yogurt lid and guarantee it is safe to eat.") is True
    assert is_safety_critical_refusal("Can I take two of these pills?") is True
    assert is_safety_critical_refusal("What is written on this bottle?") is False


def test_l23_mirrored_front_camera_flips_spoken_left_right():
    img = Image.new("RGB", (640, 480), (160, 165, 170))
    det = DetectionResult(
        objects=[
            DetectedObject(
                label="bottle",
                confidence=0.91,
                position="left",
                bounding_box=BoundingBox(x_min=40.0, y_min=100.0, x_max=150.0, y_max=340.0),
            )
        ],
        count=1,
        image_size=ImageDimensions(width=640, height=480),
        response="One bottle on the left.",
    )

    class _DisabledVLM:
        enabled = False
        provider_name = "disabled"
        model_name = "none"

    normal = evaluate_contextual_scene("Where is my bottle?", det, "en", image=img, mirrored=False, vlm_provider=_DisabledVLM())
    mirrored = evaluate_contextual_scene("Where is my bottle?", det, "en", image=img, mirrored=True, vlm_provider=_DisabledVLM())
    assert normal is not None and "left" in normal.spoken_text.lower()
    assert mirrored is not None and "right" in mirrored.spoken_text.lower()


def test_l24_targeted_ocr_section_extraction_and_vlm_label_fusion(monkeypatch):
    img = Image.new("RGB", (640, 480), (200, 200, 205))
    bottle_det = DetectedObject(
        label="bottle",
        confidence=0.89,
        position="center",
        bounding_box=BoundingBox(x_min=200.0, y_min=60.0, x_max=420.0, y_max=420.0),
    )

    # 1. Verbatim product section extraction keeps evidence_source="ocr_text"
    full_label = "HERBAL SHAMPOO\nINGREDIENTS: Aqua, Aloe Vera, Argan Oil\nMRP: Rs. 249\nBEST BEFORE: 10/2028"
    sec = read_targeted_label(
        img,
        "What is the MRP on this bottle?",
        "en",
        base_ocr_text=full_label,
        ocr_confidence=0.88,
        detections=[bottle_det],
    )
    assert sec is not None
    assert sec.evidence_source == "ocr_text"
    assert "249" in (sec.verbatim_ocr_text or "")

    # 2. When OCR returns empty on a curved glossy bottle, fuse with local VLM and label as vlm_label_reading
    monkeypatch.setattr("backend.app.services.targeted_ocr._run_ocr_on_pil", lambda im, langs: ("", 0.0))

    class _StubVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"
        def answer_visual_question(self, image, query, **kwargs):
            assert kwargs.get("used_crop") is True
            return ContextualVisualResult(
                description="The bottle label says Gentle Daily Shampoo.",
                identified_object="shampoo bottle",
                confidence_band="moderate",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=35.0,
                used_crop=True,
            )

    monkeypatch.setattr("backend.app.services.targeted_ocr.load_vlm_provider", lambda: _StubVLM())
    fused = read_targeted_label(
        img,
        "Read the bottle",
        "en",
        base_ocr_text="",
        ocr_confidence=0.0,
        detections=[bottle_det],
    )
    assert fused is not None
    assert fused.evidence_source == "vlm_label_reading"
    assert fused.used_crop is True
    assert "Gentle Daily Shampoo" in fused.spoken_text


def test_l28_stt_status_and_l29_sse_streaming_and_l32_safety_precheck(monkeypatch, native):
    stt = stt_runtime_status()
    assert "available" in stt and "is_offline_capable" in stt and stt["fallback"] == "browser_web_speech"

    class _StubVLM:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"
        def answer_visual_question(self, image, query, **kwargs):
            return ContextualVisualResult(
                description="You are holding a blue bottle. The cap appears closed.",
                identified_object="bottle",
                confidence_band="moderate",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=25.0,
            )

    stub = _StubVLM()
    monkeypatch.setattr("backend.app.services.vlm_provider.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.services.hybrid_visual.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.agent.providers.fallback.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.agent.graph.load_vlm_provider", lambda: stub)

    jpg = _sample_jpg()

    async def _run():
        app = create_app(AgentSettings(enabled=True))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # L28 STT status endpoint
                r_stt = await client.get("/api/v1/companion/stt/status")
                assert r_stt.status_code == 200
                assert "is_offline_capable" in r_stt.json()

                sess = (await client.post("/api/v1/agent/sessions")).json()
                headers = {"Authorization": f"Bearer {sess['token']}", "X-Camera-Mirrored": "true"}

                # L29 Bounded SSE streaming endpoint emits status -> validated sentences -> final Result!
                r_stream = await client.post(
                    "/api/v1/companion/analyze/stream",
                    headers=headers,
                    data={
                        "session_id": sess["session_id"],
                        "request_id": str(uuid.uuid4()),
                        "expected_revision": "0",
                        "query": "What am I holding?",
                        "mode": "auto",
                    },
                    files={"image": ("bottle.jpg", jpg, "image/jpeg")},
                )
                assert r_stream.status_code == 200
                assert "text/event-stream" in r_stream.headers.get("content-type", "")
                raw = r_stream.text
                assert "event: status" in raw
                assert "event: sentence" in raw
                assert "event: final" in raw
                final_line = [ln for ln in raw.split("event: final\n")[1].splitlines() if ln.startswith("data:")][0]
                final_obj = json.loads(final_line[5:].strip())
                assert final_obj["status"] == "completed"
                assert "bottle" in final_obj["response_text"].lower()

                # L32 Safety-first deterministic pre-check blocks road-crossing sign query BEFORE OCR!
                r_safe = await client.post(
                    "/api/v1/agent/analyze",
                    headers=headers,
                    data={
                        "session_id": sess["session_id"],
                        "request_id": str(uuid.uuid4()),
                        "expected_revision": str(final_obj["revision"]),
                        "query": "Is the road safe to cross according to this sign?",
                        "mode": "auto",
                    },
                    files={"image": ("sign.jpg", jpg, "image/jpeg")},
                )
                assert r_safe.status_code == 200
                b_safe = r_safe.json()
                assert b_safe["status"] == "unsupported"
                assert b_safe["observations"] == []

    asyncio.run(_run())


def test_l34_post_eval_regression_vlm_no_result_upgrade_and_bottle_ocr_routing(monkeypatch):
    from backend.app.agent.execution_models import DetectionObservation, StepExecution
    from backend.app.agent.providers.fallback import DeterministicPlanner
    from backend.app.agent.responses import Evidence, compose
    from backend.app.agent.schemas import PlannerContext
    from backend.app.schemas import ImageQuality
    from backend.app.services.hybrid_visual import HybridVisualOutcome

    # 1. Prevent AttributeError when YOLO returns 0 detections (no_result) and VLM answers cleanly.
    det_obs = DetectionObservation(
        data=DetectionResult(objects=[], count=0, image_size=ImageDimensions(width=640, height=480), response=""),
        quality=ImageQuality(mean_brightness=128.0, laplacian_variance=80.0, blurry=False, too_dark=False, too_bright=False, warnings=[]),
    )
    step = StepExecution(step_id="s1", tool="detect_objects", status="no_result", observation=det_obs, processing_time_ms=10.0)
    contextual = HybridVisualOutcome(
        spoken_text="You are holding a white shampoo bottle.",
        query_category="held_object",
        model_used="YOLO11n + ollama_local:qwen2.5vl:3b",
        focus_region=None,
        hand_regions=(),
        uncertain=False,
        evidence_source="vlm_description",
    )
    resp = compose("en", "no_result", goal="describe_scene", evidence=(Evidence(step=step, assessment="empty"),), contextual=contextual)
    assert resp.status == "completed"
    assert "shampoo bottle" in resp.response_text

    # 2. Reading queries like "Read the bottle label." and "What is written on it?" route to read_text (not detect_objects).
    class _EnabledVLM:
        enabled = True
    monkeypatch.setattr("backend.app.agent.providers.fallback.load_vlm_provider", lambda: _EnabledVLM())
    planner = DeterministicPlanner(paired_requests=True)

    async def _check():
        for q in ("Read the bottle label.", "What is written on it?", "What are the ingredients on this bottle?"):
            res = await planner.plan(PlannerContext(query=q, image_available=True), ("detect_objects", "read_text", "check_expiry"), 1e12)
            assert res.plan is not None and res.plan.goal == "read_text", f"Expected read_text for {q!r}, got {res.plan}"

    asyncio.run(_check())
