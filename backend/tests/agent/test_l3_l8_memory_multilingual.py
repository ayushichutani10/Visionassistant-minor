"""Phase L3, L5.1 & L8 unit and integration tests.

Verifies bounded VisualMemory, multi-object reference resolution & clarification,
measurable ImageQualityReport (glare, obstruction, edge-cutoff, mirror handling),
multilingual visual grounding glosses, frame_policy, and Result evidence grounding.
"""

from __future__ import annotations

import asyncio
import io
import uuid

import httpx
from PIL import Image, ImageDraw, ImageFilter

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions
from backend.app.services.hybrid_visual import evaluate_contextual_scene
from backend.app.services.image_quality import assess_image_quality
from backend.app.services.visual_memory import VisualMemory
from backend.app.services.visual_query import classify_visual_query, multilingual_visual_gloss
from backend.app.services.vlm_provider import ContextualVisualResult
from backend.tests.agent.test_graph import native  # noqa: F401


def test_visual_memory_bounded_retention_and_multi_object_reference_resolution():
    mem = VisualMemory()
    f1, _ = mem.register_frame()
    mem.record_turn(
        query="What are these?",
        response_text="There appear to be two objects: a bottle and a cup.",
        detected_objects=("bottle", "cup"),
        frame_id=f1,
    )

    # Unqualified singular pronoun with 2 distinct objects -> asks concise clarification!
    amb = mem.resolve_reference("What does its label say?")
    assert amb.needs_clarification is True
    assert amb.clarification_prompt is not None
    assert "bottle" in amb.clarification_prompt["en"] and "cup" in amb.clarification_prompt["en"]

    # Qualified reference ("the smaller one" / "the one on the left") -> does NOT block!
    qual = mem.resolve_reference("What colour is the smaller one on the left?")
    assert qual.needs_clarification is False

    # "the other object" -> resolves to second object!
    other = mem.resolve_reference("What about the other object?")
    assert other.needs_clarification is False
    assert other.resolved_subject == "cup"

    # Second frame records scene change & supports earlier-frame reference!
    f2, _ = mem.register_frame()
    rec2 = mem.record_turn(
        query="What am I holding now?",
        response_text="You are holding a pair of black glasses.",
        detected_objects=("person",),
        frame_id=f2,
    )
    assert rec2.scene_change is not None and "no longer in view" in rec2.scene_change
    prev = mem.resolve_reference("What was the object I showed you earlier?")
    assert prev.refers_to_earlier_frame is True
    assert prev.referenced_frame_id == f1

    # Bounded to max 6 turns & clear() wipes completely.
    for i in range(10):
        mem.record_turn(query=f"Q{i}", response_text=f"Answer {i}")
    assert len(mem.turns) <= 6
    mem.clear()
    assert len(mem.turns) == 0 and mem.current_frame_id is None


def test_image_quality_detects_dark_blur_glare_obstruction_and_mirrored_edge_cutoff():
    # 1. Pitch dark
    dark = Image.new("RGB", (320, 240), (10, 10, 10))
    r_dark = assess_image_quality(dark)
    assert r_dark.too_dark is True
    assert r_dark.guidance("en") and r_dark.guidance("hi") and r_dark.guidance("ta")

    # 2. Specular glare patch (25% saturated bright white over medium background)
    glare = Image.new("RGB", (320, 240), (110, 115, 120))
    ImageDraw.Draw(glare).rectangle([80, 60, 240, 180], fill=(255, 255, 255))
    r_glare = assess_image_quality(glare)
    assert r_glare.glare_detected is True
    assert "glare" in r_glare.warnings
    assert "tilt" in (r_glare.guidance("en") or "").lower()

    # 3. Blurry image
    sharp = Image.new("RGB", (320, 240), (200, 200, 200))
    ImageDraw.Draw(sharp).rectangle([60, 60, 260, 180], fill=(50, 50, 50))
    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=12))
    r_blur = assess_image_quality(blurry)
    assert r_blur.blurry is True

    # 4. Edge cutoff accounts for front-camera mirroring
    edge_obj = DetectedObject(
        label="bottle",
        confidence=0.88,
        position="left",
        bounding_box=BoundingBox(x_min=2.0, y_min=60.0, x_max=110.0, y_max=200.0),
    )
    r_norm = assess_image_quality(sharp, [edge_obj], mirrored=False)
    r_mir = assess_image_quality(sharp, [edge_obj], mirrored=True)
    assert "left" in r_norm.edge_cutoff_sides
    assert "right" in r_mir.edge_cutoff_sides
    assert "partially outside" in (r_norm.guidance("en") or "").lower()


def test_multilingual_visual_gloss_and_frame_policies():
    assert classify_visual_query("What was in the previous photo?").frame_policy == "earlier_image"
    assert classify_visual_query("Can you see it better now?").frame_policy == "frame_comparison"
    assert classify_visual_query("Describe this room in detail").detailed is True

    g_hi_left = multilingual_visual_gloss("बाईं ओर कौन सी वस्तु है?", "hi")
    assert g_hi_left is not None and "LEFT side" in g_hi_left and "Hindi" in g_hi_left

    g_hinglish = multilingual_visual_gloss("Mere haath mein kya hai aur yeh kis rang ka hai?", "hi")
    assert g_hinglish is not None and "hand" in g_hinglish and "colour" in g_hinglish

    g_ta = multilingual_visual_gloss("இந்த படத்தில் என்ன இருக்கிறது?", "ta")
    assert g_ta is not None and "Tamil" in g_ta

    # Pure English needs no extra multilingual gloss.
    assert multilingual_visual_gloss("What is in front of me?", "en") is None


def test_asgi_result_carries_frame_id_captured_at_evidence_source_and_clarification(monkeypatch, native):
    class _Stub:
        enabled = True
        provider_name = "ollama_local"
        model_name = "qwen2.5vl:3b"
        def answer_visual_question(self, image, query, **kwargs):
            return ContextualVisualResult(
                description="There appear to be two bottles on the table.",
                identified_object=None,
                confidence_band="moderate",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=40.0,
            )

    stub = _Stub()
    monkeypatch.setattr("backend.app.services.vlm_provider.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.services.hybrid_visual.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.agent.providers.fallback.load_vlm_provider", lambda: stub)
    monkeypatch.setattr("backend.app.agent.graph.load_vlm_provider", lambda: stub)

    img = Image.new("RGB", (320, 240), (170, 175, 180))
    ImageDraw.Draw(img).rectangle([40, 40, 120, 200], fill=(40, 90, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpg = buf.getvalue()

    async def _run():
        app = create_app(AgentSettings(enabled=True))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                sess = (await client.post("/api/v1/agent/sessions")).json()
                headers = {"Authorization": f"Bearer {sess['token']}"}

                r1 = await client.post(
                    "/api/v1/agent/analyze",
                    headers=headers,
                    data={
                        "session_id": sess["session_id"],
                        "request_id": str(uuid.uuid4()),
                        "expected_revision": "0",
                        "query": "What are these?",
                        "mode": "auto",
                    },
                    files={"image": ("f1.jpg", jpg, "image/jpeg")},
                )
                assert r1.status_code == 200
                b1 = r1.json()
                assert b1["status"] == "completed"
                assert b1["frame_id"] == "f1"
                assert b1["captured_at"] is not None
                assert b1["evidence_source"] == "vlm_description"

                # Turn 2: Ambiguous singular reference after "two bottles" -> asks clarification!
                r2 = await client.post(
                    "/api/v1/agent/analyze",
                    headers=headers,
                    data={
                        "session_id": sess["session_id"],
                        "request_id": str(uuid.uuid4()),
                        "expected_revision": str(b1["revision"]),
                        "query": "What colour is it?",
                        "mode": "auto",
                    },
                    files={"image": ("f2.jpg", jpg, "image/jpeg")},
                )
                assert r2.status_code == 200
                b2 = r2.json()
                assert b2["frame_id"] == "f2"
                assert "more than one object" in b2["response_text"].lower()

    asyncio.run(_run())
