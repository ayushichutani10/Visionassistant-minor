"""Deterministic E1.5 cross-route admission control and contention tests."""

import asyncio
from io import BytesIO
from threading import Event
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from backend.app.agent.config import AgentSettings
from backend.app.agent.execution_models import ExecutionLimits
from backend.app.agent.executor import ExecutionEngine
from backend.app.agent.image_context import TrustedImageContext
from backend.app.agent.schemas import AgentPlan, PlanStep
from backend.app.agent.workers import WorkerPool
from backend.app.config import load_settings
from backend.app.main import create_app
from backend.app.services import ocr
from backend.app.services.admission import NATIVE_ADMISSION
from backend.tests.agent.test_graph import ON, native  # noqa: F401

pytestmark = pytest.mark.anyio
LEGACY_URL = "/api/v1/analyze"
AGENT_BASE = "/api/v1/agent"


def make_photo(size=(240, 120)):
    stream = BytesIO()
    Image.new("RGB", size, (150, 150, 150)).save(stream, format="PNG")
    return stream.getvalue()


async def create_session(client):
    r = await client.post(AGENT_BASE + "/sessions")
    assert r.status_code == 201
    return r.json()


async def send_agent(client, session, query, *, rev=0, image=None, ocr_languages=None):
    headers = {"Authorization": "Bearer " + session["token"]}
    data = {
        "session_id": session["session_id"],
        "expected_revision": rev,
        "query": query,
        "request_id": str(uuid4()),
    }
    if ocr_languages is not None:
        data["ocr_languages"] = ocr_languages
    if image is None:
        return await client.post(AGENT_BASE + "/followup", headers=headers, json=data)
    return await client.post(AGENT_BASE + "/analyze", headers=headers, data=data, files={"image": ("p.png", image)})


async def test_concurrent_legacy_and_agent_detection_and_ocr_progress(native):
    """Legacy detection blocks a second detection without blocking agent OCR or occupying agent workers."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    real_predict = native[1].return_value

    def slow_detect(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return real_predict

    native[1].side_effect = slow_detect
    application = create_app(ON)
    photo = make_photo()
    async with application.router.lifespan_context(application):
        runtime = application.state.agent
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            session = await create_session(client)
            legacy_task = asyncio.create_task(
                client.post(LEGACY_URL, files={"image": ("p.png", photo)}, data={"mode": "object"})
            )
            try:
                await asyncio.wait_for(started.wait(), 2)
                assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 1

                # Second legacy detection gets 503 immediately.
                legacy_busy = await client.post(LEGACY_URL, files={"image": ("p.png", photo)}, data={"mode": "object"})
                assert legacy_busy.status_code == 503

                # Agent detection fails fast (503) without occupying an agent worker thread.
                agent_det = await send_agent(client, session, "Identify objects", rev=0, image=photo)
                assert agent_det.status_code == 503
                assert agent_det.json()["status"] == "unavailable"
                assert runtime.workers.outstanding == 0

                # Unrelated agent OCR progresses freely during detection contention.
                rev = agent_det.json()["revision"]
                agent_ocr = await send_agent(client, session, "Read this label", rev=rev, image=photo)
                assert agent_ocr.status_code == 200
                assert agent_ocr.json()["status"] == "completed"
            finally:
                release.set()
                legacy_done = await asyncio.wait_for(legacy_task, 5)
            assert legacy_done.status_code == 200
            assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 0

            # Recovery: agent detection succeeds once legacy detection finishes.
            rev2 = agent_ocr.json()["revision"]
            recovered = await send_agent(client, session, "Identify objects", rev=rev2, image=photo)
            assert recovered.status_code == 200
            assert recovered.json()["status"] == "completed"


async def test_agent_ocr_and_expiry_progress_during_legacy_ocr_saturation(native):
    """Legacy OCR saturation holds at most 1/2 OCR permits, preserving 1 OCR permit for agent progress."""
    loop = asyncio.get_running_loop()
    legacy_started = asyncio.Event()
    release_legacy = Event()
    legacy_reader_ref = []

    def controlled_read(reader, img):
        if not legacy_reader_ref:
            legacy_reader_ref.append(reader)
            loop.call_soon_threadsafe(legacy_started.set)
            assert release_legacy.wait(5)
        return [("EXP 31 Dec 2030", 0.96, (10, 10, 200, 40))]

    native[0].side_effect = controlled_read
    application = create_app(ON)
    photo = make_photo()
    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            session = await create_session(client)
            # Legacy holds default ("en", "hi") profile (1/1 legacy OCR permit).
            legacy_first = asyncio.create_task(
                client.post(LEGACY_URL, files={"image": ("p.png", photo)}, data={"mode": "ocr"})
            )
            try:
                await asyncio.wait_for(legacy_started.wait(), 2)
                snap = NATIVE_ADMISSION.snapshot()["ocr"]
                assert snap["active"] == 1 and snap["legacy_active"] == 1

                # Second legacy OCR is rejected with 503 (legacy limit = 1).
                legacy_second = await client.post(LEGACY_URL, files={"image": ("p.png", photo)}, data={"mode": "ocr"})
                assert legacy_second.status_code == 503

                # Agent expiry on ("en",) profile completes immediately while legacy ("en", "hi") is still active.
                agent_exp = await send_agent(
                    client, session, "When does it expire?", rev=0, image=photo, ocr_languages="en"
                )
                assert agent_exp.status_code == 200
                assert agent_exp.json()["status"] == "completed"
                assert not legacy_first.done()
            finally:
                release_legacy.set()
                first_done = await asyncio.wait_for(legacy_first, 5)
            assert first_done.status_code == 200
            assert NATIVE_ADMISSION.snapshot()["ocr"] == {"active": 0, "legacy_active": 0, "limit": 2, "legacy_limit": 1}


async def test_simultaneous_applications_share_native_admission(native):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    real_predict = native[1].return_value

    def slow_detect(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return real_predict

    native[1].side_effect = slow_detect
    app_a, app_b = create_app(ON), create_app(ON)
    photo = make_photo()
    async with app_a.router.lifespan_context(app_a), app_b.router.lifespan_context(app_b):
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app_a), base_url="http://test") as client_a,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app_b), base_url="http://test") as client_b,
        ):
            sa = await create_session(client_a)
            sb = await create_session(client_b)
            task_a = asyncio.create_task(send_agent(client_a, sa, "Identify objects", rev=0, image=photo))
            try:
                await asyncio.wait_for(started.wait(), 2)
                # App B detection sees process-wide detection limit (1/1) and fails fast without occupying workers.
                det_b = await send_agent(client_b, sb, "Identify objects", rev=0, image=photo)
                assert det_b.status_code == 503
                assert app_b.state.agent.workers.outstanding == 0

                # App B OCR still progresses concurrently.
                ocr_b = await send_agent(client_b, sb, "Read this label", rev=det_b.json()["revision"], image=photo)
                assert ocr_b.status_code == 200
            finally:
                release.set()
                res_a = await asyncio.wait_for(task_a, 5)
            assert res_a.status_code == 200
            assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 0


async def test_admission_retained_during_timed_out_inference_and_shutdown(native):
    started, release = Event(), Event()
    real_predict = native[1].return_value

    def slow_detect(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return real_predict

    native[1].side_effect = slow_detect
    pool = WorkerPool(2)
    engine = ExecutionEngine(
        AgentSettings(enabled=True),
        workers=pool,
        limits=ExecutionLimits(detection_timeout=0.05),
    )
    plan = AgentPlan(
        goal="describe_scene",
        action="execute",
        steps=(PlanStep(id="s1", tool="detect_objects"),),
    )
    ctx = TrustedImageContext.from_upload(BytesIO(make_photo()), load_settings())
    try:
        res = await engine.execute(plan, ctx)
        assert res.status == "timeout" and res.error_code == "tool_timeout"
        assert started.is_set()
        # Admission permit MUST remain held while timed-out native call is still executing.
        assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 1
        assert pool.shutdown(wait=False, cancel_futures=True) is False
        assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 1
    finally:
        release.set()
    assert pool.wait_drained(5) is True
    assert NATIVE_ADMISSION.snapshot()["detection"]["active"] == 0
    assert ctx.closed


async def test_agent_ocr_reader_capacity_error_maps_to_503_unavailable(native, mock_ocr):
    mock_ocr.loader.side_effect = ocr.OCRReaderCapacityError("/private/internal/limit")
    application = create_app(ON)
    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            session = await create_session(client)
            resp = await send_agent(client, session, "Read this label", rev=0, image=make_photo())
            assert resp.status_code == 503
            assert resp.json()["status"] == "unavailable"
            assert "/private/internal" not in resp.text
            assert NATIVE_ADMISSION.snapshot()["ocr"]["active"] == 0
