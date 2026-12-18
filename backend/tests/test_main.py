import asyncio
import threading

import httpx
import pytest

from backend.app.config import load_settings
from backend.app.main import app, create_app
from backend.app.services import detection, ocr

pytestmark = pytest.mark.anyio


async def test_root(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "Visionassistant-minor",
        "description": app.description,
        "version": "0.1.0",
    }


async def test_health(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


def test_model_warmup_config_defaults_false_and_validates(monkeypatch):
    monkeypatch.delenv("MODEL_WARMUP", raising=False)
    assert load_settings().model_warmup is False

    for truthy in ("true", "1", "yes", "on", "TRUE"):
        monkeypatch.setenv("MODEL_WARMUP", truthy)
        assert load_settings().model_warmup is True

    for falsy in ("false", "0", "no", "off", "FALSE"):
        monkeypatch.setenv("MODEL_WARMUP", falsy)
        assert load_settings().model_warmup is False

    monkeypatch.setenv("MODEL_WARMUP", "maybe")
    with pytest.raises(ValueError, match="MODEL_WARMUP"):
        load_settings()


async def test_lifespan_skips_warmup_by_default(mock_detector, monkeypatch):
    monkeypatch.delenv("MODEL_WARMUP", raising=False)
    application = create_app()

    async with application.router.lifespan_context(application):
        assert application.state.model_warmup_status == "skipped"
        assert not detection.is_loaded()
        assert not detection.is_warmed()
        mock_detector.loader.assert_not_called()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "version": "0.1.0"}


async def test_lifespan_warms_yolo_off_event_loop_when_enabled(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    caller_thread = threading.current_thread()
    warmup_threads = []
    real_warmup = detection.warmup

    def tracked_warmup():
        warmup_threads.append(threading.current_thread())
        return real_warmup()

    monkeypatch.setattr(detection, "warmup", tracked_warmup)
    application = create_app()

    async with application.router.lifespan_context(application):
        assert application.state.model_warmup_status == "ready"
        assert len(warmup_threads) == 1
        assert warmup_threads[0] is not caller_thread
        assert detection.is_loaded() is True
        assert detection.is_warmed() is True
        assert ocr.is_loaded() is True
        assert ocr.is_warmed() is True
        mock_detector.loader.assert_called_once()
        mock_detector.model.predict.assert_called_once()
        mock_ocr.loader.assert_called_once_with(mock_ocr.settings)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "version": "0.1.0"}


async def test_lifespan_handles_warmup_failure_without_crashing_startup(mock_detector, mock_ocr, monkeypatch, caplog):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    mock_detector.loader.side_effect = FileNotFoundError("/private/missing/yolo11n.pt")
    application = create_app()

    with caplog.at_level("WARNING"):
        async with application.router.lifespan_context(application):
            assert application.state.model_warmup_status == "failed"
            assert detection.is_loaded() is False
            assert detection.is_warmed() is False
            assert "/private/missing" not in caplog.text
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json() == {"status": "ok", "version": "0.1.0"}


async def test_readiness_when_warmup_skipped_is_passive(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.delenv("MODEL_WARMUP", raising=False)
    application = create_app()

    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {
                "status": "ready",
                "ready": True,
                "warmup_enabled": False,
                "warmup_status": "skipped",
                "detector_loaded": False,
                "detector_warmed": False,
                "ocr_reader_loaded": False,
                "ocr_reader_warmed": False,
                "agent_enabled": False,
                "version": "0.1.0",
            }
            mock_detector.loader.assert_not_called()
            mock_ocr.loader.assert_not_called()


async def test_readiness_when_warmup_succeeds(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    application = create_app()

    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {
                "status": "ready",
                "ready": True,
                "warmup_enabled": True,
                "warmup_status": "ready",
                "detector_loaded": True,
                "detector_warmed": True,
                "ocr_reader_loaded": True,
                "ocr_reader_warmed": True,
                "agent_enabled": False,
                "version": "0.1.0",
            }
            mock_ocr.loader.assert_called_once_with(mock_ocr.settings)


async def test_readiness_returns_503_when_warmup_fails(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    mock_detector.model.predict.side_effect = RuntimeError("/private/secret/model error")
    application = create_app()

    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 503
            body = ready.json()
            assert body == {
                "status": "not_ready",
                "ready": False,
                "warmup_enabled": True,
                "warmup_status": "failed",
                "detector_loaded": True,
                "detector_warmed": False,
                "ocr_reader_loaded": True,
                "ocr_reader_warmed": True,
                "agent_enabled": False,
                "version": "0.1.0",
            }
            assert "/private/secret" not in ready.text


async def test_readiness_returns_503_when_ocr_warmup_fails(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    mock_ocr.loader.side_effect = ocr.MissingOCRWeights("/private/ocr/hin.traineddata")
    application = create_app()

    async with application.router.lifespan_context(application):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 503
            assert ready.json() == {
                "status": "not_ready",
                "ready": False,
                "warmup_enabled": True,
                "warmup_status": "failed",
                "detector_loaded": True,
                "detector_warmed": True,
                "ocr_reader_loaded": False,
                "ocr_reader_warmed": False,
                "agent_enabled": False,
                "version": "0.1.0",
            }
            assert "/private/ocr" not in ready.text


async def test_readiness_returns_503_while_warmup_in_progress_without_blocking(mock_detector, mock_ocr, monkeypatch):
    monkeypatch.setenv("MODEL_WARMUP", "true")
    started = threading.Event()
    release = threading.Event()
    real_predict = mock_detector.model.predict.return_value

    def blocking_predict(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return real_predict

    mock_detector.model.predict.side_effect = blocking_predict
    application = create_app()
    cm = application.router.lifespan_context(application)
    startup_task = asyncio.create_task(cm.__aenter__())
    try:
        await asyncio.to_thread(started.wait, 5)
        assert started.is_set()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await asyncio.wait_for(client.get("/health/ready"), timeout=1.0)
            assert ready.status_code == 503
            assert ready.json()["warmup_status"] == "warming"
            assert ready.json()["ready"] is False
            assert ready.json()["detector_warmed"] is False
    finally:
        release.set()
        await asyncio.wait_for(startup_task, timeout=5.0)
        await cm.__aexit__(None, None, None)


async def test_readiness_remains_200_after_warmed_default_ocr_profile_is_lru_evicted(mock_detector, mock_ocr, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from backend.app.config import PreprocessingSettings
    from backend.app.services.preprocessing import preprocess_image

    monkeypatch.setenv("MODEL_WARMUP", "true")
    application = create_app()
    buf = BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="PNG")
    prepared = preprocess_image(buf, PreprocessingSettings(64, 64, 100, 45, 215))

    async with application.router.lifespan_context(application):
        assert ocr.cached_profiles() == (("en", "hi"),)
        # Evict the warmed default ("en", "hi") profile via 4 distinct LRU requests.
        for prof in (("en",), ("hi",), ("ta",), ("hi", "en")):
            ocr.recognize_text(prepared, languages=prof)
        assert ("en", "hi") not in ocr.cached_profiles()
        assert len(ocr.cached_profiles()) == ocr.MAX_CACHED_READERS

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            body = ready.json()
            assert body["ready"] is True
            assert body["warmup_status"] == "ready"
            assert body["ocr_reader_loaded"] is True
            assert body["ocr_reader_warmed"] is True
