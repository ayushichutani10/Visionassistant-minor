import asyncio
from dataclasses import replace
from io import BytesIO
from threading import Event

import pytest
from PIL import Image
from starlette import formparsers
from starlette.datastructures import State

from backend.app.analyze import MULTIPART_OVERHEAD_BYTES
from backend.app.main import app
from backend.app.services import ocr
from backend.app.services.admission import NATIVE_ADMISSION
from backend.app.services.router import SERVICE_REGISTRY

pytestmark = pytest.mark.anyio
URL = "/api/v1/analyze"


def image_bytes(image_format="PNG", size=(16, 12)):
    buffer = BytesIO()
    with Image.new("RGB", size) as image:
        image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
async def test_valid_image(client, image_format, mock_ocr):
    response = await client.post(
        URL,
        files={"image": ("misleading.gif", image_bytes(image_format), "image/gif")},
        data={"mode": "ocr", "query": "What does this say?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "ocr"
    assert body["image"] == {"format": image_format, "width": 16, "height": 12}
    assert body["processed_size"] == {"width": 16, "height": 12}
    assert body["quality"]["laplacian_variance"] == 0
    assert body["quality"]["mean_brightness"] == 0
    assert {warning["code"] for warning in body["quality"]["warnings"]} == {"blurry", "too_dark"}
    assert body["service_result"]["service_name"] == "ocr"
    assert body["service_result"]["result"] == {
        "text": "", "regions": [], "image_size": {"width": 16, "height": 12}, "languages": ["en", "hi"]
    }
    assert body["service_result"]["confidence"] is None
    assert body["service_result"]["warnings"] == body["quality"]["warnings"]
    assert body["spoken_response"] == body["service_result"]["spoken_response"]


async def test_defaults_to_auto(client):
    response = await client.post(URL, files={"image": ("image.png", image_bytes())})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "auto"
    assert body["status"] == "clarification_required"
    assert body["clarification"]["reason"] == "missing_query"
    assert body["service_result"] is None


async def test_auto_routes_query(client, mock_ocr):
    response = await client.post(
        URL, files={"image": ("image.png", image_bytes())}, data={"query": "Has this expired?"}
    )
    assert response.status_code == 200
    assert response.json()["service_result"]["service_name"] == "expiry"


async def test_service_error(client, monkeypatch):
    def failing_service(image, query):
        raise RuntimeError("internal failure")

    monkeypatch.setitem(SERVICE_REGISTRY, "ocr", failing_service)
    response = await client.post(
        URL, files={"image": ("image.png", image_bytes())}, data={"mode": "ocr"}
    )

    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert body["image"]["format"] == "PNG"
    assert body["quality"]["warnings"]
    assert body["service_result"]["warnings"][0]["code"] == "service_error"
    assert body["service_result"]["result"] is None
    assert body["service_result"]["confidence"] is None
    assert "internal failure" not in response.text


@pytest.mark.parametrize(
    ("content", "status_code", "detail"),
    [
        (b"not an image", 422, "corrupted"),
        (image_bytes()[:40], 422, "corrupted"),
        (b"", 422, "empty"),
        (image_bytes("GIF"), 415, "Supported image formats"),
        (image_bytes(size=(4097, 1)), 422, "dimensions"),
    ],
)
async def test_rejects_invalid_image(client, content, status_code, detail):
    response = await client.post(URL, files={"image": ("image.png", content, "image/png")})

    assert response.status_code == status_code
    assert response.json()["status"] == "error"
    assert detail in response.json()["detail"]


async def test_missing_image(client):
    response = await client.post(URL, data={"mode": "auto"})
    assert response.status_code == 422
    assert response.json()["status"] == "error"
    assert "image" in response.json()["detail"]


async def test_oversized_upload(client, monkeypatch):
    content = image_bytes()
    monkeypatch.setattr(
        app, "state", State({"settings": replace(app.state.settings, max_upload_bytes=len(content) - 1)})
    )
    response = await client.post(URL, files={"image": ("image.png", content)})
    assert response.status_code == 413
    assert response.json()["status"] == "error"


async def test_invalid_mode(client):
    response = await client.post(
        URL, files={"image": ("image.png", image_bytes())}, data={"mode": "invalid"}
    )
    assert response.status_code == 422
    assert response.json()["status"] == "error"
    assert "mode" in response.json()["detail"]


@pytest.fixture
def upload_files(monkeypatch):
    files = []
    open_spool = formparsers.SpooledTemporaryFile

    def track_spool(*args, **kwargs):
        file = open_spool(*args, **kwargs)
        files.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_spool)
    return files


async def test_upload_closes_after_analysis(client, upload_files):
    response = await client.post(URL, files={"image": ("camera.png", image_bytes())})

    assert response.status_code == 200
    assert len(upload_files) == 1 and upload_files[0].closed


async def test_spooled_upload_closes_after_inference_failure(client, monkeypatch, upload_files):
    def failing_service(image, query):
        raise RuntimeError("Inference failed")

    monkeypatch.setitem(SERVICE_REGISTRY, "ocr", failing_service)
    # PNG readers ignore trailing bytes. Padding forces the multipart file to disk.
    content = image_bytes() + b"\0" * (1024 * 1024)
    response = await client.post(URL, files={"image": ("camera.png", content)}, data={"mode": "ocr"})

    assert response.status_code == 500
    assert len(upload_files) == 1 and upload_files[0]._rolled and upload_files[0].closed


async def test_streaming_body_limit_closes_partial_upload(client, monkeypatch, upload_files):
    monkeypatch.setattr(
        app, "state", State({"settings": replace(app.state.settings, max_upload_bytes=1024)})
    )

    async def chunks():
        yield b'--camera\r\nContent-Disposition: form-data; name="image"; filename="camera.png"\r\n\r\n'
        yield b"x" * (1024 * 1024 + 1)
        yield b"x" * MULTIPART_OVERHEAD_BYTES
        pytest.fail("The server continued reading an oversized request")

    response = await client.post(
        URL, content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=camera"}
    )

    assert response.status_code == 413
    assert response.json() == {"status": "error", "detail": "Request exceeds the multipart body size limit"}
    assert len(upload_files) == 1
    assert upload_files[0]._rolled and upload_files[0].closed


@pytest.mark.parametrize(("origin", "status"), [("http://localhost:5173", 200), ("http://localhost:9000", 400)])
async def test_cors_preflight(client, origin, status):
    response = await client.options(
        URL, headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )

    assert response.status_code == status
    assert response.headers.get("access-control-allow-origin") == (origin if status == 200 else None)


@pytest.mark.parametrize(("language", "expected"), [
    ("en", "The service is busy. Try again later."),
    ("hi", "सेवा व्यस्त है। बाद में प्रयास करें।"),
    ("ta", "சேவை தற்போது பிஸியாக உள்ளது. பின்னர் முயலுங்கள்."),
])
async def test_legacy_saturation_returns_localized_503(client, mock_ocr, language, expected):
    release = Event()
    loop = asyncio.get_running_loop()
    started_async = asyncio.Event()

    def slow_read(reader, img):
        loop.call_soon_threadsafe(started_async.set)
        assert release.wait(5)
        return [("EXP 31 Dec 2030", 0.96, (2, 2, 14, 10))]

    mock_ocr.read_lines.side_effect = slow_read
    payload = image_bytes()
    first = asyncio.create_task(
        client.post(URL, files={"image": ("label.png", payload)}, data={"mode": "ocr"})
    )
    try:
        await asyncio.wait_for(started_async.wait(), 2)
        second = await client.post(
            URL,
            files={"image": ("label.png", payload)},
            data={"mode": "ocr", "language": language},
        )
        assert second.status_code == 503
        assert second.json() == {"status": "error", "detail": expected}
    finally:
        release.set()
        first_resp = await asyncio.wait_for(first, 5)
    assert first_resp.status_code == 200
    assert NATIVE_ADMISSION.snapshot()["ocr"]["active"] == 0


async def test_legacy_expiry_does_not_double_count_and_releases_on_exception(client, mock_ocr):
    mock_ocr.read_lines.return_value = [("EXP 31 Dec 2030", 0.96, (2, 2, 14, 10))]
    payload = image_bytes()
    ok = await client.post(URL, files={"image": ("label.png", payload)}, data={"mode": "expiry"})
    assert ok.status_code == 200
    assert NATIVE_ADMISSION.snapshot()["ocr"]["active"] == 0

    mock_ocr.read_lines.side_effect = RuntimeError("/private/secret/crash")
    err = await client.post(URL, files={"image": ("label.png", payload)}, data={"mode": "ocr"})
    assert err.status_code == 500
    assert "/private/secret" not in err.text
    assert NATIVE_ADMISSION.snapshot()["ocr"]["active"] == 0


@pytest.mark.parametrize(("language", "expected"), [
    ("en", "The service is busy. Try again later."),
    ("hi", "सेवा व्यस्त है। बाद में प्रयास करें।"),
    ("ta", "சேவை தற்போது பிஸியாக உள்ளது. பின்னர் முயலுங்கள்."),
])
async def test_legacy_ocr_reader_capacity_error_returns_503(client, mock_ocr, language, expected):
    mock_ocr.loader.side_effect = ocr.OCRReaderCapacityError("internal capacity detail")
    response = await client.post(
        URL,
        files={"image": ("label.png", image_bytes())},
        data={"mode": "ocr", "language": language},
    )
    assert response.status_code == 503
    assert response.json() == {"status": "error", "detail": expected}
    assert "internal capacity detail" not in response.text
    assert NATIVE_ADMISSION.snapshot()["ocr"]["active"] == 0
