import asyncio
from io import BytesIO

import pytest
from PIL import Image

from backend.app.main import app
from backend.app.services import ocr
from backend.app.services.preprocessing import preprocess_image
from backend.app.services.router import SERVICE_REGISTRY, route_analysis

pytestmark = pytest.mark.anyio
URL = "/api/v1/analyze"


@pytest.fixture
def png():
    with BytesIO() as buffer, Image.new("RGB", (24, 24)) as image:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


async def test_concurrent_ocr_and_expiry_keep_their_own_languages(client, monkeypatch, mock_ocr, png):
    scripts = {"en": "EXP 31 December 2030", "hi": "समाप्ति 31 दिसंबर 2030", "ta": "காலாவதி 31 டிசம்பர் 2030"}
    monkeypatch.setattr(ocr, "_load_reader", lambda settings: settings.languages[0])
    monkeypatch.setattr(ocr, "_read_lines", lambda reader, image: [(scripts[reader], 0.99, (0, 0, 20, 10))])
    requests = [("ocr", "en"), ("expiry", "hi"), ("ocr", "ta"), ("expiry", "ta"), ("ocr", "en")]

    responses = await asyncio.gather(*(
        client.post(URL, files={"image": ("label.png", png)},
                    data={"mode": mode, "language": profile, "ocr_languages": profile})
        for mode, profile in requests
    ))

    for response, (mode, profile) in zip(responses, requests, strict=True):
        assert response.status_code == 200
        body = response.json()
        assert body["language"]["ocr_languages"] == [profile]
        assert body["language"]["response"] == profile
        assert body["routing"]["selected_service"] == mode
        result = body["service_result"]["result"]
        if mode == "ocr":
            assert result["text"] == scripts[profile]
        else:
            assert result["recognized_text"] == scripts[profile]
            assert result["normalized_date"] == "2030-12-31"


async def test_concurrent_cold_detection_loads_once(client, mock_detector, png):
    responses = await asyncio.gather(*(
        client.post(URL, files={"image": ("scene.png", png)},
                    data={"mode": "object", "language": language})
        for language in ("en", "hi", "ta")
    ))
    mock_detector.loader.assert_called_once()
    assert mock_detector.model.predict.call_count == 3
    for response, language in zip(responses, ("en", "hi", "ta"), strict=True):
        assert response.status_code == 200
        body = response.json()
        assert body["language"]["response"] == language
        assert body["service_result"]["result"]["count"] == 0


async def test_internal_auto_route_uses_requested_tamil_document_profile(mock_ocr, png):
    image = preprocess_image(BytesIO(png), app.state.settings.preprocessing)

    outcome = route_analysis("auto", image, "தமிழ் எழுத்தைப் படி")

    assert outcome.result["languages"] == ["ta"]


async def test_inference_failure_omits_sensitive_details_from_logs_and_response(client, monkeypatch, caplog, png):
    def broken(image, query):
        raise RuntimeError("/private/camera/customer-document.png")

    monkeypatch.setitem(SERVICE_REGISTRY, "ocr", broken)
    response = await client.post(URL, files={"image": ("label.png", png)},
                                 data={"mode": "ocr", "language": "ta"})
    assert response.status_code == 500
    assert response.json()["service_result"]["warnings"][0]["code"] == "service_error"
    assert response.json()["language"]["response"] == "ta"
    for output in (response.text, caplog.text):
        assert "customer-document.png" not in output
        assert "Traceback" not in output
