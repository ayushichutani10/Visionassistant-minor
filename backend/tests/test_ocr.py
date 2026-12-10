from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import Barrier
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.app.config import OCRSettings, PreprocessingSettings
from backend.app.services import ocr
from backend.app.services.preprocessing import preprocess_image
from backend.app.services.router import route_analysis


@pytest.fixture
def image():
    upload = BytesIO()
    Image.new("RGB", (120, 60), "white").save(upload, format="PNG")
    return preprocess_image(upload, PreprocessingSettings(60, 60, 100, 45, 215))


@pytest.mark.parametrize("text", ["Welcome", "आपका स्वागत है", "Library — स्वागत है"])
def test_ocr_preserves_recognized_unicode(image, mock_ocr, text):
    mock_ocr.read_lines.return_value = [(text, 0.95, (10, 3, 28, 13))]

    result = ocr.recognize_text(image)

    assert result.text == text
    assert result.languages == ("en", "hi")
    assert result.image_size.model_dump() == {"width": 120, "height": 60}
    assert result.regions[0].model_dump() == {
        "text": text,
        "confidence": 0.95,
        "bounding_box": {"x_min": 20, "y_min": 6, "x_max": 56, "y_max": 26},
    }
    mock_ocr.read_lines.assert_called_once_with(mock_ocr.reader, image.resized)


def test_reading_order_and_configured_confidence_filter(image, mock_ocr, monkeypatch):
    settings = replace(mock_ocr.settings, languages=("hi", "en"), confidence=0.65)
    monkeypatch.setattr(ocr, "load_ocr_settings", lambda: settings)
    # The first column is read in full before the second.
    mock_ocr.read_lines.return_value = [
        ("Library\n", 0.90, (-1, 2, 20, 8)),
        ("स्वागत है", 0.65, (2, 14, 24, 20)),
        ("Hours", 0.85, (29, 3, 62, 10)),
        ("uncertain", 0.64, (30, 14, 55, 19)),
        (" ", 0.99, (30, 22, 55, 28)),
    ]

    response = ocr.analyze(image)

    assert response.result["text"] == "Library\nस्वागत है\nHours"
    assert response.result["languages"] == ["hi", "en"]
    assert response.result["regions"][0]["bounding_box"]["x_min"] == 0
    assert response.result["regions"][-1]["bounding_box"]["x_max"] == 120
    assert response.confidence == pytest.approx(0.80)
    assert response.spoken_response.startswith("Some text may be missing or inaccurate.\nLibrary\nस्वागत है")
    assert response.spoken_response.endswith(image.quality.warnings[-1].message)
    assert [warning.code for warning in response.warnings] == ["blurry", "too_bright", "low_text_confidence"]


def test_empty_after_confidence_filter(image, mock_ocr):
    mock_ocr.read_lines.return_value = [("barely legible", 0.2, (1, 2, 10, 12))]

    response = ocr.analyze(image)

    assert response.status == "ok"
    assert response.result["text"] == ""
    assert response.result["regions"] == []
    assert response.confidence is None
    assert response.spoken_response == "No readable text was detected. Try moving closer or improving the lighting."
    assert response.warnings == image.quality.warnings


def test_lazy_concurrent_reader_reuse(image, mock_ocr):
    mock_ocr.loader.assert_not_called()
    barrier = Barrier(4, timeout=5)

    def recognize():
        barrier.wait()
        return ocr.recognize_text(image)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(recognize) for _ in range(4)]
        assert all(result.result().text == "" for result in results)

    mock_ocr.loader.assert_called_once_with(mock_ocr.settings)
    assert mock_ocr.read_lines.call_count == 4


def test_missing_language_file_is_rejected(tmp_path):
    (tmp_path / "eng.traineddata").touch()
    settings = OCRSettings(tmp_path, ("en", "hi"), 0.5)

    with pytest.raises(FileNotFoundError, match="hin.traineddata"):
        ocr._load_reader(settings)


def test_native_adapter_skips_nontext_and_clears_page(image):
    reader = Mock()
    iterator = reader.GetIterator.return_value
    iterator.Empty.side_effect = [True, False]
    iterator.GetUTF8Text.return_value = "Library"
    iterator.Confidence.return_value = 90
    iterator.BoundingBox.return_value = (1, 2, 30, 18)
    iterator.Next.side_effect = [True, False]

    assert ocr._read_lines(reader, image.resized) == [("Library", 0.9, (1, 2, 30, 18))]
    reader.SetImage.assert_called_once_with(image.resized)
    reader.Recognize.assert_called_once()
    reader.Clear.assert_called_once()


def test_initialization_can_be_retried(image, mock_ocr):
    mock_ocr.loader.side_effect = [RuntimeError("invalid model"), mock_ocr.reader]

    failure = route_analysis("ocr", image)
    recovered = route_analysis("ocr", image)

    assert failure.status == "error"
    assert failure.result is failure.confidence is None
    assert failure.warnings[0].code == "service_error"
    assert "invalid model" not in failure.spoken_response
    assert recovered.status == "ok"
    assert mock_ocr.loader.call_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["ocr", "auto"])
async def test_ocr_endpoint_with_exif_orientation(client, mock_ocr, mode):
    upload = BytesIO()
    image = Image.new("RGB", (80, 40))
    exif = image.getexif()
    exif[274] = 6
    image.save(upload, format="PNG", exif=exif)
    mock_ocr.read_lines.return_value = [("Welcome — नमस्ते", 0.95, (1, 2, 12, 24))]

    response = await client.post(
        "/api/v1/analyze",
        files={"image": ("label.png", upload.getvalue())},
        data={"mode": mode, "query": "What does this say?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["image"] == {"width": 80, "height": 40, "format": "PNG"}
    assert body["processed_size"] == {"width": 40, "height": 80}
    assert body["clarification"] is None
    assert body["spoken_response"].startswith("Welcome — नमस्ते")
    result = body["service_result"]
    assert result["service_name"] == "ocr"
    assert result["result"] == {
        "text": "Welcome — नमस्ते",
        "image_size": {"width": 40, "height": 80},
        "languages": ["en", "hi"],
        "regions": [{
            "text": "Welcome — नमस्ते",
            "confidence": 0.95,
            "bounding_box": {"x_min": 1, "y_min": 2, "x_max": 12, "y_max": 24},
        }],
    }


@pytest.mark.anyio
async def test_ocr_inference_failure_preserves_error_contract(client, image, mock_ocr):
    mock_ocr.read_lines.side_effect = RuntimeError("engine failure")
    upload = BytesIO()
    image.original.save(upload, format="PNG")

    response = await client.post(
        "/api/v1/analyze", files={"image": ("label.png", upload.getvalue())}, data={"mode": "ocr"}
    )

    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert body["service_result"]["service_name"] == "ocr"
    assert body["service_result"]["result"] is None
    assert body["service_result"]["warnings"][0]["code"] == "service_error"
    assert "engine failure" not in response.text
