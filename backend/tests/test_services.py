from io import BytesIO

import pytest
from PIL import Image

from backend.app.config import PreprocessingSettings
from backend.app.services import currency, detection, expiry, ocr
from backend.app.services.preprocessing import preprocess_image

SERVICES = [("ocr", ocr), ("currency", currency), ("expiry", expiry), ("detection", detection)]


@pytest.fixture
def image():
    upload = BytesIO()
    with Image.new("RGB", (40, 20)) as original:
        original.save(upload, format="PNG")
    return preprocess_image(upload, PreprocessingSettings(20, 20, 100, 45, 215))


@pytest.mark.parametrize(("service_name", "service"), SERVICES)
def test_service_response(service_name, service, image, mock_detector, mock_ocr):
    expected_result = {
        "detection": {"image_size": {"width": 40, "height": 20}, "count": 0, "objects": []},
        "ocr": {
            "image_size": {"width": 40, "height": 20}, "text": "", "regions": [], "languages": ["en", "hi"],
        },
        "expiry": {
            "recognized_text": "", "candidates": [], "classification": None, "normalized_date": None,
            "precision": None, "status": "not_found", "days_remaining": None,
            "reason": "no_readable_text", "calculation_assumption": None,
        },
    }.get(service_name)
    for response in (service.analyze(image), service.analyze(image, query="What is shown?")):
        payload = response.model_dump(mode="json")
        assert payload == {
            "service_name": service_name,
            "status": "ok" if expected_result is not None else "not_implemented",
            "result": expected_result,
            "confidence": None,
            "warnings": [warning.model_dump() for warning in image.quality.warnings],
            "spoken_response": response.spoken_response,
            "processing_time_ms": response.processing_time_ms,
        }
        if service_name == "detection":
            assert response.spoken_response == "No recognizable objects were detected."
        elif service_name == "ocr":
            assert response.spoken_response == "No readable text was detected. Try moving closer or improving the lighting."
        elif service_name == "expiry":
            assert "couldn't find" in response.spoken_response
        else:
            assert response.spoken_response.endswith("is not available yet.")
        assert response.processing_time_ms >= 0
    assert image.original.size == (40, 20)
    assert image.resized.size == (20, 10)


@pytest.mark.parametrize(("service_name", "service"), SERVICES)
def test_service_invalid_input(service_name, service, image):
    for response in (service.analyze(None), service.analyze(image, query=42)):
        assert response.service_name == service_name
        assert response.status == "error"
        assert response.result is response.confidence is None
        assert [warning.code for warning in response.warnings] == ["invalid_input"]
