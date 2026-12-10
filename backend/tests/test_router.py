import pytest
from PIL import Image

from backend.app.schemas import Clarification, ImageQuality
from backend.app.services.preprocessing import PreprocessedImage
from backend.app.services.router import SERVICE_REGISTRY, route_analysis


@pytest.fixture
def image():
    with Image.new("RGB", (16, 12)) as rgb:
        yield PreprocessedImage(
            original=rgb,
            resized=rgb,
            quality=ImageQuality(laplacian_variance=0, mean_brightness=0, warnings=[]),
        )


@pytest.mark.parametrize(
    ("mode", "service"), [("ocr", "ocr"), ("currency", "currency"), ("expiry", "expiry"), ("object", "detection")]
)
def test_explicit_modes(image, mode, service, mock_detector, mock_ocr):
    result = route_analysis(mode, image)

    assert result.service_name == service
    assert result.status == ("ok" if service in {"detection", "ocr", "expiry"} else "not_implemented")


@pytest.mark.parametrize(
    ("query", "service"),
    [
        ("READ this text!", "ocr"),
        ("What currency note is this?", "currency"),
        ("Identify this bank-note.", "currency"),
        ("Has this medicine expired?", "expiry"),
        ("Check the best-before date.", "expiry"),
        ("What is in front of me?", "detection"),
    ],
)
def test_auto_routing(image, query, service, mock_detector, mock_ocr):
    assert route_analysis("auto", image, query).service_name == service


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        (None, "missing_query"),
        ("  ...  ", "missing_query"),
        ("Can you help me?", "ambiguous_query"),
        ("Read this text and identify the currency", "conflicting_intents"),
    ],
)
def test_clarification(image, query, reason):
    result = route_analysis("auto", image, query)

    assert isinstance(result, Clarification)
    assert result.reason == reason
    assert "Please choose one task" in result.spoken_response


def test_explicit_mode_overrides_query_and_forwards_it(image, monkeypatch, mock_ocr):
    query = "What currency note is this?"
    original = SERVICE_REGISTRY["ocr"]

    def check_arguments(received_image, received_query):
        assert received_image is image
        assert received_query == query
        return original(received_image, received_query)

    monkeypatch.setitem(SERVICE_REGISTRY, "ocr", check_arguments)
    result = route_analysis("ocr", image, query)

    assert result.service_name == "ocr"
    assert result.status == "ok"
