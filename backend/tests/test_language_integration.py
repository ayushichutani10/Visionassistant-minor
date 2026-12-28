from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.app.coco_labels import COCO_LABELS
from backend.app.config import CurrencySettings, OCRSettings
from backend.app.language import inferred_language, normalize_language, normalize_ocr_languages
from backend.app.services import currency, ocr
from backend.app.services.currency_model import CLASSES, Prediction


@pytest.fixture
def upload():
    buffer = BytesIO()
    Image.new("RGB", (400, 200)).save(buffer, format="PNG")
    return {"image": ("label.png", buffer.getvalue())}


@pytest.mark.parametrize(("alias", "canonical"),
                         [("en-IN", "en"), ("HI", "hi"), (" ta_IN ", "ta"), ("ta", "ta")])
def test_language_codes(alias, canonical):
    assert normalize_language(alias) == canonical


def test_profile_and_fallback():
    assert normalize_ocr_languages("en-IN,ta,ta-IN,hi") == ("en", "ta", "hi")
    assert [inferred_language(x) for x in ("hinglish", "tanglish", "mixed", "unsupported", "unknown")] == [
        "hi", "ta", "en", "en", "en"
    ]
    with pytest.raises(ValueError):
        normalize_language("fr")
    with pytest.raises(ValueError):
        normalize_ocr_languages("en,,ta")


def test_coco_translations_cover_eighty_canonical_classes():
    assert len(COCO_LABELS) == 80
    assert {"person", "hair drier", "sports ball", "stop sign", "toothbrush"} <= COCO_LABELS.keys()
    for canonical, labels in COCO_LABELS.items():
        assert set(labels) == {"hi", "ta"}
        assert all(label.strip() and label != canonical for label in labels.values())
        assert any("\u0900" <= char <= "\u097f" for char in labels["hi"])
        assert any("\u0b80" <= char <= "\u0bff" for char in labels["ta"])


@pytest.mark.anyio
@pytest.mark.parametrize(("language", "translation"), [("hi-IN", "बाईं ओर दो कुर्सी"), ("ta", "இடப்புறத்தில் இரண்டு நாற்காலி")])
async def test_localized_objects_keep_canonical_ids(client, upload, mock_detector, language, translation):
    mock_detector.set_predictions([
        ((10, 10, 50, 70), 0.44, 1), ((15, 50, 40, 90), 0.41, 1),
    ])
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "object", "language": language})
    assert response.status_code == 200
    body = response.json()
    assert body["language"]["response"] == normalize_language(language)
    assert translation in body["spoken_response"]
    assert body["spoken_response"].startswith("वस्तुओं" if language == "hi-IN" else "பொருட்களின்")
    assert [row["label"] for row in body["service_result"]["result"]["objects"]] == ["chair", "chair"]
    assert body["quality"]["warnings"][0]["message"] != "The image is blurry. Please hold your camera steady."
    assert body["quality"]["warnings"] == body["service_result"]["warnings"]


@pytest.mark.anyio
async def test_empty_objects_and_english_default(client, upload, mock_detector):
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "object", "language": "ta"})
    assert response.json()["spoken_response"].startswith("அடையாளம்")
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "object"})
    assert response.json()["spoken_response"] == "No recognizable objects were detected."
    assert response.json()["language"]["response"] == "en"


@pytest.mark.anyio
async def test_explicit_response_priority_and_ocr_profile_cache(client, mock_ocr, upload):
    source = "Welcome — स्वागत — வணக்கம்\u200c"
    mock_ocr.read_lines.return_value = [(source, 0.93, (10, 10, 240, 50))]
    form = {"mode": "auto", "query": "தமிழ் எழுத்தைப் படி", "language": "hi-IN", "ocr_languages": "en, ta-IN, hi"}
    for _ in range(2):
        response = await client.post("/api/v1/analyze", files=upload, data=form)
        assert response.status_code == 200
        body = response.json()
        assert body["language"] == {
            "requested": "hi", "detected_query": "ta", "response": "hi", "ocr_languages": ["en", "ta", "hi"],
        }
        assert body["service_result"]["result"]["text"] == source
        assert body["service_result"]["result"]["regions"][0]["bounding_box"]["x_min"] == 10
        assert body["spoken_response"].startswith(source)
    assert mock_ocr.loader.call_count == 1
    assert mock_ocr.loader.call_args.args[0].languages == ("en", "ta", "hi")
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "auto", "query": "தமிழ் எழுத்தைப் படி"})
    assert response.json()["language"]["ocr_languages"] == ["ta"]
    assert response.json()["language"]["response"] == "ta"
    assert mock_ocr.loader.call_count == 2


@pytest.mark.anyio
async def test_missing_tamil_weights_are_localized(client, monkeypatch, tmp_path, upload):
    monkeypatch.setattr(ocr, "load_ocr_settings", lambda: OCRSettings(tmp_path, ("en", "hi"), 0.5))
    monkeypatch.setattr(ocr, "_reader", None)
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "ocr", "language": "ta", "ocr_languages": "ta"})
    assert response.status_code == 500
    assert response.json()["service_result"]["warnings"][0]["code"] == "ocr_weights_unavailable"
    assert "நிறுவப்படவில்லை" in response.json()["spoken_response"]
    assert str(tmp_path) not in response.text


@pytest.mark.anyio
@pytest.mark.parametrize(("text", "profile", "date", "phrase"), [
    ("समाप्ति तारीख: 31 दिसम्बर 2030", "hi", "2030-12-31", "दिसंबर"),
    ("காலாவதி\u200c தேதி: 31 டிசம்பர்\u200c 2030", "ta", "2030-12-31", "டிசம்பர்"),
    ("சிறந்த பயன்பாட்டு தேதி: டிசம்பர் 2030", "ta", "2030-12", "தரத்தைக்"),
    ("उपयोग की अंतिम तारीख: 31 दिसंबर 2030", "hi", "2030-12-31", "उपयोग की अंतिम"),
    ("பொதியிட்ட தேதி: 10 ஜனவரி 2030", "ta", None, "முழு லேபிளையும்"),
    ("உற்பத்தி தேதி: 10 ஜனவரி 2030", "ta", None, "முழு லேபிளையும்"),
])
async def test_localized_expiry_and_month_labels(client, mock_ocr, upload, text, profile, date, phrase):
    mock_ocr.read_lines.return_value = [(text, 0.98, (5, 5, 320, 40))]
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "expiry", "language": profile, "ocr_languages": profile})
    assert response.status_code == 200
    body = response.json()
    assert body["service_result"]["result"]["normalized_date"] == date
    assert body["service_result"]["result"]["recognized_text"] == text
    assert phrase in body["spoken_response"]
    if date is None:
        expected = "packaging" if text.startswith("பொதியிட்ட") else "manufacturing"
        assert body["service_result"]["result"]["candidates"][0]["classification"] == expected


@pytest.mark.anyio
@pytest.mark.parametrize("label", CLASSES)
async def test_tamil_currency_all_classes(client, monkeypatch, upload, label):
    monkeypatch.setattr(currency, "load_currency_settings", lambda: CurrencySettings(enabled=True))
    classifier = Mock()
    classifier.predict.return_value = Prediction(label, 0.98, 0.01, 5.0)
    monkeypatch.setattr(currency, "_classifier", lambda settings: classifier)
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "currency", "language": "ta-IN"})
    assert response.status_code == 200
    body = response.json()
    if label == "background":
        assert body["service_result"]["result"]["rejection_reason"] == "background"
        assert "தெரியவில்லை" in body["spoken_response"]
    elif label == "2000":
        assert body["service_result"]["result"]["recognition_status"] == "rejected"
        assert body["service_result"]["result"]["rejection_reason"] == "ambiguous"
        assert body["service_result"]["result"]["denomination"] is None
        assert "2000" not in body["spoken_response"]
    else:
        assert body["service_result"]["result"]["denomination"] == int(label)
        assert f"{label} ரூபாய்" in body["spoken_response"]


@pytest.mark.anyio
@pytest.mark.parametrize(("profile", "label", "confidence", "runner_up", "phrase"), [
    ("hi", "100", 0.7, 0.1, "पक्के तौर पर"),
    ("ta", "100", 0.5, 0.45, "தீர்மானிக்க முடியவில்லை"),
])
async def test_currency_rejections(client, monkeypatch, upload, profile, label, confidence, runner_up, phrase):
    monkeypatch.setattr(currency, "load_currency_settings",
                        lambda: CurrencySettings(enabled=True, confidence_threshold=0.4 if profile == "ta" else 0.9))
    classifier = Mock()
    classifier.predict.return_value = Prediction(label, confidence, runner_up, 5.0)
    monkeypatch.setattr(currency, "_classifier", lambda settings: classifier)
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "currency", "language": profile})
    assert response.json()["service_result"]["result"]["denomination"] is None
    assert phrase in response.json()["spoken_response"]


@pytest.mark.anyio
@pytest.mark.parametrize(("enabled", "status", "phrase"), [
    (False, 501, "अभी उपलब्ध नहीं है"), (True, 500, "अस्थायी रूप से उपलब्ध नहीं है"),
])
async def test_currency_unavailable_and_disabled_are_localized(client, monkeypatch, tmp_path, upload,
                                                               enabled, status, phrase):
    monkeypatch.setattr(currency, "load_currency_settings",
                        lambda: CurrencySettings(enabled=enabled, model_path=tmp_path / "missing.pth"))
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "currency", "language": "hi"})
    assert response.status_code == status
    assert phrase in response.json()["spoken_response"]


@pytest.mark.anyio
async def test_guidance_and_errors_are_localized(client, upload):
    response = await client.post("/api/v1/analyze", data={"query": "Help", "language": "ta-IN"})
    assert response.json()["spoken_response"].startswith("ஒரு பணியை")
    response = await client.post("/api/v1/analyze", data={"mode": "ocr", "language": "hi"})
    assert response.status_code == 422 and "तस्वीर" in response.json()["detail"]
    response = await client.post("/api/v1/analyze", data={"mode": "ocr", "language": "ta"},
                                 files={"image": ("bad.jpg", b"invalid")})
    assert response.status_code == 422 and "படிக்க முடியவில்லை" in response.json()["detail"]
    response = await client.post("/api/v1/analyze", files=upload, data={"mode": "ocr", "language": "fr"})
    assert response.status_code == 422 and "Unsupported response language" in response.json()["detail"]
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "ocr", "language": "hi", "ocr_languages": "eng,fr"})
    assert response.status_code == 422 and "अल्पविराम" in response.json()["detail"]
