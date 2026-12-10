from io import BytesIO
import unicodedata
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.app.config import CurrencySettings
from backend.app.services import currency
from backend.app.services.query_intents import plan_route
from backend.app.services.router import SERVICE_REGISTRY


@pytest.mark.parametrize(("command", "language", "intent", "service"), [
    ("Read the expiry date.", "en", "expiry_recognition", "expiry"),
    ("Read this sign.", "en", "text_recognition", "ocr"),
    ("Describe the scene.", "en", "scene_description", "detection"),
    ("What objects are in front of me?", "en", "object_detection", "detection"),
    ("क्या लिखा है?", "hi", "text_recognition", "ocr"),
    ("இந்தப் பொருளின் காலாவதி தேதி என்ன?", "ta", "expiry_recognition", "expiry"),
    ("Ye note kitne rupaye ka hai?", "hinglish", "currency_recognition", "currency"),
    ("Board ah read pannunga", "tanglish", "text_recognition", "ocr"),
    ("Read this text और मुद्रा पहचानो", "mixed", "ambiguous", None),
    ("Please tell me காலாவதி தேதி", "mixed", "expiry_recognition", "expiry"),
    ("Read Tamil text", "en", "text_recognition", "ocr"),
    ("今何が見えますか", "unsupported", "unsupported", None),
])
def test_query_plans(command, language, intent, service):
    plan = plan_route("auto", command)
    assert (plan.language, plan.intent, plan.selected_service) == (language, intent, service)


@pytest.mark.parametrize(("command", "reason", "service"), [
    (None, "missing_query", None),
    ("...।！", "missing_query", None),
    ("this one", "unclear_query", None),
    ("Pineapple and textbook", "unclear_query", None),
    ("Tell me a joke", "unsupported_request", None),
    ("Translate this text", "unsupported_request", None),
    ("What can you do?", "help", None),
    ("Don't read the text; identify the currency", "matched_intent", "currency"),
    ("Do not read the text or identify the currency", "negated_request", None),
    ("Don't read the text but identify the currency", "matched_intent", "currency"),
    ("लिखावट मत पढ़ो; मुद्रा पहचानो", "matched_intent", "currency"),
    ("உரையைப் படிக்க வேண்டாம்; நோட்டை அடையாளம் காண்", "matched_intent", "currency"),
    ("Text mat padho; note pehchano", "matched_intent", "currency"),
    ("Text read pannatha; note evlo", "matched_intent", "currency"),
    ("Check the expiry date and read this sign", "conflicting_intents", None),
    ("Check if it is not expired", "matched_intent", "expiry"),
])
def test_ambiguity_negation_and_boundaries(command, reason, service):
    plan = plan_route("auto", command)
    assert (plan.reason, plan.selected_service) == (reason, service)


def test_unicode_normalization_preserves_indic_marks():
    assert plan_route("auto", "  ＲＥＡＤ   this sign！！！ ").selected_service == "ocr"
    tamil = unicodedata.normalize("NFD", "இது எத்தனை ரூபாய்?")
    assert plan_route("auto", tamil).selected_service == "currency"
    assert plan_route("auto", "क्या लि\u200dखा है।").selected_service == "ocr"


def test_explicit_mode_overrides_language_and_negation():
    plan = plan_route("object", "மொழிபெயர்")
    assert (plan.intent, plan.reason, plan.selected_service, plan.language) == (
        "object_detection", "explicit_mode", "detection", "ta",
    )


@pytest.fixture
def upload():
    buffer = BytesIO()
    Image.new("RGB", (64, 48)).save(buffer, format="PNG")
    return {"image": ("camera.png", buffer.getvalue())}


@pytest.mark.anyio
@pytest.mark.parametrize(("query", "intent"), [
    ("உதவி", "help"), ("Please translate this sign", "unsupported"),
])
async def test_guidance_can_run_without_a_photo(client, monkeypatch, query, intent):
    services = Mock(side_effect=AssertionError("guidance must not execute models"))
    for service in SERVICE_REGISTRY:
        monkeypatch.setitem(SERVICE_REGISTRY, service, services)
    response = await client.post("/api/v1/analyze", data={"mode": "auto", "query": query})
    assert response.status_code == 200
    body = response.json()
    assert body["image"] is body["quality"] is body["processed_size"] is body["service_result"] is None
    assert body["status"] == "clarification_required" and body["routing"]["intent"] == intent
    assert body["clarification"]["spoken_response"] == body["spoken_response"]
    services.assert_not_called()


@pytest.mark.anyio
async def test_multilingual_api_preserves_existing_fields(client, upload, mock_ocr):
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "auto", "query": "इस पर क्या लिखा है?"})
    assert response.status_code == 200
    body = response.json()
    assert body["image"]["format"] == "PNG" and body["status"] == "ok"
    assert body["service_result"]["service_name"] == "ocr" and body["clarification"] is None
    assert body["routing"] == {
        "intent": "text_recognition", "selected_service": "ocr", "language": "hi",
        "reason": "matched_intent", "ambiguous": False, "availability": "enabled",
    }
    mock_ocr.read_lines.assert_called_once()


@pytest.mark.anyio
async def test_conflict_does_not_call_services(client, upload, monkeypatch):
    services = Mock(side_effect=AssertionError("conflicts must not execute models"))
    for service in SERVICE_REGISTRY:
        monkeypatch.setitem(SERVICE_REGISTRY, service, services)
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "auto", "query": "Text padho aur note pehchano"})
    assert response.status_code == 200
    assert response.json()["clarification"]["reason"] == "conflicting_intents"
    assert response.json()["routing"]["ambiguous"] is True
    services.assert_not_called()


@pytest.mark.anyio
async def test_scene_routes_to_detection_once(client, upload, mock_detector, mock_ocr):
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "auto", "query": "Describe the scene and identify objects"})
    assert response.status_code == 200
    assert response.json()["routing"]["intent"] == "scene_description"
    assert response.json()["routing"]["selected_service"] == "detection"
    mock_detector.model.predict.assert_called_once()
    mock_ocr.loader.assert_not_called()


@pytest.mark.anyio
async def test_currency_feature_flag_is_respected(client, upload, monkeypatch):
    monkeypatch.setattr(currency, "load_currency_settings", lambda: CurrencySettings())
    loader = Mock(side_effect=AssertionError("disabled currency must not load a model"))
    monkeypatch.setattr(currency, "_classifier", loader)
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "auto", "query": "இந்த நோட்டு எத்தனை ரூபாய்?"})
    assert response.status_code == 501
    body = response.json()
    assert body["routing"]["availability"] == "disabled"
    assert body["service_result"]["result"] is None
    loader.assert_not_called()


@pytest.mark.anyio
async def test_ocr_without_image_remains_a_validation_error(client):
    response = await client.post("/api/v1/analyze", data={"mode": "auto", "query": "Read this"})
    assert response.status_code == 422
    assert response.json() == {"status": "error", "detail": "image: Field required"}


@pytest.mark.anyio
async def test_service_failure_marks_selected_capability_unavailable(client, upload, monkeypatch):
    monkeypatch.setitem(SERVICE_REGISTRY, "ocr", Mock(side_effect=RuntimeError("offline")))
    response = await client.post("/api/v1/analyze", files=upload,
                                 data={"mode": "ocr", "query": "What objects are around me?"})
    assert response.status_code == 500
    assert response.json()["routing"]["reason"] == "explicit_mode"
    assert response.json()["routing"]["availability"] == "unavailable"
