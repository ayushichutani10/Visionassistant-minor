from io import BytesIO

from PIL import Image
import pytest

from backend.app.language import ROUTER_GUIDANCE, parse_accept_language
from backend.app.services.query_intents import plan_route
from backend.app.services.router import clarify_route


def _image_bytes(fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), (120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("lang,forbidden", [
    ("en", "currency"),
    ("hi", "मुद्रा"),
    ("ta", "பணத்தை"),
])
def test_router_guidance_never_advertises_disabled_currency(lang, forbidden):
    options = ROUTER_GUIDANCE[lang]["options"]
    assert forbidden not in options.lower()
    assert "unsupported_language" in ROUTER_GUIDANCE[lang]
    assert ROUTER_GUIDANCE[lang]["unsupported_language"].strip()

    for query in ("Help", "Tell me a joke", "Bonjour"):
        decision = plan_route("auto", query)
        clarification = clarify_route(decision, lang)
        assert forbidden not in clarification.spoken_response.lower()


@pytest.mark.parametrize("header,expected", [
    (None, "en"),
    ("", "en"),
    ("*", "en"),
    ("fr-FR,de;q=0.8", "en"),
    ("fr-FR,hi-IN;q=0.8,en;q=0.7", "hi"),
    ("en;q=0.5, ta-IN;q=0.9", "ta"),
    ("hi;q=0, ta;q=0.6", "ta"),
    ("hi;q=0, en;q=0", "en"),
    ("   ta_IN  ", "ta"),
    ("hit, tag", "en"),
    ("hi;q=invalid, ta;q=0.5", "ta"),
    ("hi;q=NaN, ta;q=0.4", "ta"),
    ("ta-SG;q=0.8, hi-IN;q=0.8", "ta"),
    ("en-US;q=0.9, hi-IN;q=0.9", "en"),
])
def test_parse_accept_language(header, expected):
    assert parse_accept_language(header) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("query,lang,expected_phrase", [
    ("What rupee note is this?", "en", "not available"),
    ("यह कितने रुपये का नोट है?", "hi", "अभी उपलब्ध नहीं है"),
    ("இந்த நோட்டு எத்தனை ரூபாய்?", "ta", "தற்போது கிடைக்கவில்லை"),
])
async def test_currency_intent_preserved_and_explains_unavailability(client, query, lang, expected_phrase):
    response = await client.post(
        "/api/v1/analyze",
        files={"image": ("note.png", _image_bytes(), "image/png")},
        data={"mode": "auto", "query": query},
    )
    assert response.status_code == 501
    body = response.json()
    assert body["routing"]["selected_service"] == "currency"
    assert body["routing"]["availability"] == "disabled"
    assert body["language"]["response"] == lang
    assert expected_phrase in body["spoken_response"]


@pytest.mark.anyio
@pytest.mark.parametrize("header,expected_phrase", [
    ("fr-FR,hi-IN;q=0.9,en;q=0.5", "तस्वीर"),
    ("en;q=0.4,ta-IN;q=0.8", "படத்தை"),
])
async def test_legacy_missing_image_uses_accept_language_fallback(client, header, expected_phrase):
    response = await client.post(
        "/api/v1/analyze",
        headers={"Accept-Language": header},
        data={"mode": "ocr"},
    )
    assert response.status_code == 422
    assert response.json()["status"] == "error"
    assert expected_phrase in response.json()["detail"]


@pytest.mark.anyio
@pytest.mark.parametrize("header,lang_expected_gif,lang_expected_empty", [
    ("en-US", "JPEG, PNG, and WEBP", "empty"),
    ("hi-IN", "JPEG, PNG या WebP", "खाली"),
    ("ta-IN", "JPEG, PNG அல்லது WebP", "காலியாக"),
])
async def test_legacy_upload_errors_are_accessible_and_localized(client, header, lang_expected_gif, lang_expected_empty):
    gif_resp = await client.post(
        "/api/v1/analyze",
        headers={"Accept-Language": header},
        files={"image": ("anim.gif", _image_bytes("GIF"), "image/gif")},
    )
    assert gif_resp.status_code == 415
    assert lang_expected_gif in gif_resp.json()["detail"]

    empty_resp = await client.post(
        "/api/v1/analyze",
        headers={"Accept-Language": header},
        files={"image": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 422
    assert lang_expected_empty in empty_resp.json()["detail"]
