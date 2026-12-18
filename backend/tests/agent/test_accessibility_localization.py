from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image
import pytest

from backend.app.agent.config import AgentSettings
from backend.app.agent.execution_models import OCRObservation, StepExecution
from backend.app.agent.responses import Evidence, compose
from backend.app.main import create_app
from backend.app.schemas import ImageDimensions, ImageQuality, OCRResult

pytestmark = pytest.mark.anyio
ON = AgentSettings(enabled=True)


def _image_bytes(fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), (120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
async def api():
    app = create_app(ON)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test/api/v1/agent/") as client:
            yield client


@pytest.fixture
async def session(api):
    resp = await api.post("sessions")
    assert resp.status_code == 201
    return resp.json()


def _auth(session):
    return {"Authorization": f"Bearer {session['token']}"}


def _fields(session, query="Read this sign", revision=0, language=None):
    data = {
        "session_id": session["session_id"],
        "request_id": str(uuid4()),
        "expected_revision": str(revision),
        "query": query,
    }
    if language is not None:
        data["language"] = language
    return data


@pytest.mark.parametrize("lang,currency_phrase,forbidden", [
    ("en", "not available", "identify currency"),
    ("hi", "अभी उपलब्ध नहीं है", "मुद्रा पहचान सकता"),
    ("ta", "தற்போது கிடைக்கவில்லை", "பணத்தை அடையாளம் காணவும்"),
])
def test_agent_compose_unsupported_and_currency_guidance(lang, currency_phrase, forbidden):
    currency_resp = compose(lang, "unsupported", goal="recognize_currency")
    assert currency_resp.status == "unsupported"
    assert len(currency_resp.speech_segments) == 2
    assert all(seg.kind == "guidance" and seg.language == lang for seg in currency_resp.speech_segments)
    assert currency_phrase in currency_resp.speech_segments[0].text
    assert forbidden not in currency_resp.speech_segments[1].text.lower()

    other_resp = compose(lang, "unsupported", goal="unsupported_request")
    assert other_resp.status == "unsupported"
    assert len(other_resp.speech_segments) == 2
    assert all(seg.kind == "guidance" and seg.language == lang for seg in other_resp.speech_segments)
    assert forbidden not in other_resp.response_text.lower()


@pytest.mark.parametrize("lang,busy_phrase,weights_phrase", [
    ("en", "service is busy", "language data is not installed"),
    ("hi", "व्यस्त", "उपलब्ध नहीं है"),
    ("ta", "பிஸியாக", "நிறுவப்படவில்லை"),
])
def test_agent_compose_overload_and_ocr_weights_messages(lang, busy_phrase, weights_phrase):
    busy = compose(lang, "unavailable", error="execution_busy")
    assert busy.status == "unavailable"
    assert busy_phrase in busy.response_text
    assert "feature is" not in busy.response_text.lower()

    weights = compose(lang, "unavailable", error="ocr_weights_unavailable")
    assert weights.status == "unavailable"
    assert weights_phrase in weights.response_text


def test_agent_compose_preserves_verbatim_ocr_source_segment():
    raw_text = "Batch #42 — नमस्ते — வணக்கம்"
    step = StepExecution(
        step_id="s1",
        tool="read_text",
        status="ok",
        processing_time_ms=1.0,
        observation=OCRObservation(
            data=OCRResult(
                text=raw_text,
                regions=[],
                image_size=ImageDimensions(width=64, height=64),
                languages=["en", "hi", "ta"],
            ),
            quality=ImageQuality(laplacian_variance=150.0, mean_brightness=120.0, warnings=[]),
        ),
    )
    resp = compose("hi", "completed", goal="read_text", evidence=(Evidence(step=step, assessment="observed"),))
    assert resp.speech_segments[-1].kind == "source"
    assert resp.speech_segments[-1].language is None
    assert resp.speech_segments[-1].text == raw_text


@pytest.mark.parametrize("header,expected_lang,phrase", [
    ("fr-FR,hi-IN;q=0.8,en;q=0.5", "hi", "सत्र"),
    ("hi;q=0, ta-IN;q=0.7", "ta", "அமர்வை"),
    ("hit, tag", "en", "session"),
])
async def test_agent_accept_language_negotiation_on_errors(api, header, expected_lang, phrase):
    resp = await api.post("followup", headers={"Accept-Language": header})
    assert resp.status_code == 401
    body = resp.json()
    assert body["language"] == expected_lang
    assert phrase in body["message"].lower() or phrase in body["message"]


@pytest.mark.parametrize("header,expected_lang", [
    ("en-IN", "en"),
    ("hi-IN", "hi"),
    ("ta-IN", "ta"),
])
async def test_agent_missing_image_and_upload_errors_are_clear_and_localized(api, session, header, expected_lang):
    headers = _auth(session) | {"Accept-Language": header}

    # Missing image on multipart analyze -> 422 missing_image
    missing = await api.post(
        "analyze",
        headers=headers,
        files=[(k, (None, v)) for k, v in _fields(session).items()],
    )
    assert missing.status_code == 422
    assert missing.json()["code"] == "missing_image"
    assert missing.json()["language"] == expected_lang

    # Empty image -> 422 empty_image
    empty = await api.post(
        "analyze",
        headers=headers,
        data=_fields(session),
        files={"image": ("empty.png", b"", "image/png")},
    )
    assert empty.status_code == 422
    assert empty.json()["code"] == "empty_image"
    assert empty.json()["language"] == expected_lang

    # Unsupported image format (GIF) -> 415 unsupported_image
    gif = await api.post(
        "analyze",
        headers=headers,
        data=_fields(session),
        files={"image": ("anim.gif", _image_bytes("GIF"), "image/gif")},
    )
    assert gif.status_code == 415
    assert gif.json()["code"] == "unsupported_image"
    assert gif.json()["language"] == expected_lang

    # Wrong Content-Type -> 415 media_type (not generic invalid_request copy)
    wrong_ct = await api.post("analyze", headers=headers, json=_fields(session))
    assert wrong_ct.status_code == 415
    assert wrong_ct.json()["code"] == "media_type"
    assert wrong_ct.json()["language"] == expected_lang
    assert "JPEG" in wrong_ct.json()["message"]
