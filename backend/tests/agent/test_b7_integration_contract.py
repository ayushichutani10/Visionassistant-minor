"""B7 backend-owned integration contract verification tests."""

from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image
import pytest

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app

pytestmark = pytest.mark.anyio


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), (110, 130, 150)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("origin,expected_status", [
    ("http://localhost:5173", 200),
    ("http://127.0.0.1:5500", 200),
    ("http://localhost:3000", 200),
    ("https://evil.example", 400),
])
async def test_b7_cors_preflight_allows_accept_language_and_agent_headers(origin, expected_status):
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.options(
                "/api/v1/agent/analyze",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "accept-language,authorization,content-type,x-expected-revision",
                },
            )
            assert resp.status_code == expected_status
            assert "access-control-allow-credentials" not in resp.headers
            if expected_status == 200:
                allowed = resp.headers.get("access-control-allow-headers", "").lower()
                for header in ("accept-language", "authorization", "content-type", "x-expected-revision"):
                    assert header in allowed


async def test_b7_full_agent_lifecycle_idempotency_conflict_clear_delete(mock_ocr, mock_detector):
    mock_ocr.read_lines.return_value = [("EXP 31 Dec 2030", 0.96, (4, 4, 56, 20))]
    app = create_app(AgentSettings(enabled=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. Health & readiness & capabilities
            assert (await client.get("/health")).status_code == 200
            ready = await client.get("/health/ready")
            assert ready.status_code == 200 and ready.json()["agent_enabled"] is True

            caps = (await client.get("/api/v1/agent/capabilities")).json()
            assert caps["enabled"] is True
            assert caps["currency"] is False
            assert caps["cloud_planning"] is False
            assert caps["languages"] == ["en", "hi", "ta"]
            assert isinstance(caps["detector_warmed"], bool)
            assert caps["max_upload_bytes"] > 0

            # 2. Session creation
            created = await client.post("/api/v1/agent/sessions")
            assert created.status_code == 201
            session = created.json()
            assert session["revision"] == 0
            auth = {"Authorization": f"Bearer {session['token']}", "Accept-Language": "en-IN"}

            # 3. Initial image analysis
            req_id = str(uuid4())
            payload = _png_bytes()
            analyze = await client.post(
                "/api/v1/agent/analyze",
                headers=auth,
                data={
                    "session_id": session["session_id"],
                    "request_id": req_id,
                    "expected_revision": "0",
                    "query": "Read this label",
                    "language": "en",
                },
                files={"image": ("label.png", payload, "image/png")},
            )
            assert analyze.status_code == 200
            body = analyze.json()
            assert body["revision"] == 1
            assert body["status"] == "completed"
            assert body["request_id"] == req_id
            assert any(seg["kind"] == "source" and seg["language"] is None for seg in body["speech_segments"])

            # 4. Idempotent retry with same request_id + expected_revision=0
            replay = await client.post(
                "/api/v1/agent/analyze",
                headers=auth,
                data={
                    "session_id": session["session_id"],
                    "request_id": req_id,
                    "expected_revision": "0",
                    "query": "Read this label",
                    "language": "en",
                },
                files={"image": ("label.png", payload, "image/png")},
            )
            assert replay.status_code == 200
            assert replay.json()["revision"] == 1
            assert replay.json()["response_text"] == body["response_text"]

            # 5. Stale revision returns 409 with current server revision
            stale = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 0,
                    "query": "When does it expire?",
                },
            )
            assert stale.status_code == 409
            assert stale.json()["revision"] == 1

            # 6. Conversational follow-up using current revision=1
            followup = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 1,
                    "query": "When does it expire?",
                },
            )
            assert followup.status_code == 200
            assert followup.json()["revision"] == 2
            assert followup.json()["status"] == "completed"
            assert "2030" in followup.json()["response_text"]

            # 7. Disabled currency request returns unsupported without currency advertising
            currency_turn = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 2,
                    "query": "How many rupees is this note?",
                    "language": "hi",
                },
            )
            assert currency_turn.status_code == 200
            assert currency_turn.json()["status"] == "unsupported"
            assert currency_turn.json()["revision"] == 3
            assert "अभी उपलब्ध नहीं है" in currency_turn.json()["response_text"]

            # 8. Clear context & Delete session with X-Expected-Revision
            cleared = await client.post(
                f"/api/v1/agent/sessions/{session['session_id']}/clear",
                headers=auth | {"X-Expected-Revision": "3"},
            )
            assert cleared.status_code == 200 and cleared.json()["revision"] == 4

            deleted = await client.delete(
                f"/api/v1/agent/sessions/{session['session_id']}",
                headers=auth | {"X-Expected-Revision": "4"},
            )
            assert deleted.status_code == 204

            # 9. Post-delete returns 401 with WWW-Authenticate
            after = await client.post(
                "/api/v1/agent/followup",
                headers=auth,
                json={
                    "session_id": session["session_id"],
                    "request_id": str(uuid4()),
                    "expected_revision": 4,
                    "query": "Read this",
                },
            )
            assert after.status_code == 401
            assert after.headers.get("www-authenticate") == "Bearer"


async def test_b7_legacy_fallback_remains_available_when_agent_disabled(mock_ocr):
    mock_ocr.read_lines.return_value = [("Hello", 0.95, (2, 2, 40, 20))]
    app = create_app(AgentSettings(enabled=False))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            caps = await client.get("/api/v1/agent/capabilities")
            assert caps.status_code == 200 and caps.json()["enabled"] is False
            assert (await client.post("/api/v1/agent/sessions")).status_code == 503

            legacy = await client.post(
                "/api/v1/analyze",
                files={"image": ("test.png", _png_bytes(), "image/png")},
                data={"mode": "ocr", "language": "en"},
            )
            assert legacy.status_code == 200
            assert legacy.json()["status"] == "ok"
            assert legacy.json()["service_result"]["result"]["text"] == "Hello"
