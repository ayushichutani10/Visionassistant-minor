"""Phases A27 & A32 — Offline Speech Recognition, Reliability, Concurrency, Security & Failure-Injection Tests."""

from __future__ import annotations

import asyncio
import io
import math
import os
import struct
import wave
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from backend.app.agent.config import AgentSettings
from backend.app.main import create_app
from backend.app.services.continuous_vision import ContinuousVisionManager, MAX_OBSERVE_SESSIONS
from backend.app.services.local_stt import (
    MAX_STT_AUDIO_BYTES,
    stt_runtime_status,
    transcribe_audio_bytes,
    validate_wav_audio,
)
from backend.tests.agent.test_graph import native  # noqa: F401


def _make_wav(duration_s: float = 0.4, amplitude: int = 0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(sample_rate * duration_s)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amplitude == 0:
            wf.writeframes(b"\x00\x00" * n)
        else:
            samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n)]
            wf.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


def _make_jpg(rgb: tuple[int, int, int] = (140, 150, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ── Phase A27: Offline STT Validation, In-Memory Privacy & 503 Fallback ──────


def test_a27_stt_disabled_env_forces_clean_unavailable():
    with patch.dict(os.environ, {"LOCAL_STT_ENABLED": "false"}, clear=False):
        st = stt_runtime_status()
        assert st["available"] is False
        assert st["fallback"] == "browser_web_speech"
        with pytest.raises(RuntimeError, match="disabled|unavailable"):
            transcribe_audio_bytes(_make_wav(0.4, 5000), language="en")


def test_a27_stt_in_memory_bytesio_and_script_prompt_and_noise_warning():
    seen_calls: list[dict] = []

    class _FakeWhisper:
        def transcribe(self, audio_source, **kwargs):
            # Must receive in-memory BytesIO (zero raw user audio written to disk!).
            assert isinstance(audio_source, io.BytesIO)
            seen_calls.append(kwargs)
            seg = SimpleNamespace(text="मेरे हाथ में क्या है?")
            info = SimpleNamespace(language="hi", language_probability=0.95)
            return [seg], info

    noisy_wav = _make_wav(0.4, amplitude=14000)
    with (
        patch.dict(os.environ, {"LOCAL_STT_ENABLED": "true"}, clear=False),
        patch("backend.app.services.local_stt._has_faster_whisper", return_value=True),
        patch("backend.app.services.local_stt._find_whisper_cli", return_value=None),
        patch("backend.app.services.local_stt._get_faster_whisper_model", return_value=_FakeWhisper()),
    ):
        res = transcribe_audio_bytes(noisy_wav, language="hi")
        assert res.transcript == "मेरे हाथ में क्या है?"
        assert res.language == "hi"
        assert res.is_offline is True
        assert res.provider == "faster_whisper"
        assert res.noise_level == "noisy"
        assert any("noise" in w.lower() for w in res.warnings)
        assert seen_calls[0]["language"] == "hi"
        assert "देवनागरी" in (seen_calls[0].get("initial_prompt") or "")

        # Mixed/auto mode passes language=None for Whisper auto-detection.
        res_auto = transcribe_audio_bytes(_make_wav(0.4, 3000), language="auto")
        assert res_auto.is_offline is True
        assert seen_calls[1]["language"] is None


def test_a27_wav_bounds_reject_oversized_and_too_long():
    assert validate_wav_audio(b"0" * (MAX_STT_AUDIO_BYTES + 1)).valid is False
    # 31-second 8kHz mono WAV (still < 5 MB, but > 30 s duration limit!)
    too_long = _make_wav(duration_s=31.0, amplitude=0, sample_rate=8000)
    rep = validate_wav_audio(too_long)
    assert rep.valid is False
    assert "30 second" in (rep.error or "")


# ── Phase A32: Reliability, Isolation, Concurrency, Bounded State & Failure Injection ─


def test_a32_continuous_vision_manager_enforces_session_cap_and_cleanup():
    mgr = ContinuousVisionManager()
    img = Image.new("RGB", (160, 120), (120, 120, 120))
    for i in range(MAX_OBSERVE_SESSIONS + 12):
        mgr.check_frame_admission(f"sess-{i}", img, client_timestamp_ms=1000 + i)
    assert len(mgr._sessions) <= MAX_OBSERVE_SESSIONS
    last_id = f"sess-{MAX_OBSERVE_SESSIONS + 11}"
    mgr.clear_session(last_id)
    assert last_id not in mgr._sessions


def test_a32_http_session_isolation_concurrency_malformed_media_and_degradation(native):
    jpg_ok = _make_jpg((135, 145, 155))
    wav_speech = _make_wav(0.4, 5000)

    async def _run():
        app = create_app(AgentSettings(enabled=True))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                # Create two independent sessions
                s_a = (await client.post("/api/v1/agent/sessions")).json()
                s_b = (await client.post("/api/v1/agent/sessions")).json()
                auth_a = {"Authorization": f"Bearer {s_a['token']}"}
                auth_b = {"Authorization": f"Bearer {s_b['token']}"}

                # 1. Cross-session isolation: User A cannot delete User B's session
                r_cross = await client.delete(f"/api/v1/agent/sessions/{s_b['session_id']}", headers=auth_a)
                assert r_cross.status_code in {401, 403, 404}

                # 2. Malformed/corrupt media across guidance & observe returns 415/422, NEVER 500
                for endpoint in ("/api/v1/companion/guidance", "/api/v1/companion/observe"):
                    r_bad_mime = await client.post(endpoint, content=b"<svg></svg>", headers={**auth_a, "Content-Type": "image/svg+xml"})
                    assert r_bad_mime.status_code in {415, 422}
                    r_corrupt = await client.post(endpoint, content=b"\xff\xd8\xffcorrupt_jpeg", headers={**auth_a, "Content-Type": "image/jpeg"})
                    assert r_corrupt.status_code in {400, 422}

                # 3. Controlled concurrent burst (12 concurrent requests across both sessions)
                tasks = [
                    client.post(
                        "/api/v1/companion/guidance",
                        content=jpg_ok,
                        headers={**(auth_a if i % 2 == 0 else auth_b), "Content-Type": "image/jpeg"},
                    )
                    for i in range(6)
                ] + [
                    client.post(
                        "/api/v1/companion/observe",
                        content=jpg_ok,
                        headers={**(auth_a if i % 2 == 0 else auth_b), "Content-Type": "image/jpeg", "X-Frame-Timestamp-Ms": str(5000 + i * 100)},
                    )
                    for i in range(6)
                ]
                results = await asyncio.gather(*tasks)
                # Bounded concurrency admission control returns 200 OK or clean 429 overload (never 500).
                assert all(r.status_code in {200, 429} for r in results)
                assert sum(1 for r in results if r.status_code == 200) >= 6

                # 4. Graceful degradation when LOCAL_STT_ENABLED=false -> structured 503 (never 500)
                with patch.dict(os.environ, {"LOCAL_STT_ENABLED": "false"}, clear=False):
                    r_stt_off = await client.post(
                        "/api/v1/companion/stt/transcribe",
                        content=wav_speech,
                        headers={**auth_a, "Content-Type": "audio/wav"},
                    )
                    assert r_stt_off.status_code == 503
                    body_503 = r_stt_off.json()
                    assert body_503.get("code") == "local_stt_unavailable" or (body_503.get("error") or {}).get("code") == "local_stt_unavailable"

                # 5. Session revocation immediately invalidates companion access
                r_del_a = await client.delete(
                    f"/api/v1/agent/sessions/{s_a['session_id']}",
                    headers={**auth_a, "X-Expected-Revision": str(s_a["revision"])},
                )
                assert r_del_a.status_code == 204
                r_after = await client.post("/api/v1/companion/guidance", content=jpg_ok, headers={**auth_a, "Content-Type": "image/jpeg"})
                assert r_after.status_code == 401

                await client.delete(
                    f"/api/v1/agent/sessions/{s_b['session_id']}",
                    headers={**auth_b, "X-Expected-Revision": str(s_b["revision"])},
                )

    asyncio.run(_run())
