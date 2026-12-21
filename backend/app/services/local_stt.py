"""Phase L28 — Pluggable Local Offline Speech-to-Text (STT) Provider (`whisper.cpp` / `faster-whisper`).

Auto-detects locally installed offline speech runtimes without downloading large models or
violating the >= 15 GB free-storage constraint. Never claims offline capability when no
local STT runtime is installed; always keeps browser Web Speech as transparent fallback.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_STT_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB bounded clip limit
STT_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class LocalSTTResult:
    transcript: str
    language: str
    provider: str
    is_offline: bool = True


def _find_whisper_cli() -> str | None:
    for name in ("whisper-cli", "whisper-cpp", "whisper"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _has_faster_whisper() -> bool:
    try:
        __import__("faster_whisper")
        return True
    except Exception:
        return False


def stt_runtime_status() -> dict[str, Any]:
    """Honest snapshot of local offline STT availability (never fabricates offline support)."""
    cli = _find_whisper_cli()
    model_path = os.environ.get("WHISPER_MODEL_PATH", "").strip()
    if cli and model_path and Path(model_path).is_file():
        return {
            "available": True,
            "provider": "whisper_cpp_cli",
            "is_offline_capable": True,
            "binary": cli,
            "model": Path(model_path).name,
            "languages": ["en", "hi", "ta"],
            "fallback": "browser_web_speech",
        }
    if _has_faster_whisper():
        return {
            "available": True,
            "provider": "faster_whisper",
            "is_offline_capable": True,
            "model": os.environ.get("FASTER_WHISPER_MODEL", "base"),
            "languages": ["en", "hi", "ta"],
            "fallback": "browser_web_speech",
        }
    return {
        "available": False,
        "provider": None,
        "is_offline_capable": False,
        "reason": "No local Whisper binary/model or faster-whisper package is installed; browser Web Speech remains active as online fallback.",
        "recommended_local_setup": "Install whisper.cpp (`brew install whisper-cpp`) + ggml-base.bin (~142 MB) and set WHISPER_MODEL_PATH.",
        "fallback": "browser_web_speech",
    }


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    language: str = "en",
    timeout_seconds: float = STT_TIMEOUT_SECONDS,
) -> LocalSTTResult:
    """Transcribe a short WAV/PCM audio clip strictly offline when a local STT backend is installed."""
    if not audio_bytes or len(audio_bytes) > MAX_STT_AUDIO_BYTES:
        raise ValueError("Audio clip must be non-empty and <= 5 MB.")
    status = stt_runtime_status()
    if not status["available"]:
        raise RuntimeError(status["reason"])

    lang_code = "hi" if language.startswith("hi") else "ta" if language.startswith("ta") else "en"

    if status["provider"] == "whisper_cpp_cli":
        model_path = os.environ["WHISPER_MODEL_PATH"]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            proc = subprocess.run(
                [status["binary"], "-m", model_path, "-l", lang_code, "-nt", "-f", tmp.name],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError("Local whisper.cpp transcription failed.")
            text = " ".join(line.strip() for line in proc.stdout.splitlines() if line.strip())
            return LocalSTTResult(transcript=text, language=lang_code, provider="whisper_cpp_cli", is_offline=True)

    # faster-whisper path
    from faster_whisper import WhisperModel  # type: ignore

    model_name = os.environ.get("FASTER_WHISPER_MODEL", "base")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        segments, _ = model.transcribe(tmp.name, language=lang_code, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
    return LocalSTTResult(transcript=text, language=lang_code, provider="faster_whisper", is_offline=True)
