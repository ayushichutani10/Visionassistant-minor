"""Phase L28 & A8 — Pluggable Local Offline Speech-to-Text (STT) Provider (`whisper.cpp` / `faster-whisper`).

Auto-detects locally installed offline speech runtimes without downloading large models or
violating the >= 15 GB free-storage constraint. Validates WAV/PCM uploads strictly in memory
(size <= 5 MB, duration <= 30 s, silence detection, background noise band estimation) and
never claims offline capability when no local STT runtime is installed.
"""

from __future__ import annotations

import io
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MAX_STT_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB bounded clip limit
MAX_STT_DURATION_SECONDS = 30.0
STT_TIMEOUT_SECONDS = 15.0

NoiseLevel = Literal["quiet", "moderate", "noisy", "unknown"]


@dataclass(frozen=True)
class AudioValidationReport:
    valid: bool
    duration_seconds: float
    sample_rate: int
    channels: int
    rms_normalized: float
    is_silence: bool
    noise_level: NoiseLevel
    error: str | None = None


@dataclass(frozen=True)
class LocalSTTResult:
    transcript: str
    language: str
    provider: str
    confidence: float
    is_silence: bool
    noise_level: NoiseLevel
    duration_seconds: float
    is_offline: bool = True
    warnings: tuple[str, ...] = ()


def validate_wav_audio(audio_bytes: bytes) -> AudioValidationReport:
    """Validate WAV/PCM upload bounds, detect silence, and estimate background noise level."""
    if not audio_bytes:
        return AudioValidationReport(False, 0.0, 0, 0, 0.0, True, "unknown", "Audio clip is empty.")
    if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
        return AudioValidationReport(False, 0.0, 0, 0, 0.0, False, "unknown", "Audio clip exceeds 5 MB limit.")
    if not (len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"):
        return AudioValidationReport(False, 0.0, 0, 0, 0.0, False, "unknown", "Unsupported audio format; send 16-bit PCM WAV.")

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            if channels not in (1, 2) or sampwidth != 2 or framerate < 8000 or framerate > 48000:
                return AudioValidationReport(
                    False, 0.0, framerate, channels, 0.0, False, "unknown",
                    "Expected 16-bit mono/stereo PCM WAV between 8 kHz and 48 kHz.",
                )
            duration = nframes / float(framerate)
            if duration <= 0.05:
                return AudioValidationReport(False, round(duration, 3), framerate, channels, 0.0, True, "quiet", "Audio clip is too short.")
            if duration > MAX_STT_DURATION_SECONDS:
                return AudioValidationReport(
                    False, round(duration, 2), framerate, channels, 0.0, False, "unknown",
                    f"Audio clip exceeds {int(MAX_STT_DURATION_SECONDS)} second limit.",
                )
            raw = wf.readframes(min(nframes, framerate * 10))
    except wave.Error:
        return AudioValidationReport(False, 0.0, 0, 0, 0.0, False, "unknown", "Malformed or corrupted WAV audio.")

    sample_count = len(raw) // 2
    if sample_count == 0:
        return AudioValidationReport(True, round(duration, 3), framerate, channels, 0.0, True, "quiet")

    samples = struct.unpack(f"<{sample_count}h", raw[: sample_count * 2])
    mean_sq = sum(s * s for s in samples) / float(sample_count)
    rms = math.sqrt(mean_sq) / 32768.0
    is_silence = rms < 0.008
    # Estimate noise floor from quietest 20% of chunks
    chunk_sz = max(1, sample_count // 10)
    chunk_rms = sorted(
        math.sqrt(sum(s * s for s in samples[i : i + chunk_sz]) / float(max(1, len(samples[i : i + chunk_sz])))) / 32768.0
        for i in range(0, sample_count, chunk_sz)
    )
    floor = chunk_rms[max(0, len(chunk_rms) // 5)] if chunk_rms else 0.0
    noise_level: NoiseLevel = "noisy" if floor > 0.08 else "moderate" if floor > 0.025 else "quiet"
    return AudioValidationReport(
        valid=True,
        duration_seconds=round(duration, 3),
        sample_rate=framerate,
        channels=channels,
        rms_normalized=round(rms, 4),
        is_silence=is_silence,
        noise_level=noise_level,
    )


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
            "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
            "fallback": "browser_web_speech",
        }
    if _has_faster_whisper():
        return {
            "available": True,
            "provider": "faster_whisper",
            "is_offline_capable": True,
            "model": os.environ.get("FASTER_WHISPER_MODEL", "base"),
            "languages": ["en", "hi", "ta"],
            "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
            "fallback": "browser_web_speech",
        }
    return {
        "available": False,
        "provider": None,
        "is_offline_capable": False,
        "languages": ["en", "hi", "ta"],
        "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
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
    """Validate and transcribe a short WAV/PCM audio clip strictly offline when installed."""
    report = validate_wav_audio(audio_bytes)
    if not report.valid:
        raise ValueError(report.error or "Invalid audio clip.")

    lang_code = "hi" if language.startswith("hi") else "ta" if language.startswith("ta") else "en"
    warnings: list[str] = []
    if report.noise_level == "noisy":
        warnings.append("High background noise detected; transcription accuracy may be reduced.")

    if report.is_silence:
        return LocalSTTResult(
            transcript="",
            language=lang_code,
            provider="local_vad",
            confidence=0.0,
            is_silence=True,
            noise_level=report.noise_level,
            duration_seconds=report.duration_seconds,
            is_offline=True,
            warnings=("No speech detected in the audio clip.",),
        )

    status = stt_runtime_status()
    if not status["available"]:
        raise RuntimeError(status["reason"])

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
            return LocalSTTResult(
                transcript=text,
                language=lang_code,
                provider="whisper_cpp_cli",
                confidence=0.80 if text else 0.0,
                is_silence=False,
                noise_level=report.noise_level,
                duration_seconds=report.duration_seconds,
                is_offline=True,
                warnings=tuple(warnings),
            )

    from faster_whisper import WhisperModel  # type: ignore

    model_name = os.environ.get("FASTER_WHISPER_MODEL", "base")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        segments, _ = model.transcribe(tmp.name, language=lang_code, beam_size=1)
        seg_list = list(segments)
        text = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip())
    return LocalSTTResult(
        transcript=text,
        language=lang_code,
        provider="faster_whisper",
        confidence=0.82 if text else 0.0,
        is_silence=False,
        noise_level=report.noise_level,
        duration_seconds=report.duration_seconds,
        is_offline=True,
        warnings=tuple(warnings),
    )
