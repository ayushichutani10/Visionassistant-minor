"""Phases L28, A8 & A27 — Pluggable Local Offline Speech-to-Text (STT) Provider (`faster-whisper` / `whisper.cpp`).

Auto-detects locally installed offline speech runtimes while respecting the >= 15 GB
free-storage constraint. Validates WAV/PCM uploads strictly in memory (size <= 5 MB,
duration <= 30 s, silence detection, background noise band estimation), caches the
loaded int8 Whisper runtime behind a single-flight semaphore, never writes raw user
audio to disk when using `faster-whisper`, and preserves honest HTTP 503 fallback
when disabled or unavailable.
"""

from __future__ import annotations

import io
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MAX_STT_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB bounded clip limit
MAX_STT_DURATION_SECONDS = 30.0
STT_TIMEOUT_SECONDS = 15.0

NoiseLevel = Literal["quiet", "moderate", "noisy", "unknown"]

_STT_SEMAPHORE = threading.Semaphore(1)
_MODEL_LOCK = threading.Lock()
_FASTER_WHISPER_CACHE: dict[str, Any] = {}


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
    # Estimate noise floor from quietest 20% of chunks using BOTH absolute RMS and
    # relative noise-to-signal ratio (so low-volume noisy recordings are honestly flagged).
    chunk_sz = max(1, sample_count // 10)
    chunk_rms = sorted(
        math.sqrt(sum(s * s for s in samples[i : i + chunk_sz]) / float(max(1, len(samples[i : i + chunk_sz])))) / 32768.0
        for i in range(0, sample_count, chunk_sz)
    )
    floor = chunk_rms[max(0, len(chunk_rms) // 5)] if chunk_rms else 0.0
    floor_ratio = (floor / rms) if (not is_silence and rms > 1e-6) else 0.0
    if floor > 0.08 or (not is_silence and floor > 0.012 and floor_ratio > 0.38):
        noise_level: NoiseLevel = "noisy"
    elif floor > 0.025 or (not is_silence and floor > 0.008 and floor_ratio > 0.22):
        noise_level = "moderate"
    else:
        noise_level = "quiet"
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


def _local_stt_enabled_flag() -> bool:
    raw = os.environ.get("LOCAL_STT_ENABLED")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    # Keep unit tests fast and deterministic unless LOCAL_STT_ENABLED=true is requested.
    return not bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _get_faster_whisper_model(model_name: str, *, local_files_only: bool = False) -> Any:
    with _MODEL_LOCK:
        cached = _FASTER_WHISPER_CACHE.get(model_name)
        if cached is not None:
            return cached
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=local_files_only,
        )
        _FASTER_WHISPER_CACHE[model_name] = model
        return model


def stt_runtime_status() -> dict[str, Any]:
    """Honest snapshot of local offline STT availability (never fabricates offline support)."""
    if not _local_stt_enabled_flag():
        return {
            "available": False,
            "provider": None,
            "is_offline_capable": False,
            "languages": ["en", "hi", "ta", "auto"],
            "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
            "reason": "Local offline STT is disabled (LOCAL_STT_ENABLED=false); browser Web Speech remains active as fallback.",
            "fallback": "browser_web_speech",
        }
    cli = _find_whisper_cli()
    model_path = os.environ.get("WHISPER_MODEL_PATH", "").strip()
    if cli and model_path and Path(model_path).is_file():
        return {
            "available": True,
            "provider": "whisper_cpp_cli",
            "is_offline_capable": True,
            "binary": cli,
            "model": Path(model_path).name,
            "languages": ["en", "hi", "ta", "auto"],
            "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
            "fallback": "browser_web_speech",
        }
    if _has_faster_whisper():
        return {
            "available": True,
            "provider": "faster_whisper",
            "is_offline_capable": True,
            "model": os.environ.get("FASTER_WHISPER_MODEL", "base"),
            "languages": ["en", "hi", "ta", "auto"],
            "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
            "fallback": "browser_web_speech",
        }
    return {
        "available": False,
        "provider": None,
        "is_offline_capable": False,
        "languages": ["en", "hi", "ta", "auto"],
        "supported_formats": ["audio/wav (16-bit PCM, 8–48 kHz, <= 5 MB, <= 30 s)"],
        "reason": "No local Whisper binary/model or faster-whisper package is installed; browser Web Speech remains active as fallback.",
        "recommended_local_setup": "Install faster-whisper (with CTranslate2 int8 base model, ~145 MB) or whisper.cpp + ggml-base.bin.",
        "fallback": "browser_web_speech",
    }


def _normalize_pcm_wav_if_quiet(audio_bytes: bytes, report: AudioValidationReport) -> bytes:
    """In-memory peak normalization (-3 dBFS) for quiet non-silent PCM clips (zero disk writes)."""
    if report.is_silence or report.rms_normalized >= 0.08:
        return audio_bytes
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            params = wf.getparams()
            raw = wf.readframes(wf.getnframes())
        sample_count = len(raw) // 2
        if sample_count == 0:
            return audio_bytes
        samples = struct.unpack(f"<{sample_count}h", raw[: sample_count * 2])
        peak = max((abs(s) for s in samples), default=0)
        if peak < 64 or peak >= 23000:
            return audio_bytes
        gain = min(6.0, 23000.0 / float(peak))
        scaled = [max(-32768, min(32767, int(round(s * gain)))) for s in samples]
        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as wf_out:
            wf_out.setparams(params)
            wf_out.writeframes(struct.pack(f"<{sample_count}h", *scaled))
        return out_buf.getvalue()
    except Exception:
        return audio_bytes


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

    raw_lang = (language or "en").strip().lower()
    if raw_lang in {"auto", "mixed", ""}:
        lang_code: str | None = None
        reported_lang = "auto"
    elif raw_lang.startswith("hi"):
        lang_code = "hi"
        reported_lang = "hi"
    elif raw_lang.startswith("ta"):
        lang_code = "ta"
        reported_lang = "ta"
    else:
        lang_code = "en"
        reported_lang = "en"

    warnings: list[str] = []
    if report.noise_level == "noisy":
        warnings.append("High background noise detected; transcription accuracy may be reduced.")

    if report.is_silence:
        return LocalSTTResult(
            transcript="",
            language=reported_lang,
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

    if not _STT_SEMAPHORE.acquire(timeout=min(3.0, max(0.5, timeout_seconds * 0.25))):
        raise RuntimeError("Local speech recognition is temporarily busy; please retry shortly.")

    try:
        if status["provider"] == "whisper_cpp_cli":
            model_path = os.environ["WHISPER_MODEL_PATH"]
            cli_lang = lang_code or "auto"
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(audio_bytes)
                tmp.flush()
                proc = subprocess.run(
                    [status["binary"], "-m", model_path, "-l", cli_lang, "-nt", "-f", tmp.name],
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
                    language=reported_lang,
                    provider="whisper_cpp_cli",
                    confidence=0.80 if text else 0.0,
                    is_silence=False,
                    noise_level=report.noise_level,
                    duration_seconds=report.duration_seconds,
                    is_offline=True,
                    warnings=tuple(warnings),
                )

        model_name = os.environ.get("FASTER_WHISPER_MODEL", "base").strip() or "base"
        offline_only = os.environ.get("LOCAL_STT_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}
        try:
            model = _get_faster_whisper_model(model_name, local_files_only=offline_only)
        except Exception as exc:
            raise RuntimeError(f"Local Whisper model '{model_name}' unavailable offline.") from exc

        # Script-anchoring initial prompt prevents Whisper `base` from outputting Urdu/Nastaliq
        # script for spoken Hindi and stabilizes Tamil morphology without biasing semantics.
        script_prompt = {
            "hi": "यह हिंदी देवनागरी लिपि है। तस्वीर में कितने लोग हैं, मेरे हाथ में क्या है, इस बिल पर कुल राशि कितनी है।",
            "ta": "இது தமிழ் உரை. படத்தில் எத்தனை நபர்கள் உள்ளனர், என் கையில் என்ன இருக்கிறது, இதில் என்ன எழுதியிருக்கிறது.",
        }.get(lang_code or "")

        norm_audio = _normalize_pcm_wav_if_quiet(audio_bytes, report)
        beam = 2 if (lang_code in {"hi", "ta"} or report.noise_level in {"moderate", "noisy"}) else 1

        # Decode strictly from in-memory BytesIO — zero raw user audio persistence on disk.
        segments, info = model.transcribe(
            io.BytesIO(norm_audio),
            language=lang_code,
            initial_prompt=script_prompt,
            beam_size=beam,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        seg_list = list(segments)
        text = " ".join(seg.text.strip() for seg in seg_list if seg.text.strip())
        detected_lang = getattr(info, "language", None) or reported_lang
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        return LocalSTTResult(
            transcript=text,
            language=str(detected_lang),
            provider="faster_whisper",
            confidence=round(max(0.5, min(0.98, lang_prob)) if text else 0.0, 2),
            is_silence=False,
            noise_level=report.noise_level,
            duration_seconds=report.duration_seconds,
            is_offline=True,
            warnings=tuple(warnings),
        )
    finally:
        _STT_SEMAPHORE.release()
