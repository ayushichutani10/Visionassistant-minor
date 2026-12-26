#!/usr/bin/env python3
"""Phase A38 — Physical Microphone & Local WAV Offline Speech Recognition Test Utility.

Runs 100% locally with zero external network transmission and zero persistent audio storage.
Supports:
  1. Validating and transcribing an existing 16-bit PCM WAV clip (`--wav clip.wav --lang en|hi|ta|auto`)
  2. Recording a bounded live clip from the MacBook microphone (`--record-seconds 4 --lang en`)
     when `rec` (SoX) or `ffmpeg` is available on the host machine.

Example:
  LOCAL_STT_ENABLED=true LOCAL_STT_OFFLINE_ONLY=true \\
  ~/.venvs/visionassistant-agent/bin/python scripts/test_physical_mic_stt.py --wav sample.wav --lang hi
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("LOCAL_STT_ENABLED", "true")
os.environ.setdefault("LOCAL_STT_OFFLINE_ONLY", "true")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.services.local_stt import stt_runtime_status, transcribe_audio_bytes, validate_wav_audio


def _record_live_wav(seconds: float) -> bytes:
    secs = max(1.0, min(15.0, float(seconds)))
    rec_bin = shutil.which("rec")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not rec_bin and not ffmpeg_bin:
        raise RuntimeError(
            "No local audio recorder (`rec` from SoX or `ffmpeg`) found on PATH. "
            "Record a 16 kHz mono 16-bit PCM WAV file using QuickTime / Voice Memos / browser and pass `--wav <path>`."
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        if rec_bin:
            cmd = [rec_bin, "-q", "-c", "1", "-r", "16000", "-b", "16", tmp.name, "trim", "0", str(secs)]
        else:
            cmd = [
                ffmpeg_bin, "-y", "-f", "avfoundation", "-i", ":0",
                "-t", str(secs), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", tmp.name,
            ]
        print(f"Recording {secs:.1f}s from default microphone... Speak now.", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Microphone capture failed (check macOS Microphone permission): {proc.stderr[-240:]}")
        return pathlib.Path(tmp.name).read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionAssistant Offline STT Local Validation Utility")
    parser.add_argument("--wav", type=str, default=None, help="Path to an existing 16-bit PCM WAV file")
    parser.add_argument("--record-seconds", type=float, default=0.0, help="Capture N seconds from local mic (1..15s)")
    parser.add_argument("--lang", type=str, default="en", choices=("en", "hi", "ta", "auto"), help="Speech language hint")
    args = parser.parse_args()

    status = stt_runtime_status()
    print("=== Local Offline STT Runtime Status ===")
    print(json.dumps(status, indent=2, ensure_ascii=False))

    if not args.wav and args.record_seconds <= 0:
        print("\nPass `--wav <file.wav>` or `--record-seconds 4` to test transcription.")
        return 0

    audio_bytes = pathlib.Path(args.wav).read_bytes() if args.wav else _record_live_wav(args.record_seconds)
    report = validate_wav_audio(audio_bytes)
    print("\n=== WAV Audio Validation ===")
    print(json.dumps(report.__dict__, indent=2, ensure_ascii=False))
    if not report.valid:
        return 2

    t0 = time.perf_counter()
    result = transcribe_audio_bytes(audio_bytes, language=args.lang)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print("\n=== Offline Transcription Result ===")
    print(json.dumps({**result.__dict__, "latency_ms": elapsed_ms}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
