# VisionAssistant

**VisionAssistant** is a local-first, voice-first, multilingual conversational visual accessibility companion for low-vision and blind users, engineered for Apple Silicon (MacBook Air M4) and mobile PWA browsers.

> **Important Safety & Scope Notice:** VisionAssistant is an academic assistive prototype. Automated benchmarks and browser verification do **not** establish readiness for unsupervised use by blind or low-vision users. Never rely on it for road crossing, stair/obstacle navigation, medical diagnosis or dosage, or food/medication safety guarantees.

---

## Architecture Overview

- **Hybrid Local Visual Intelligence:**
  - **Fast Object Detection:** `YOLO11n` (`ml/models/yolo11n.pt`, ~61 ms warm) with hand-aware foreground focus so holding an object (e.g., eyeglasses) does not report only `"a person"`.
  - **Multilingual OCR & Expiry Parsing:** Native `tesserocr` (`eng`, `hin`, `tam`, ~91 ms warm) with verbatim OCR preservation and expiry extraction.
  - **Measurable Image Quality & Framing Diagnostics:** OpenCV luminance, Laplacian blur, specular glare, obstructed lens, and edge-cutoff framing guidance in English, Hindi, and Tamil.
  - **General-Purpose Local Vision-Language Model:** Local Ollama `qwen2.5vl:3b` (`3.2 GB`, loopback-only `127.0.0.1:11434`, `keep_alive: "10m"`, short-TTL SHA-256 duplicate inference cache, sentence-level prompt-injection & safety sanitization).
- **Deterministic Conversational Agent (`LangGraph`):**
  - Bounded 6-turn in-memory `VisualMemory` (`frame_id`, `captured_at`, `evidence_source`, `active_subject`, `scene_change`) with multi-object reference resolution and fresh-frame vs earlier-image routing.
  - Natural understanding across **English, Hindi, Tamil, Hinglish, and Tanglish** without requiring rigid command memorization.
  - Strict safety guarantees: `CURRENCY_ENABLED=false` (pending human verification of the 171 self-captured banknote dataset), `AGENT_CLOUD_ALLOWED=false`, loopback-only VLM host, and zero raw-image persistence.
- **Voice-First Accessible Web PWA & Wearable-Ready Contracts:**
  - Conversational-first interaction loop: clicking **Start Assistance** opens the camera and immediately begins conversational listening (suppressing unsolicited passive YOLO chatter in `conversational`/`quiet` modes; proactive scene-change announcements reserved strictly for `awareness` mode).
  - Targeted bottle/product reading (Phase L24): high-resolution frame capture (`jpegQuality: 0.94`), foreground/hand cropping, 90°/270° rotated OCR retries, verbatim section extraction, and OCR + Local VLM (`qwen2.5vl:3b`) label fusion (`vlm_label_reading`).
  - Optional bounded SSE sentence streaming (`POST /api/v1/companion/analyze/stream`), honest local STT status (`GET /api/v1/companion/stt/status`), mirrored front-camera left/right alignment (`X-Camera-Mirrored`), and collapsible Developer & Interaction Diagnostics inside the Live Camera Workspace.
  - Voice First, Low Vision, and Camera First modes, natural voice interruption (`stop`, `repeat`, `speak slower/faster`, `pause`, `resume`), and modular providers (`frontend/speech-input.mjs`, `frontend/device-providers.mjs`, `backend/app/services/wearable_adapter.py`).

---

## Quick Start (macOS Apple Silicon)

### 1. Verify Environment & Local Models
```bash
~/.venvs/visionassistant-agent/bin/python -B scripts/health_check.py
```
If `qwen2.5vl:3b` is not yet pulled in Ollama:
```bash
ollama serve
ollama pull qwen2.5vl:3b
```

### 2. Launch VisionAssistant
```bash
# Recommended: Backend + Frontend + Local VLM pre-warmed
./scripts/run_full_app_local.sh --mode full

# Standard (auto-detect local Ollama VLM; graceful fallback if stopped)
./scripts/run_full_app_local.sh --mode standard

# Lightweight (YOLO + OCR only; VLM disabled for low RAM)
./scripts/run_full_app_local.sh --mode lightweight
```
Then open:
- **Standard UI:** `http://127.0.0.1:5500`
- **Direct Voice Launch:** `http://127.0.0.1:5500/?launch=voice`
- **Backend Readiness:** `http://127.0.0.1:8000/health/ready`

---

## Running Automated Test Suites

```bash
# 1. Full Backend + Agent Suite (including L3-L16 security, memory, wearable, multilingual)
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
  ~/.venvs/visionassistant-agent/bin/python -B -m pytest -p no:cacheprovider -o faulthandler_timeout=30 -q backend/tests

# 2. Core-Only Backend Suite (.venv without agent dependencies)
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -p no:cacheprovider -o faulthandler_timeout=30 -q backend/tests/test_*.py

# 3. Frontend Accessibility, Voice, Awareness & Device Provider Suite
node --test frontend/tests/*.test.mjs
```

---

## Key Documentation
- [Technical Report](docs/PROJECT_TECHNICAL_REPORT.md)
- [Accessibility User Guide](docs/ACCESSIBILITY_USER_GUIDE.md)
- [Developer & Accessibility Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Human & Physical Accessibility Test Protocol](docs/HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md)
- [Mobile, Activation, Wake Word & Smart Glasses Architecture](docs/MOBILE_AND_WEARABLE_ARCHITECTURE.md)
- [Future Engineering Roadmap](docs/FUTURE_ROADMAP.md)
- [Portfolio Summary](docs/PORTFOLIO_SUMMARY.md)
- [Local Deployment Guide](docs/DEPLOYMENT_LOCAL.md)

---

## Contributors
- **Ayushi Chutani:** Backend architecture, ML/VLM pipeline, LangGraph conversational agent, multilingual routing, security hardening, evaluation suites, and full-stack integration.
- **Vedant:** Frontend PWA architecture, accessibility modes, multilingual command aliases, and camera/microphone recovery flows.
