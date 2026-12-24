# VisionAssistant — Production Backend Deployment & Operations Guide (Phase A20)

## 1. Verified Host Requirements
- **Verified Reference Platform:** macOS arm64 (Apple Silicon M4), Python `3.11.18`, `16 GiB` unified memory, `>= 15 GB` free disk storage.
- **Environments:**
  - Complete Backend + Agent (`recommended`): `~/.venvs/visionassistant-agent` (pinned via `backend/constraints-macos-arm64-py311.txt`, `pip check` clean).
  - Core-Only Backend (no LangGraph/agent): `.venv` (`AGENT_ENABLED=false`, `pip check` clean).

## 2. Reproducible Pre-Flight & Startup Commands

### Pre-Flight Health Check
```bash
cd ~/Desktop/ayushicodes/Visionassistant-backend-ai
~/.venvs/visionassistant-agent/bin/python -B scripts/health_check.py --require-vlm
```

### Mode 1 — Full Local Companion Backend (Recommended: YOLO + OCR + LangGraph + Local Qwen2.5-VL 3B)
```bash
# 1. Ensure Ollama daemon is running with qwen2.5vl:3b
ollama serve &
curl -sf http://127.0.0.1:11434/api/generate -d '{"model":"qwen2.5vl:3b","keep_alive":"10m"}'

# 2. Launch backend only (compatible with Vedant's frontend on port 5500)
./scripts/run_full_app_local.sh --mode backend --warmup-vlm
```

### Mode 2 — Offline Lightweight Backend (YOLO + OCR + LangGraph Deterministic Only, Lowest RAM)
```bash
VLM_PROVIDER=disabled ./scripts/run_full_app_local.sh --mode backend
```

### Mode 3 — Core-Only Legacy Backend (`.venv`, No Agent Dependencies)
```bash
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 AGENT_ENABLED=false MODEL_WARMUP=true \
  .venv/bin/python -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## 3. Production Environment Variables

| Variable | Safe Default | Notes |
| --- | --- | --- |
| `MODEL_WARMUP` | `true` | Pre-loads `YOLO11n` & `tesserocr` before `/health/ready` returns `200` |
| `AGENT_ENABLED` | `true` | Fail-fast dependency guard aborts cleanly if LangGraph missing |
| `AGENT_PLANNER_PROVIDER` | `deterministic` | Offline-first planning; no cloud API required |
| `AGENT_CLOUD_ALLOWED` | `false` | Hard-disables hosted cloud planning |
| `CURRENCY_ENABLED` | `false` | Keep `false` until currency dataset verification & validation pass |
| `VLM_PROVIDER` | `auto` | Auto-activates loopback Ollama `qwen2.5vl:3b` when reachable (`disabled` for lightweight) |
| `VLM_MODEL` | `qwen2.5vl:3b` | Selected local VLM (`3.2 GB` disk, `~724 MB` Metal VRAM) |
| `VLM_OLLAMA_HOST` | `http://127.0.0.1:11434` | Strictly loopback-only (non-loopback hosts rejected) |
| `CORS_ORIGINS` | `http://127.0.0.1:5500,...` | Explicit origin list; never `*` |
| `WHISPER_MODEL_PATH` | *(unset)* | Optional path to local `ggml-base.bin` when `whisper-cli` is installed |

## 4. Future Cloud / Private LAN Deployment Requirements (Not Deployed)
- **Single-Worker Process Model:** Always run `--workers 1` on Apple Silicon to respect `_VLM_SEMAPHORE(1)` and native `tesserocr`/`YOLO11n` memory bounds.
- **TLS Termination:** Required before exposing the API to mobile devices on LAN (use `mkcert` + local Caddy/nginx TLS proxy; never send bearer tokens or camera frames over unencrypted Wi-Fi).
- **No Public Deployment Performed:** Per sprint safety constraints, no external cloud resources were purchased or deployed.


---

## Addendum (Phase A27 & A32 Offline STT & Production Controls)
- **Offline STT Environment Variables:**
  - `LOCAL_STT_ENABLED=true` (default outside pytest; set `false` to disable offline Whisper and return structured `HTTP 503 local_stt_unavailable` for browser Web Speech fallback).
  - `LOCAL_STT_OFFLINE_ONLY=true` (recommended in air-gapped/offline mode once `faster-whisper` `base` int8 weights are cached locally).
  - `FASTER_WHISPER_MODEL=base` (default `~145 MB` int8 multilingual EN/HI/TA model on M4 CPU NEON).
- **Versioned Intent Routing:** Live runtime endpoints automatically use `rule_version="a22"` (while frozen historical G2.2 evaluation replays default to `rule_version="g2.2"` for bit-for-bit reproducibility).
