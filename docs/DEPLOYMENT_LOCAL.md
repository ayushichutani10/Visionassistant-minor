# VisionAssistant — Local Deployment and Demonstration Guide

This guide documents a reproducible **single-process local deployment** for development and academic demonstration on Apple Silicon macOS (`arm64`, Python `3.11`). It is **not** a claim of multi-worker or public internet production readiness.

---

## 1. Python and System Prerequisites

* **Hardware / OS verified:** Apple Silicon M4, `macOS 15.7.9 (arm64)`, CPU-only ML execution.
* **Python:** Native arm64 `Python 3.11` (verified on `3.11.18`).
* **Tesseract & Leptonica:**
  * On macOS arm64, `tesserocr==2.13.0` bundles `libtesseract 5.5.4` and `libleptonica 6.0.0` inside its wheel (`.dylibs/`). No separate Homebrew `tesseract` installation is needed for the wheel.
  * On non-wheel platforms or source builds, install system `tesseract`, `leptonica`, and `pkg-config` headers before `pip install`.
* **Local Model Weights (required, stored outside Git):**
  * `ml/models/yolo11n.pt` (verified SHA-256: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`)
  * `ml/models/ocr/eng.traineddata` (`tessdata_fast` English LSTM)
  * `ml/models/ocr/hin.traineddata` (`tessdata_fast` Hindi LSTM)
  * `ml/models/ocr/tam.traineddata` (`tessdata_fast` Tamil LSTM)

Quick verification from the repository root:
```sh
test -s ml/models/yolo11n.pt && \
test -s ml/models/ocr/eng.traineddata && \
test -s ml/models/ocr/hin.traineddata && \
test -s ml/models/ocr/tam.traineddata && echo "Local models present"
```

---

## 2. Environment Creation and Dependency Installation

### Recommended Complete Backend + Agent Environment (`AGENT_ENABLED=true`)
```sh
python3.11 -m venv "$HOME/.venvs/visionassistant-agent"
"$HOME/.venvs/visionassistant-agent/bin/python" -m pip install \
  -r backend/requirements-agent.txt \
  -c backend/constraints-macos-arm64-py311.txt
"$HOME/.venvs/visionassistant-agent/bin/python" -m pip check
```

### Core-Only Backend Environment (`AGENT_ENABLED=false`)
```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install \
  -r backend/requirements.txt \
  -c backend/constraints-macos-arm64-py311.txt
.venv/bin/python -m pip check
```

> **Startup dependency guard:** Attempting to start the backend with `AGENT_ENABLED=true` inside a core-only environment (`.venv` without `langgraph`/`langsmith`) fails fast with `AgentDependencyError` before loading or warming any models.

---

## 3. Environment Variables

Start from `.env.example` (never commit `.env` or real API keys):

| Variable | Recommended Local Value | Notes |
| --- | --- | --- |
| `MODEL_WARMUP` | `true` | Warms YOLO11n + default OCR reader off the event loop at startup (eliminates first-request cold timeout). |
| `AGENT_ENABLED` | `true` | Enables `/api/v1/agent/*` routes; requires `requirements-agent.txt`. |
| `AGENT_PLANNER_PROVIDER` | `deterministic` | Keeps HTTP planning 100% local and deterministic. |
| `AGENT_CLOUD_ALLOWED` | `false` | Disables hosted LLM HTTP planning. |
| `AGENT_PRIVACY_APPROVED` | `false` | Extra guard keeping external calls off. |
| `CURRENCY_ENABLED` | `false` | Keeps unfinished currency recognition disabled. |
| `YOLO_MODEL_PATH` | `ml/models/yolo11n.pt` | Local YOLO11n weights path (never auto-downloaded). |
| `YOLO_DEVICE` | `cpu` | Verified CPU execution on Apple Silicon. |
| `YOLO_OFFLINE` | `true` | Prevents Ultralytics network checks. |
| `OCR_MODEL_DIR` | `ml/models/ocr` | Directory containing `eng`/`hin`/`tam` `.traineddata`. |
| `OCR_LANGUAGES` | `en,hi` (or `en,hi,ta`) | Default OCR profile warmed on startup. |
| `MAX_UPLOAD_BYTES` | `10485760` | 10 MiB hard upload cap. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5500,http://localhost:3000` | Exact frontend origins only; wildcards are stripped. |
| `LANGSMITH_TRACING` | `false` | Disables LangSmith tracing. |
| `LANGCHAIN_TRACING_V2` | `false` | Disables LangChain v2 tracing. |

---

## 4. Starting the Backend (Single-Process Local Configuration)

**Important:** Always run with `--workers 1` and bind to `127.0.0.1`. Session storage (`MemorySessions`) and native admission limits (`NATIVE_ADMISSION`) are process-local.

Using the convenience script:
```sh
bash scripts/run_backend_local.sh
```

Or directly:
```sh
MODEL_WARMUP=true AGENT_ENABLED=true AGENT_PLANNER_PROVIDER=deterministic \
AGENT_CLOUD_ALLOWED=false AGENT_PRIVACY_APPROVED=false CURRENCY_ENABLED=false \
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false YOLO_OFFLINE=true \
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5500,http://localhost:3000 \
~/.venvs/visionassistant-agent/bin/python -m uvicorn backend.app.main:app \
  --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

*(If testing against Vedant's current `frontend/api-client.mjs` default port `8001`, set `VISION_PORT=8001` or `--port 8001`.)*

---

## 5. Health, Readiness, and Capability Checks

1. **Liveness (`GET /health`):**
   ```sh
   curl -s http://127.0.0.1:8000/health
   # {"status":"ok","version":"0.1.0"}
   ```
2. **Readiness (`GET /health/ready`):** Wait until HTTP `200` with `"ready": true` (`warmup_status: "ready"`, `detector_warmed: true`, `ocr_reader_warmed: true`). Returns HTTP `503` while `"warming"` or if warm-up `"failed"`.
   ```sh
   curl -i http://127.0.0.1:8000/health/ready
   ```
3. **Agent capabilities (`GET /api/v1/agent/capabilities`):**
   ```sh
   curl -s http://127.0.0.1:8000/api/v1/agent/capabilities
   ```
   Confirm `"enabled": true`, `"currency": false`, `"cloud_planning": false`, `"detector_warmed": true`, and `"ocr_languages_available": ["en", "hi", "ta"]`.

---

## 6. Frontend Connection & CORS Requirements

* Serve the frontend over `http://localhost:<port>` or `http://127.0.0.1:<port>` (or a trusted HTTPS reverse proxy for phone camera/mic testing).
* Include the exact page origin (scheme + host + port) in `CORS_ORIGINS`.
* Never expose loopback Uvicorn directly on `0.0.0.0` or untrusted LAN HTTP when sending session bearer tokens.
* Allowed CORS headers: `Accept-Language`, `Authorization`, `Content-Type`, `X-Expected-Revision`. Allowed methods: `GET`, `POST`, `DELETE`.

---

## 7. Graceful Shutdown and Native Hang Recovery Limitations

* **Graceful shutdown (`Ctrl+C` / `SIGTERM`):** FastAPI `lifespan()` invokes `Runtime.close()`, clearing in-memory sessions and credentials, cancelling queued futures, and closing the app-owned `WorkerPool(2)`. In-flight native calls retain their image leases and admission permits until they exit, then release cleanly (`outstanding == 0`).
* **Native C/C++ hang limitation:** Python `ThreadPoolExecutor.shutdown(wait=False)` cannot preemptively kill a thread permanently stuck inside native PyTorch/Ultralytics or C++ Tesseract/Leptonica code. If a native hang occurs, restart the single backend process (process-level supervisor/restart policy required for unattended deployments).

---

## 8. Troubleshooting

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `AgentDependencyError` on startup | `AGENT_ENABLED=true` run in `.venv` without LangGraph | Run with `~/.venvs/visionassistant-agent/bin/python` or set `AGENT_ENABLED=false`. |
| `GET /health/ready` returns `503` (`warmup_status: "failed"`) | Missing `ml/models/yolo11n.pt` or `.traineddata` | Verify model files exist and `YOLO_MODEL_PATH` / `OCR_MODEL_DIR` are set from repo root. |
| Browser receives `403 origin_denied` or CORS preflight failure | Frontend origin/port missing from `CORS_ORIGINS` | Add exact `http://host:port` to `CORS_ORIGINS` and restart backend. |
| `503` `"The service is busy. Try again later."` | Concurrent native admission limit reached (`1` detection / `2` OCR) | Expected backpressure under load; wait briefly and retry. |
| Slow first startup (~7–14 s) | Cold Matplotlib font cache + YOLO11n + Tesseract warm-up | Normal on first launch; subsequent requests run warm in ~40–80 ms. |
