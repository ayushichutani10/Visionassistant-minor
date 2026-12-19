# VisionAssistant-minor — Demonstration & Launch Guide

This guide provides reproducible local launch commands and a structured 7-minute evaluation walkthrough for the integrated **VisionAssistant-minor** application (`feat/full-integration`).

---

## 1. Prerequisites (Verified Environment)

- **Hardware / OS:** Apple Silicon MacBook Air M4 (macOS arm64), CPU-only ML execution
- **Python:** `3.11.18` with `~/.venvs/visionassistant-agent` (full LangGraph agent + backend runtime) or `.venv` (core-only backend)
- **System OCR Engine:** Tesseract OCR (`brew install tesseract`) + local `eng.traineddata`, `hin.traineddata`, `tam.traineddata` under `ml/models/ocr/`
- **Local Detection Weights:** `ml/models/yolo11n.pt` (SHA-256 verified)
- **Frontend Runtime:** Any modern browser (Chrome / Safari / Edge) on `http://127.0.0.1:5500` (localhost is treated as a secure context for camera and Web Speech APIs); Node.js `v22.19.0` for automated frontend tests

---

## 2. Launching the Complete Application

### Option A — Single-Command Full Stack Launch (Recommended)
From the integration worktree (`~/Desktop/ayushicodes/Visionassistant-integration`):
```sh
./scripts/run_full_app_local.sh
```
Open **`http://127.0.0.1:5500`** in Chrome or Safari. Wait ~2 seconds for the status bar badge to display:
`Ready · AI Assistant enabled · Currency disabled`.

Press `Ctrl+C` to stop both servers cleanly.

### Option B — Two Separate Terminals
**Terminal 1 (Backend on port `8000`):**
```sh
cd ~/Desktop/ayushicodes/Visionassistant-integration
MODEL_WARMUP=true AGENT_ENABLED=true AGENT_PLANNER_PROVIDER=deterministic \
AGENT_CLOUD_ALLOWED=false CURRENCY_ENABLED=false \
YOLO_MODEL_PATH=~/Desktop/ayushicodes/Visionassistant-minor/ml/models/yolo11n.pt \
OCR_MODEL_DIR=~/Desktop/ayushicodes/Visionassistant-minor/ml/models/ocr \
CORS_ORIGINS=http://127.0.0.1:5500,http://localhost:5500 \
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
~/.venvs/visionassistant-agent/bin/python -B -m uvicorn backend.app.main:app \
  --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

**Terminal 2 (Frontend static server on port `5500`):**
```sh
cd ~/Desktop/ayushicodes/Visionassistant-integration
~/.venvs/visionassistant-agent/bin/python -B scripts/serve_frontend.py \
  --host 127.0.0.1 --port 5500 --directory frontend
```

> **Note:** Both the Quick Actions (`/api/v1/analyze`) and the Conversational AI Assistant (`/api/v1/agent/*`) automatically point to `http://127.0.0.1:8000`. You can override the backend URL via `?api=http://127.0.0.1:8001` or **Settings → Backend connection**.

---

## 3. Seven-Minute Academic Evaluation Demo Sequence

1. **Accessibility & Inclusive Interface (1 min)**
   - Open `http://127.0.0.1:5500`.
   - Open **Settings**, demonstrate switching between **Voice First**, **Low Vision**, and **Camera First** modes, toggling **High Contrast**, scaling text up to **200%**, and changing **Speech output language** (`English`, `Hindi`, `Tamil`).
   - Verify the **Backend** pill in the status bar shows `Ready · AI Assistant enabled · Currency disabled`.
2. **Photo Input — Camera or Accessible Upload Fallback (1 min)**
   - Either click **Start Camera → Capture Image** (real device webcam) OR click **Upload Photo** to select a JPEG/PNG/WebP product label or scene image (works even when camera access is denied).
3. **Quick Action — Real YOLO11n Object Detection (1 min)**
   - Select **Object Detection** to analyze the photo via `/api/v1/analyze`.
   - Point out structured object positions (`left`/`center`/`right`), confidence percentages, image-quality warnings, and accessible live-region/speech playback.
4. **Quick Action — Multilingual OCR & Expiry Date Verification (1.5 min)**
   - Upload or capture a product label with a printed date (e.g., `EXP 31 DECEMBER 2030`).
   - Select **Read Text (OCR)** to show verbatim script-preserved text and **Copy Recognized Text** / **Read Document Aloud**.
   - Switch **Speech output language** to **हिन्दी (Hindi)** or **தமிழ் (Tamil)** and select **Expiry Date Detection** to demonstrate localized expiry evaluation with explicit safety disclaimers.
5. **Conversational AI Assistant — Compound Turn & Follow-up Continuity (1.5 min)**
   - Scroll to **Conversational AI Assistant**.
   - Enter `"Read this label and check if it is expired"` and click **Ask About Photo** (`POST /api/v1/agent/analyze`). Highlight the session badge (`Session active (rev 1)`), verbatim OCR `blockquote`, and typed speech segments.
   - Without re-uploading the photo, enter `"यह कब एक्सपायर होगा?"` (or `"When does it expire?"`) and click **Send Follow-up** (`POST /api/v1/agent/followup`) — highlight `rev 2`, instant cached evidence reuse, and multilingual grounding.
   - Enter `"Help me"` to show safe **Clarification needed** behavior, then `"Clear Context"` to show privacy context clearing.
6. **Honest Safety Guardrail — Disabled Currency Recognition (0.5 min)**
   - Select **Currency Recognition** (or ask `"Which banknote is this?"` in the Assistant).
   - Demonstrate that the backend explicitly blocks unvalidated currency inference (`HTTP 501` / `unsupported`) and guides the user safely rather than guessing denominations.
7. **Currency Dataset Assisted Review Interface (Optional 0.5 min)**
   - In the isolated `Visionassistant-currency` worktree, show the A2.4 assisted human-verification UI for the 171 self-captured banknote photographs (`http://127.0.0.1:8765/self-captured`), illustrating the human-in-the-loop provenance and leakage-prevention workflow required before model training.

---

## 4. Attribution & Verification Boundaries

| Workstream | Primary Contributor | Verification Type |
| --- | --- | --- |
| Backend FastAPI architecture, YOLO11n, Tesseract OCR, Expiry logic, LangGraph Agent (`B1–B8`, `E1–E2`), Security & Currency ML infrastructure (`A1–A2.6`) | **Ayushi** | Automated pytest (`1,164` full / `295` core / `31` ML) + live offline real-model E2E (`15/15` integrated + `38/38` B8 checks) |
| Accessible PWA Frontend, Voice Commands (`EN`/`HI`/`Hinglish`), Camera Lifecycle, Quick Actions & Speech Synthesis | **Vedant** (`origin/feat/frontend-development@faf38a4`) | Automated Node VM unit tests (`84/84` baseline preserved) |
| Full-stack Integration Branch (`feat/full-integration`): `agent-client.mjs`, `assistant.mjs`, accessible photo upload fallback, readiness probe, `serve_frontend.py`, `run_full_app_local.sh`, E2E verification | **Autonomous Integration Completion** | Automated Node unit tests (`+10` -> `94/94` total) + live 15-check real-model HTTP/CORS E2E |
| Live webcam hardware, live microphone Web Speech API, physical screen reader (VoiceOver / NVDA) | **Pending Manual Human Verification** | Not simulated as hardware-verified; verify interactively on target device before final viva |
