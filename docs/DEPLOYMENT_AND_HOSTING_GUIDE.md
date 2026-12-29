# VisionAssistant Deployment & Hosting Readiness Guide

This document audits frontend and backend deployment requirements, HTTPS security, privacy boundaries, resource estimates, and practical low-cost deployment architectures for VisionAssistant.

> **No paid cloud resources have been created.** All defaults remain strictly **local-first** (`AGENT_CLOUD_ALLOWED=false`, `CURRENCY_ENABLED=false`, zero persistent user media storage).

---

## 1. Deployment Architecture Overview

VisionAssistant splits cleanly into two components:

1. **Static Frontend PWA (`frontend/`):** HTML, CSS, ES modules (`.mjs`), PNG icons, `manifest.json`, `sw.js`, and `/voice/index.html`. Requires zero build step and zero server-side state.
2. **FastAPI + LangGraph Visual Backend (`backend/`):** Runs YOLO11n object detection, Tesseract OCR (`eng`/`hin`/`tam`), expiry parsing, optional local VLM via Ollama (`qwen2.5vl:3b` or `llava-phi3`), optional local Whisper STT, and companion endpoints (`/guidance`, `/observe`, `/analyze/stream`, `/stt/*`).

---

## 2. Environment-Based Backend URL Configuration

The frontend resolves its backend API base URL in strict priority order (`resolveConfiguredBackendUrl()` in `frontend/agent-client.mjs`):

1. **Query parameter:** `?api=https://api.example.com` (highest priority; validated as HTTP/HTTPS without credentials, query, or fragment).
2. **User-saved setting:** `localStorage["visionassistant.backendUrl"]` (editable in **Settings → Backend connection**).
3. **Runtime global config:** `window.__VISIONASSISTANT_CONFIG__.apiBaseUrl` (for reverse-proxy or container env injection).
4. **Static HTML meta tag:** `<meta name="visionassistant-api-base" content="https://api.example.com">` in `frontend/index.html` (for static hosts like Cloudflare Pages, Vercel, or Netlify).
5. **Local default:** `http://127.0.0.1:8000`.

### HTTPS & Mixed-Content Requirement
- When the frontend is served over `https://` (required for camera/microphone on iPhone and Android), the backend URL **must also be `https://`** (or same-origin reverse-proxied behind HTTPS, e.g., `https://vision.example.com` proxying `/api/` and `/health` to `http://127.0.0.1:8000`). Browsers block `https://` → `http://` mixed-content requests.

---

## 3. Security, CORS, Rate Limiting & Privacy Audit

| Control | Current Verified Implementation | Deployment Action Required |
|---|---|---|
| **CORS Origins** | `backend/app/main.py` strips wildcards (`"*" not in origin`) and allows only explicit origins in `CORS_ORIGINS`. | Set `CORS_ORIGINS=https://<your-frontend-origin>` in production `.env`. |
| **CORS Headers** | Explicitly whitelists all 11 headers: `Accept-Language`, `Authorization`, `Content-Type`, `X-Camera-Mirrored`, `X-Expected-Revision`, `X-Frame-Timestamp-Ms`, `X-Guidance-Task`, `X-Include-Objects`, `X-Proactive-Enabled`, `X-Request-Sequence`, `X-Watch-Object`. | Ready as-is. |
| **Session Auth** | Per-session bearer tokens generated via `POST /api/v1/agent/sessions`, held strictly in frontend closure memory (never stored in `localStorage`, cookies, or URLs). | Terminate TLS at reverse proxy (Caddy/Nginx/Cloudflare) so bearer tokens are encrypted in transit. |
| **Request Validation & Limits** | `MAX_UPLOAD_BYTES` defaults to 10 MB; STT WAV capped at 5 MB / 30 s; image format strictly validated (`JPEG`/`PNG`/`WEBP`); query length capped at 2,000 chars; strict Pydantic models; `AgentQueryGuard` middleware. | Add reverse-proxy IP rate limiting (e.g., 30 req/min/IP on `/api/v1/*`) if exposing publicly on the internet. |
| **Service Worker Privacy** | `frontend/sw.js` caches ONLY static UI assets and explicitly bypasses `/api/*`, `/health*`, `Authorization` headers, non-GET methods, and cross-origin URLs. | Verified by automated test (`f1-f4-companion-pwa-shortcuts.test.mjs`). |
| **Data Retention & Image Privacy** | Ephemeral in-memory session storage only (idle TTL 15 min, max lifetime 60 min, image evidence TTL 120 s). Images are closed in `finally` blocks and **never written to disk**. | Preserve ephemeral memory settings; disable reverse-proxy request-body logging. |
| **Cloud Planning Gate** | `AGENT_CLOUD_ALLOWED=false`, `AGENT_PRIVACY_APPROVED=false`, `AGENT_TRACING_DISABLED=true` by default. | Keep `false` for local-first privacy. |
| **Currency Feature Flag** | `CURRENCY_ENABLED=false` by default (fails closed with HTTP `501`). | Keep disabled until currency evaluation and integration sign-off complete. |

### Privacy Changes: Local-First vs Hosted Inference
- **Local-First (Home Mac/PC + Tailscale HTTPS):** User photographs, OCR text, and voice transcripts never leave the user's own hardware (except browser Web Speech API audio sent to Apple/Google by the browser vendor unless local Whisper STT is installed).
- **Hosted Cloud Backend:** User photographs travel over TLS to the hosted inference server for transient RAM-only processing. Before inviting external blind users to a hosted instance, display a clear privacy notice disclosing server location, transient RAM-only retention, and whether browser Web Speech API or cloud LLM planning is used.

---

## 4. Compute, RAM, Storage & Model Hosting Estimates

| Component | Disk Footprint | Runtime RAM | Compute Notes |
|---|---|---|---|
| Python + FastAPI + LangGraph + OpenCV | ~1.2 GB | ~350 MB | Runs cleanly on 2 vCPU |
| YOLO11n (`yolo11n.pt`) | ~6 MB | ~250–400 MB | ~40–90 ms/frame on Apple Silicon / modern CPU |
| Tesseract OCR (`eng` + `hin` + `tam`) | ~15–45 MB | ~150–250 MB | CPU-only, ~300–900 ms/image |
| Optional Local VLM (`qwen2.5vl:3b` via Ollama) | ~3.2 GB | ~3.5–4.5 GB | Needs Apple Silicon (MPS/Metal) or NVIDIA GPU (`>= 6 GB VRAM`) for responsive 2–5 s replies; slow (15–30 s) on CPU-only VPS |
| Optional Local Whisper (`faster-whisper` tiny/base) | ~150–300 MB | ~400–700 MB | CPU-viable (`tiny`/`base`) for short 3–8 s voice clips |

### Minimum Sizing Tiers
- **Tier A — Fast Core + Deterministic Agent (YOLO + Tesseract + Expiry, no local VLM):**
  - **2 vCPU, 2–4 GB RAM, 10 GB SSD.**
- **Tier B — Full Multimodal Companion (YOLO + Tesseract + Local `qwen2.5vl:3b` + Local Whisper):**
  - **Apple Silicon Mac (16 GB unified memory)** or **4 vCPU + 8–16 GB RAM + entry GPU (L4 / T4 / RTX 3060 / 4060)**.

---

## 5. Practical Low-Cost Deployment Recommendations

### Option 1 (Recommended — \$0/month, Maximum Privacy): Personal Host + Tailscale HTTPS
Best for individual blind/low-vision use, user trials, and live mobile demos with zero cloud GPU cost:
1. Run the VisionAssistant backend + Ollama (`qwen2.5vl:3b`) locally on your Mac/PC (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).
2. Serve `frontend/` and reverse-proxy `/api/` and `/health` through **Caddy** or **`tailscale serve`** on the same HTTPS origin (`https://<machine>.<tailnet>.ts.net`).
3. Install Tailscale on iPhone/Android (free personal tier).
4. Open `https://<machine>.<tailnet>.ts.net` in Safari/Chrome → install PWA → configure Siri/Action Button/Android shortcuts.
- **Cost:** \$0/month. **Privacy:** 100% private VPN + TLS; zero public internet exposure; full local Apple Silicon VLM speed.

### Option 2 (Low-Cost Public Demo — ~\$5–\$12/month, Core + Deterministic Agent):
- **Frontend:** Cloudflare Pages or Vercel (free tier, automatic HTTPS, set `<meta name="visionassistant-api-base">`).
- **Backend:** 2 vCPU / 4 GB RAM VPS (Hetzner CX22 / DigitalOcean / Fly.io) running Caddy HTTPS reverse proxy + FastAPI (`AGENT_ENABLED=true`, `MODEL_WARMUP=true`, `VLM_ENABLED=false`).
- Supports object detection, multilingual OCR (EN/HI/TA), expiry dates, framing guidance (`/guidance`), and live awareness (`/observe`) reliably without GPU rental.

### Option 3 (Hosted VLM — Pay-Per-Second Serverless GPU or Small GPU VM):
- Only needed if serving multiple external users concurrently with local VLM (`qwen2.5vl:3b`) without a personal Mac/GPU host.
- Use scale-to-zero GPU hosting (e.g., Modal / RunPod Serverless) or an entry GPU VM, paired with strict per-IP rate limiting and authentication before opening public access.

---

## 6. Production Backend `.env` Checklist

```dotenv
AGENT_ENABLED=true
MODEL_WARMUP=true
CORS_ORIGINS=https://your-pwa-origin.example.com
MAX_UPLOAD_BYTES=10485760
YOLO_DEVICE=cpu            # or mps on Apple Silicon
OCR_LANGUAGES=en,hi,ta
CURRENCY_ENABLED=false     # Keep disabled until currency sprint acceptance
AGENT_CLOUD_ALLOWED=false  # Keep local-first unless explicitly approved
AGENT_TRACING_DISABLED=true
```
