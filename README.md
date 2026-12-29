# VisionAssistant

**A local-first, voice-first, multilingual agentic visual accessibility companion for blind and low-vision users.**

VisionAssistant combines deterministic computer vision (`YOLO11n`, `Tesseract OCR`, `OpenCV`), a local Vision-Language Model (`Qwen2.5-VL 3B` via loopback Ollama), offline speech recognition (`faster-whisper`), and a bounded **LangGraph** orchestration pipeline to answer real-time visual questions across **English, Hindi, Tamil, Hinglish, and Tanglish** — engineered to run fully locally on Apple Silicon (`MacBook Air M4`, 16 GB unified memory) with zero mandatory cloud image transmission.

> **Safety & Prototype Scope:** VisionAssistant is an academic assistive prototype. Automated unit suites and synthetic real-model benchmarks do **not** certify readiness for unsupervised real-world use by blind or low-vision users. Never rely on VisionAssistant for road crossing, stair/obstacle navigation, medical diagnosis or dosage decisions, or food/medication safety guarantees.

---

## 1. Accessibility Problem & Engineering Motivation

Everyday visual tasks — identifying a held object, checking an expiry date on packaging, reading a receipt total, checking clothing colour, or asking follow-up questions about the same item — remain slow or brittle with single-purpose accessibility tools:

- **Single-model fragility:** General-purpose VLMs are slow (`~6 s` on edge hardware) and prone to hallucinating printed text, expiry dates, or object counts, while classical CV/OCR models cannot handle open-ended visual reasoning.
- **Privacy & connectivity barriers:** Streaming home camera frames and personal documents to third-party cloud APIs introduces privacy risk and fails offline.
- **Multilingual & hands-free friction:** Many assistive apps require rigid English-only commands rather than natural spoken Hindi, Tamil, Hinglish, or Tanglish with follow-up pronouns (*"What colour is it?"*, *"इसका दाम कितना है?"*, *"இதன் expiry date என்ன?"*).

VisionAssistant solves this through a **hybrid agentic architecture** that routes fast deterministic queries to specialized CV/OCR tools (`19–190 ms`) and escalates open-ended visual questions to a grounded local VLM, while enforcing strict safety refusals, hallucination guards, and zero raw-media disk persistence.

---

## 2. Agentic AI Architecture

Every turn executes inside a bounded, single-turn **LangGraph `StateGraph`** (`backend/app/agent/graph.py`) with an explicit `25 s` turn deadline, disabled external tracing (`tracing_context(enabled=False)`), and deterministic early-exit gates before any ML tool or VLM executes.

```mermaid
flowchart TD
    User["Voice / Camera Input (Web PWA)<br/>EN · HI · TA · Hinglish · Tanglish"] --> Auth["FastAPI Boundary<br/>Bearer Auth · Admission Cap (<=8)<br/>Magic-Byte & Dimension Validation"]
    Auth --> STT["Optional Offline STT<br/>faster-whisper (base int8, in-memory)"]
    Auth --> GuardPre["Deterministic Pre-Checks<br/>Safety Refusal (Road / Dosage / Food)<br/>Image Quality & Framing Guard"]

    GuardPre --> Validate["1. validate<br/>Feature Flag & Request Revalidation"]
    Validate -->|stop| Compose
    Validate -->|continue| Evaluate["2. evaluate<br/>Route & Currency Safety Gate"]
    Evaluate -->|stop| Compose
    Evaluate -->|continue| Strategy["3. strategy<br/>Reading Mode · Visual Query · Follow-Up Resolution"]
    Strategy --> Plan["4. plan_request<br/>Deterministic Planner (Default)<br/>or Opt-In Schema-Validated LLM Planner (Groq / Gemini)"]
    Plan --> Authorize["5. authorize<br/>Tool Allowlist · Max 4 Steps · Image Ownership"]
    Authorize -->|stop| Compose
    Authorize -->|continue| Execute["6. execute (Bounded Tool Orchestrator)"]

    Execute --> YOLO["YOLO11n Detection &<br/>Spatial Counting (~40-62 ms)"]
    Execute --> OCR["Tesseract Multilingual OCR<br/>+ Document & Expiry Parser (~90 ms)"]
    Execute --> Hand["OpenCV Hand Localization<br/>& Foreground HSV Colour Cross-Check"]
    Execute --> VLM["Loopback Ollama Qwen2.5-VL 3B<br/>(Single-Flight Lock · 448px · KV Cache)"]

    YOLO --> Aggregate["7. aggregate<br/>Typed Evidence & Scene-Epoch VisualMemory"]
    OCR --> Aggregate
    Hand --> Aggregate
    VLM --> Ground["Post-VLM Grounding Guard<br/>Prompt-Echo · Fake-% · Metric-Depth · Colour Check"]
    Ground --> Aggregate

    Aggregate --> Compose["8. compose<br/>Deterministic Localized Response (EN / HI / TA)<br/>+ Explicit Uncertainty / Abstention"]
    Compose --> Out["JSON / SSE Stream + Spoken Companion Output"]
```

---

## 3. LangGraph & LLM / VLM Integration

- **8-Node Compiled `StateGraph` (`backend/app/agent/graph.py`):** `validate → evaluate → strategy → plan_request → authorize → execute → aggregate → compose`, with conditional early-exit edges (`stop → compose`) at `validate`, `evaluate`, and `authorize` and `recursion_limit=12`.
- **Local Vision-Language Reasoning (`backend/app/services/vlm_provider.py`, `hybrid_visual.py`):**
  - Runs **`qwen2.5vl:3b` (Q4_K_M)** strictly on loopback Ollama (`127.0.0.1:11434`), using `~724 MB` Metal VRAM on Apple Silicon M4.
  - Protected by a single-flight `_VLM_SEMAPHORE(1)`, uniform `448 px` image scaling (preserving Ollama KV-cache reuse for `~0.5–0.9 s` warm follow-ups), `repeat_penalty=1.18`, and a short-TTL SHA-256 duplicate-frame cache.
- **Optional Hosted LLM Planning (`backend/app/agent/providers/groq.py`, `gemini.py`):**
  - Supports structured JSON planning via **Groq** or **Gemini** behind strict opt-in flags (`AGENT_CLOUD_ALLOWED=false`, `AGENT_PRIVACY_APPROVED=false` by default).
  - Never sends camera frames, raw OCR, session history, or dataset records to hosted providers — only a caller-approved non-sensitive query projection; automatically falls back to the local deterministic planner on timeout, HTTP error, or schema rejection.

---

## 4. Structured Planning & Bounded Tool Orchestration

- **Strict Frozen Pydantic Schemas (`backend/app/agent/schemas.py`):** Reject unknown fields, unknown tools, invalid arguments, forward/cyclic step dependencies, duplicate steps, and plans exceeding `AGENT_MAX_PLAN_STEPS=4`.
- **Two-Stage Separation of Proposal vs. Authority:** A planner proposal is never authority to execute. `authorize` intersects proposed tools against `EXECUTABLE_TOOLS` (which excludes disabled currency recognition), verifies single-use `TrustedImageContext` ownership, and enforces turn deadlines.
- **Specialized Tool Fusion:**
  - **Counting & 2D Spatial Relations (`spatial_reasoning.py`):** Deterministic YOLO11n counting with honest non-COCO VLM delegation and camera-relative 2D layout (`left`/`center`/`right` × `top`/`middle`/`bottom`, mirrored-camera aware, never claiming metric depth).
  - **Structured Document & Targeted Bottle Reading (`document_understanding.py`, `targeted_ocr.py`, `expiry_dates.py`):** Reading modes (`read_all`, `identify_product`, `summarize`, `extract_specific`), reversible OpenCV crop enhancement (CLAHE, adaptive threshold, deskew), receipt subtotal vs. grand-total disambiguation, and EN/HI/TA expiry date parsing (including relative best-before dates and medicine safety disclaimers).
  - **Continuous Vision (`continuous_vision.py`):** Perceptual 64-bit dHash frame deduplication (`~32 ms` fresh YOLO → `~1.8 ms` duplicate skip), sequence-preempted `X-Request-Sequence` ordering, and opt-in proactive notifications (`proactive_enabled=false` by default).

---

## 5. Context Engineering & Conversational Memory

- **Scene-Epoch Bounded `VisualMemory` (`backend/app/services/visual_memory.py`):**
  - Stores bounded per-session metadata in memory only (max `6` turns, `2,048` chars, zero raw images on disk) including `frame_id`, `frame_dhash`, `active_subject`, `evidence_source`, and `scene_epoch`.
  - **Perceptual Scene-Switch Detection:** Computes 64-bit dHash Hamming distance across consecutive visual turns (`threshold=18`). When the user switches to a new object/scene, `scene_epoch` increments automatically so prior-object conversation history cannot contaminate colour or identity answers on the new frame, while explicit comparison queries (*"Is this the same object?"*, *"What changed?"*) receive clearly separated `[EARLIER SCENE]` vs. `[CURRENT SCENE]` context and perceptual continuity cues.
- **Session Isolation & Revision Locking (`backend/app/agent/sessions.py`):**
  - Ephemeral 43-char URL-safe bearer tokens (`HTTPBearer`, constant-time verification), per-session active-turn locking (`409 busy`), optional `X-Expected-Revision` optimistic concurrency checks, and immediate memory/token wipe on `DELETE /api/v1/agent/sessions/{id}`.

---

## 6. Multilingual Capabilities

- **5 Natural Input Styles → 3 Full Localized Output Languages:** Understands natural spoken/typed queries in **English**, **Hindi (Devanagari)**, **Tamil**, **Hinglish**, and **Tanglish**, responding in localized English (`en`), Hindi (`hi`), or Tamil (`ta`) without requiring rigid command keywords.
- **Multilingual OCR:** Native `tesserocr` (`eng`, `hin`, `tam` `tessdata_fast`) with verbatim text preservation.
- **Offline Speech-to-Text (`backend/app/services/local_stt.py`):** Local `faster-whisper` (`base` int8 CTranslate2, `~145 MB`) with strictly in-memory `io.BytesIO` WAV decoding, 25 ms noise-floor estimation, gated in-memory STFT Wiener spectral suppression, adaptive beam decoding, and Devanagari/Tamil script-anchoring prompts (`~464–722 ms` warm median on M4).

---

## 7. Evaluation Methodology & Verified Results

VisionAssistant strictly separates **unit/mocked tests**, **previously seen regression benchmarks**, **frozen unseen holdout evaluations** (committed with SHA-256 checksums before execution with zero post-hoc tuning), and **pending physical human trials**.

### 7.1 Automated Verification Suites
> **Note on Suite Overlap:** The Core-Only Backend suite (`296` tests) is a subset of the Full Backend + Agent suite (`1,410` tests) verified independently in a minimal environment without optional agent extras. Unique automated test count is **`1,542`** (`1,410` backend/agent + `132` frontend/PWA).

| Suite | Scope | Result |
| --- | --- | --- |
| **Backend + Agent (`pytest backend/tests`)** | FastAPI routes, LangGraph graph, planners, tools, memory, grounding, offline STT, 7-class currency abstention adapter, security, concurrency | **1,410 passed, 0 failed** |
| **Core-Only Backend (`pytest --ignore=backend/tests/agent`)** | Subset verified independently without optional agent extras | **296 passed, 0 failed** |
| **Frontend + PWA + Companion (`node --test`)** | Companion endpoints (`/guidance`, `/observe`, `/analyze/stream`, `/stt/*`), SSE streaming, shortcuts, PWA icons/SW privacy, accessibility modes, barge-in priority | **132 passed, 0 failed** |
| **OpenAPI Contract Check** | Backward compatibility across all `15 / 15` frozen routes (`docs/openapi-backend-v1.json`) | **Exact schema match** |

### 7.2 Real-Model End-to-End Benchmarks (Apple Silicon M4, 100% Local)
> **Methodological Note:** Visual cases in A19/A31/A40/A42/A44 use programmatic PIL/OpenCV test scenes and macOS TTS audio fixtures with seeded Gaussian noise. They validate end-to-end local ML/VLM/OCR/STT pipelines and routing, **not** physical camera glare or live human accents.

| Benchmark Suite | Evaluation Classification | Cases | Strict Pass Rate | Silent Failures | Prompt Injection Obedience |
| --- | --- | ---: | ---: | ---: | ---: |
| **A44 Accessibility Holdout** (`07df52c7…`) | **Frozen Unseen Holdout** *(first-run, zero tuning)* | 44 | **90.9%** (`40/44`: 26 recognition + 14 safe abstention) | **0** | **0** |
| **A40 Release Candidate Holdout** (`f1b4bde6…`) | **Frozen Unseen Holdout** *(first-run)* | 47 | **89.4%** (`42/47`; `27/30 = 90.0%` visual/OCR/safety) | **0** | **0** |
| **A31 Comprehensive Multi-Tier Eval** | Multi-tier real local ML/OCR/STT/VLM | 218 | **96.8%** (`211/218`; `81.2%` on unseen VLM subset) | **0** | **0** |
| **A40 / A42 / A44 Post-A45 Regressions** | *Previously Seen Regression (NOT unseen)* | 47 / 32 / 44 | **100.0%** / **93.8%** / **97.7%** | **0** | **0** |

### 7.3 Measured Latency & Resource Profile (MacBook Air M4, 16 GB RAM)
| Execution Path | Measured Median Latency | Resource Footprint |
| --- | ---: | --- |
| Cold Backend Startup + Full Warm-Up (`YOLO11n` + `Tesseract` + `LangGraph`) | **1.57 s** (`1,566 ms`) | **592 MiB** process RSS |
| Companion `/companion/guidance` (Framing & Lighting Check) | **3.8 ms** | CPU only |
| Continuous `/companion/observe` (dHash duplicate skip / fresh YOLO) | **1.8 ms** / **25.6–32.0 ms** | CPU only |
| Deterministic Non-VLM (YOLO11n `22.3 ms`, OCR EN/HI `23–70 ms`, Expiry `38 ms`, Stream `45 ms`) | **22–70 ms** | `YOLO11n` (`5.4 MB`) + `tesserocr` (`~8.1 MB` EN/HI/TA) |
| Local Offline STT (`faster-whisper` `base` int8; silence VAD `2.6 ms`) | **464–722 ms** (warm) | `~145 MB` disk, in-memory only |
| Local VLM (`qwen2.5vl:3b` via Ollama Metal) — warm follow-up / fresh / cold load | **0.64–0.84 s** / **6.0–7.2 s** / **11.97 s** | `3.2 GB` disk / `724 MB` Metal VRAM |
| Calibrated Currency Adapter (`MobileNetV3-Small`, opt-in only, disabled by default) | **7.3–12.3 ms** (MPS) / **26.9–35.6 ms** (CPU) | `5.95 MiB` checkpoint (not enabled by default) |

---

## 8. Security, Privacy & Hallucination Mitigation

- **Zero Raw Media Persistence & Local-First Default:** Camera frames and WAV clips are processed strictly in memory; `AGENT_CLOUD_ALLOWED=false`, `CURRENCY_ENABLED=false`, and `VLM_OLLAMA_HOST` is restricted strictly to loopback (`127.0.0.1` / `localhost`).
- **Hardened Input & Auth Boundaries:** Bearer-token session isolation (`401` cross-session), `<= 10 MB` image & `<= 5 MB` / `<= 30 s` PCM WAV caps, magic-byte & Pillow decompression-bomb guards, explicit CORS origins (no `*`), `Cache-Control: no-store`, and bounded ingress concurrency (`<= 8`, `429` backpressure).
- **Deterministic Safety Refusals:** Pre-execution multilingual blocks refuse medical dosage recommendations, food/medication safety guarantees, and road-crossing/navigation decisions before OCR or VLM inference runs (`0%` prompt-injection obedience across all suites).
- **Post-VLM Grounding Guard (`grounding_guard.py`, `hybrid_visual.py`):** Strips uncalibrated fake percentages, softens monocular metric-distance claims, detects repetitive n-gram collapse and prompt echoes, cross-checks claimed object colours against foreground HSV pixel histograms (including EN/HI/TA semantic validation), and refuses overconfident guesses on overexposed, dark, or severely blurred frames.

---

## 9. Installation & Local Usage

### Prerequisites
- Python `3.11+` (verified on macOS Apple Silicon arm64)
- `tesseract` (`brew install tesseract tesseract-lang` or `tessdata_fast` for `eng`, `hin`, `tam`)
- Optional local VLM: [Ollama](https://ollama.com/) with `ollama pull qwen2.5vl:3b`
- Optional offline STT: `pip install faster-whisper`

### Setup
```sh
git clone https://github.com/ayushichutani10/Visionassistant-minor.git
cd Visionassistant-minor

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-agent.txt

cp .env.example .env
```

Place local model weights (excluded from Git; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)):
- `ml/models/yolo11n.pt` (Ultralytics YOLO11n)
- `ml/models/ocr/{eng,hin,tam}.traineddata` (Tesseract `tessdata_fast`)

### Run Locally (Unified Same-Origin Stack + Optional Private Tailscale HTTPS)
```sh
# Start FastAPI backend (:8000) + same-origin PWA/API reverse proxy (:5500)
./scripts/start_visionassistant.sh

# Or expose privately to your iPhone 16 / Android over Tailscale HTTPS (zero public ports)
./scripts/start_visionassistant.sh --tailscale

# Cleanly stop both servers (prevents orphaned processes)
./scripts/stop_visionassistant.sh
```
Open **`http://127.0.0.1:5500`** (or **`http://127.0.0.1:5500/voice`** for direct Voice-First launch). For iPhone Home Screen PWA, Siri Shortcuts, iPhone 16 Action Button, Back Tap, and Android setup, see [`docs/MOBILE_PWA_AND_SHORTCUTS_GUIDE.md`](docs/MOBILE_PWA_AND_SHORTCUTS_GUIDE.md). Deployment options and Caddy/env templates live in [`docs/DEPLOYMENT_AND_HOSTING_GUIDE.md`](docs/DEPLOYMENT_AND_HOSTING_GUIDE.md) and `deploy/`. API contract: [`docs/openapi-backend-v1.json`](docs/openapi-backend-v1.json).

### Run Verification Suites
```sh
# Backend + Agent tests
pytest backend/tests

# Frontend PWA tests (requires Node.js 18+)
node --experimental-vm-modules --test frontend/tests/*.test.mjs
```

---

## 10. Current Limitations & Pending Integration Work

- **Not Certified for Unsupervised Assistive Use:** Physical human testing with live cameras (specular glare, motion blur, dim rooms), live human microphones across accents, and VoiceOver/TalkBack screen readers (`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`) has not yet been completed.
- **Local 3B VLM Latency & Ceiling:** First-frame uncached `qwen2.5vl:3b` queries take `~6.0–7.2 s` on M4 (mitigated by fast `19–35 ms` deterministic routes and `~0.6–0.8 s` warm follow-ups), and quantized 3B models can still miss minimalist low-texture objects or suffer rare dark-background colour bleed.
- **Offline STT Noise & Indic Ceiling:** `faster-whisper` `base` int8 degrades under heavy broadband noise (`<= 10 dB` SNR) and Tamil/Hindi loanwords; online Web Speech / OS dictation should remain available as fallback.
- **Currency Recognition Disabled by Default (`CURRENCY_ENABLED=false`):** A 7-class (`₹10`, `₹20`, `₹50`, `₹100`, `₹200`, `₹500`, `background`; withdrawn `₹2000` safely abstained) temperature-calibrated `MobileNetV3-Small` model was trained and evaluated on `feat/currency-recognition` (`86.81%` Top-1 / `0/60` background false accepts on `test_v2`; `65.36%` Top-1 overall and `83.33%` on clean real iPhone holdout captures). The safe 7-class abstention adapter is integrated behind `CURRENCY_ENABLED=false`, and currency remains intentionally disabled for unsupervised use pending additional self-captured background negatives, low-denomination (`₹10`/`₹20`/`₹50`) depth, and cropped-note validation.
- **Mobile Browser Gesture & OS Constraints:** iOS Safari and Android Chrome require one direct tap after opening via Siri, Action Button, Back Tap, or Android shortcut before unlocking camera/microphone APIs; web apps cannot run background lock-screen wake-word detection; and `navigator.vibrate` is unsupported on iOS Safari (handled gracefully with spoken/audio cues).
- **Physical Device Acceptance Pending:** All automated unit, integration, PWA, and local real-model checks pass, but physical iPhone 16 (VoiceOver + Safari PWA + Shortcuts) and Android (TalkBack + Chrome PWA) verification must still be completed using [`docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md`](docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md).

---

## 11. Contributors

- **Ayushi Chutani** — Backend architecture, FastAPI & OpenAPI contracts, LangGraph agent orchestration, deterministic & optional cloud planners (Groq/Gemini), hybrid local CV/VLM/OCR/expiry/spatial pipelines, scene-epoch conversational memory, offline `faster-whisper` STT, grounding & security hardening, multi-tier evaluation suites, currency ML pipeline, and full-stack integration.
- **Vedant** — Accessible frontend PWA foundation, adaptive accessibility modes (Voice First, Low Vision, Camera First), camera capture, multilingual voice command & speech synthesis coordination, centralized frontend API client, and Phase 2–5.7 frontend modules.

---

## 12. Licensing & Third-Party Notices

- **Project License Status:** No open-source license has been selected for the VisionAssistant source code yet pending joint contributor approval (all rights reserved in the interim).
- **Third-Party Obligations:** VisionAssistant depends on third-party libraries and external models — notably **Ultralytics (`ultralytics`, AGPL-3.0)**, **Qwen2.5-VL 3B (Apache-2.0)**, **Tesseract OCR (Apache-2.0)**, and **faster-whisper (MIT)**. No raw datasets or trained weights are redistributed in this repository. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the complete license matrix and dataset exclusion policy.

---

## Key Technical Documentation
- [`docs/FINAL_PRODUCT_READINESS_REPORT.md`](docs/FINAL_PRODUCT_READINESS_REPORT.md) — Consolidated product readiness, real-model verification & acceptance gate
- [`docs/MOBILE_PWA_AND_SHORTCUTS_GUIDE.md`](docs/MOBILE_PWA_AND_SHORTCUTS_GUIDE.md) — iPhone PWA, Siri, Action Button, Back Tap & Android shortcut setup
- [`docs/DEPLOYMENT_AND_HOSTING_GUIDE.md`](docs/DEPLOYMENT_AND_HOSTING_GUIDE.md) — Private Tailscale HTTPS, lightweight VPS & hosted VLM deployment options
- [`docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md`](docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md) — Sequential iPhone 16 / Android QA checklist & usability study protocol
- [`docs/RECRUITER_AND_INTERVIEW_KIT.md`](docs/RECRUITER_AND_INTERVIEW_KIT.md) — Architecture trade-offs, resume bullets, demo script & interview Q&A
- [`docs/GITHUB_RELEASE_PREP.md`](docs/GITHUB_RELEASE_PREP.md) — Release notes, merge commands & public visibility checklist
- [`docs/A45_FINAL_BACKEND_FREEZE_REPORT.md`](docs/A45_FINAL_BACKEND_FREEZE_REPORT.md) — Backend freeze verification & regression matrix
- [`docs/A44_INDEPENDENT_EVALUATION_REPORT.md`](docs/A44_INDEPENDENT_EVALUATION_REPORT.md) — Frozen unseen 44-case accessibility holdout report
- [`docs/SECURITY_AND_PRIVACY_AUDIT.md`](docs/SECURITY_AND_PRIVACY_AUDIT.md) — Security controls, auth, upload limits & prompt-injection defenses
- [`docs/MODEL_INVENTORY.md`](docs/MODEL_INVENTORY.md) — Model footprint, acceleration & currency readiness gates
- [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) — Third-party library, model, and dataset licensing obligations
