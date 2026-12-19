# VisionAssistant-minor — Consolidated Technical Report and Academic Record

This document consolidates the architecture, engineering evidence, security controls, experimental findings, testing records, deployment configuration, and known limitations of **VisionAssistant-minor** for the academic minor project report. All historical architecture figures ([`docs/figures/`](figures/)) and prior phase reports remain preserved.

---

## 1. Project Objectives and Accessibility Problem Statement

Visually impaired and low-vision users face daily independence barriers when reading printed text (medicine bottles, packaging, notices), checking expiry dates to avoid spoiled or expired goods, identifying nearby objects, and interacting with visual tools in Indian languages (English, Hindi, Tamil, and code-mixed Hinglish/Tanglish).

**Project Objectives:**
1. Provide a privacy-respecting, locally executable visual-assistance backend supporting **object detection**, **multilingual OCR (English, Hindi, Tamil)**, **expiry date extraction and classification**, and **conversational multi-turn follow-up**.
2. Deliver accessible, speech-ready multilingual guidance (`en`, `hi`, `ta`) with typed speech segments that preserve verbatim OCR text without hallucination or implicit translation.
3. Enforce strict safety boundaries: explicit tool allowlists, prompt-injection isolation, bounded execution deadlines, anonymous in-memory sessions, no unsolicited cloud uploads, and keeping unvalidated features (currency recognition, hosted HTTP planning) disabled by default.

---

## 2. Division of Responsibilities and Feature Status

| Contributor | Owned Scope |
| --- | --- |
| **Ayushi** | Backend development, FastAPI API architecture, ML integration (YOLO11n, Tesseract LSTM, expiry parser), currency recognition R&D, LangGraph AI agent development, backend security, backend automated & real-model testing, local backend deployment preparation. |
| **Vedant** | Frontend development (`feat/frontend-development`), accessible user interface, camera and voice interaction, Web Speech TTS/recognition, Progressive Web App (`sw.js`, `manifest.json`), frontend API integration, frontend testing and deployment preparation. |

### Feature Completion Matrix

| Feature / Workstream | Status | Owner | Evidence |
| --- | :---: | --- | --- |
| Core FastAPI backend & legacy `/api/v1/analyze` | **Completed** | Ayushi | `295` core tests + live real-model verification |
| YOLO11n CPU object detection + spatial descriptions (EN/HI/TA) | **Completed** | Ayushi | `80` COCO labels localized; `62–66 ms` warm HTTP |
| Multilingual Tesseract OCR (`eng`, `hin`, `tam`) + LRU reader cache | **Completed** | Ayushi | Bounded `4` cached / `6` live readers; verbatim Unicode output |
| Expiry date parsing (MFG/EXP/BB/Use-By, IST timezone, safety caveat) | **Completed** | Ayushi | Expired, future, same-day, missing, ambiguous, unreadable verified |
| Deterministic LangGraph agent + bounded tool execution + `MemorySessions` | **Completed** | Ayushi | `1,164` backend/agent tests + `38/38` real-model B8 checks |
| Phase E1 (Startup warm-up, `/health/ready`, `WorkerPool` lifecycle, `NATIVE_ADMISSION`) | **Completed** | Ayushi | [E1 Report](AGENT_ENGINEERING_E1.md) |
| Phase E2 (Constraints lockfile, startup dep guard, EN/HI/TA accessibility, single-pass decode) | **Completed** | Ayushi | [E2 Report](AGENT_ENGINEERING_E2.md) |
| Frontend legacy integration (`GET /health`, `POST /api/v1/analyze`) | **Completed (on frontend branch)** | Vedant | Verified read-only at `origin/feat/frontend-development@faf38a4` via isolated Node live check |
| Phase B7 Backend–Frontend Agent Integration | **Partially Completed** | Both | Backend contract & CORS ready ([B7 Handover](B7_FRONTEND_INTEGRATION_HANDOVER.md)); frontend agent adapter & joint device accessibility tests pending Vedant |
| Phase B8 End-to-End Release Acceptance | **Partially Completed** | Both | Backend real-model acceptance PASS ([B8 Report](B8_BACKEND_ACCEPTANCE_REPORT.md)); joint device, screen-reader, and production-scale checks pending |
| Currency recognition (`CURRENCY_ENABLED=false`) | **Deferred** | Ayushi | Disabled by default; awaits human visual sorting, modern ₹20/low-count captures, rights clearance, calibration, and independent camera holdout |
| Hosted multilingual semantic planning (`G2.5.3` / `G2.6` / `G2.7`) | **Deferred** | Ayushi | Frozen research preserved (`G2.2`–`G2.5.3`); awaits external human holdout collection/adjudication and explicit authorization |

---

## 3. System and Backend Architecture

```mermaid
flowchart LR
    U["Visually Impaired User\n(Camera + Voice / Screen Reader)"] --> FE["Accessible Frontend PWA\n(Vedant — feat/frontend-development)"]
    FE -->|"GET /health, /health/ready\nPOST /api/v1/analyze (Legacy)"| API["FastAPI Backend\nSingle-Process Uvicorn (--workers 1)"]
    FE -.->|"Planned B7 Agent Adapter\n/api/v1/agent/* + Bearer Token"| API

    subgraph Backend ["Ayushi-Owned Backend (backend/app)"]
        API --> GUARD["AgentQueryGuard + CORSMiddleware\n+ Startup Dependency Guard"]
        GUARD --> IMG["Single-Pass Image Pipeline\nvalidate_and_load_image + preprocess_image"]
        GUARD --> RT["App-Owned Runtime\nMemorySessions + WorkerPool(2)"]
        RT --> LG["LangGraph Single-Turn Graph\n(Deterministic Local Planner)"]
        LG --> ADM["Process-Wide NATIVE_ADMISSION\nOCR: 2 total (1 legacy) | Det: 1 total"]
        IMG --> ADM
        ADM --> YOLO["YOLO11n CPU Singleton\n(ml/models/yolo11n.pt)"]
        ADM --> OCR["Bounded LRU Tesseract Cache\nMAX_CACHED=4, MAX_LIVE=6\n(eng, hin, tam)"]
        OCR --> EXP["Deterministic Expiry Parser\n(Asia/Kolkata IST)"]
    end
```

*(Historical architecture illustrations are preserved in [`docs/figures/VisionAssistant-architecture.png`](figures/VisionAssistant-architecture.png) and [`docs/figures/VisionAssistant-agent-architecture-B3-checkpoint.png`](figures/VisionAssistant-agent-architecture-B3-checkpoint.png).)*

### Backend Modules (`backend/app/`)
* **Startup & Lifecycle (`main.py`, `config.py`, `agent/dependencies.py`):** Loads validated environment settings, enforces fail-fast `AgentDependencyError` when `AGENT_ENABLED=true` without LangGraph/LangSmith (before any model warm-up), optionally warms YOLO11n + default OCR off the event loop (`MODEL_WARMUP=true`), exposes passive lock-free `GET /health/ready`, and owns graceful `Runtime.close()` shutdown.
* **Image Pipeline (`services/image_validation.py`, `services/preprocessing.py`, `agent/image_context.py`):** Enforces byte cap (`<= 10 MiB`), non-empty check, allowlist (`JPEG`/`PNG`/`WEBP`), `1..4096` px bounds, decompression-bomb protection, structural `verify()`, single-pass pixel `load()` with stream detachment (`_detach_stream`), in-place EXIF orientation, RGB conversion, aspect-ratio resize (`<= 2048 px`), and OpenCV Laplacian blur + mean brightness quality warnings.
* **YOLO Detection Pipeline (`services/detection.py`, `coco_labels.py`):** Loads local `ml/models/yolo11n.pt` (never auto-downloading), serializes CPU inference under `_model_lock`, assigns `left`/`center`/`right` spatial positions, and generates localized EN/HI/TA scene descriptions across all `80` COCO classes with low-confidence warnings (`< 0.50`).
* **OCR and Expiry Pipeline (`services/ocr.py`, `services/expiry.py`, `services/expiry_dates.py`):** Runs `tesserocr` (`tessdata_fast` LSTM `eng`/`hin`/`tam`) via an LRU cache keyed by `(resolved_model_dir, languages)` with `MAX_CACHED_READERS=4`, `MAX_LIVE_READERS=6`, per-entry `infer_lock`, and post-`End()` capacity release. The expiry parser distinguishes `expiry`, `best_before`, `use_by`, `manufacturing`, and `packaging` dates, computes relative statuses (`expired`, `not_expired`, `expires_today`, `expiring_soon`, `unknown`, `ambiguous`, `not_found`) in `Asia/Kolkata`, and always attaches a product-safety caveat.
* **Multilingual Support (`language.py`, `services/query_intents.py`, `services/localized_responses.py`):** Supports English, Hindi, Tamil, `-IN` locale aliases, Hinglish/Tanglish intent detection, RFC 9110 weighted `Accept-Language` error negotiation, independent response vs. OCR script profiles, and verbatim OCR preservation.

---

## 4. LangGraph Agent, Tool Authorization, and Conversational Sessions

```mermaid
flowchart TD
    IN["TurnRequest + Optional TrustedImageContext"] --> PLAN["Deterministic Local Planner\n(Allowlist: read_text, detect_objects, check_expiry)"]
    PLAN -->|"clarify / request_image / unsupported"| COMP["Deterministic Multilingual Composer\nTyped Speech Segments"]
    PLAN -->|"execute (1-2 native ops)"| EXEC["ExecutionEngine\nShared 15s Turn Deadline"]
    EXEC -->|"check_expiry reuses retained OCR"| CACHE{"Prior OCR Evidence\nin Turn / Session?"}
    CACHE -->|"Yes (0 extra OCR calls)"| EXP["Pure-Python check_expiry (1s)"]
    CACHE -->|"No"| WP["App-Owned WorkerPool(2)\n+ NATIVE_ADMISSION (0ms try_acquire)"]
    WP -->|"read_text (6s) / detect_objects (5s)"| EV["Sanitized Typed Evidence\n(OCRObservation / DetectionObservation)"]
    EV --> EXP
    EV --> COMP
    EXP --> COMP
    COMP --> OUT["Public Result Envelope\n(revision, speech_segments, warnings)"]
```

* **Tool Authorization:** `EXECUTABLE_TOOLS` strictly allows `read_text`, `detect_objects`, and `check_expiry`. Currency recognition (`recognize_currency`) is excluded from execution and planner schemas; currency queries are recognized solely to return localized unavailability guidance without advertising currency as an executable option.
* **Conversational Sessions (`agent/sessions.py`, `agent/http_runtime.py`, `agent/followups.py`):**
  * Anonymous per-session bearer tokens (`43` URL-safe base64 chars), stored hashed (SHA-256) with constant-time `compare_digest` and bound to an opaque in-memory `Owner()`.
  * Bounded memory and retention: max `32` sessions, `4` active turns (`8` HTTP ingress), `6` retained turns, `32 KiB` observation / `64 KiB` state caps, `900 s` idle TTL, `3600 s` lifetime TTL, `120 s` visual evidence TTL, `30 s` idempotent replay window.
  * Optimistic concurrency via monotonic `revision` (`expected_revision` / `X-Expected-Revision`), rejecting stale writes with `409` and preventing cross-session access (`401`).
  * Typed `speech_segments` (`guidance`, `observation`, `source`, `warning`): verbatim OCR is emitted only as `kind: "source", language: null` so downstream TTS applies script-aware pronunciation and never executes OCR text as commands.

---

## 5. Frontend Integration Architecture

Read-only inspection of Vedant's `origin/feat/frontend-development@faf38a4` and isolated live Node v22.19.0 execution confirmed `5/5` legacy workflows (`GET /health`, `object`, `ocr`, `expiry (hi)`, disabled `currency (ta) 501`) pass against the current backend. Full conversational integration (`GET /health/ready`, `/api/v1/agent/*`, `speech_segments`, `revision`/retry handling, and port `8000` vs. `8001` alignment) is documented in [B7 Frontend Integration Handover](B7_FRONTEND_INTEGRATION_HANDOVER.md).

---

## 6. Security, Privacy, and Dataset Provenance

* **Security & Privacy Controls:** Strict upload caps (`<= 10 MiB`, `<= 4096 px`), `AgentQueryGuard` query-string rejection, `Cache-Control: no-store`, exact-origin CORS (`Accept-Language`, `Authorization`, `Content-Type`, `X-Expected-Revision`, no wildcards, no credentials), `SecretStr` masking, sanitized error logs (exception class names only, zero user paths), OCR prompt-injection isolation, zero outbound calls in local HTTP mode, and `git grep` verification of zero committed secrets or private images.
* **Dataset Provenance:**
  * **YOLO11n:** Pretrained COCO weights (`ml/models/yolo11n.pt`, SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, git-ignored).
  * **Tesseract OCR:** Official `tessdata_fast` LSTM models (`eng`, `hin`, `tam`, git-ignored).
  * **Currency Datasets (Deferred):** Local datasets under `ml/datasets/` are git-ignored. Prior screening on `feat/currency-recognition` (`a05c6ce`) yielded a `165`-row training-only subset (`114` INR + `51` negatives) with unresolved session independence and missing modern `₹20` coverage. No synthetic or unverified data has been enabled in production.
  * **Multilingual Planning Benchmarks (`G2.2`–`G2.5.3`):** Frozen research artifacts under `backend/evaluation/` and `docs/evaluation_templates/` remain untouched; independent human holdout data has not yet been collected or fabricated.

---

## 7. Experimental Research Summary (Deferred Tracks)

* **Currency ML Experiments (`feat/currency-recognition`):** MobileNetV3-Small experiments (`baseline_v2`, `a_full`, `d_full`) established mechanics and rejection-threshold scaffolding, but lacked session-independent camera validation/holdout partitions and modern `₹20` coverage. Remains disabled (`CURRENCY_ENABLED=false`). See [Currency Camera Evaluation](CURRENCY_CAMERA_EVALUATION.md) and [B8 Acceptance Report §6.1](B8_BACKEND_ACCEPTANCE_REPORT.md#61-deferred-currency-recognition-track).
* **Hosted Planning Experiments (`G1` & `G2.2`–`G2.5.3`):** Offline evaluation of Gemini/Groq providers and Experiments C, D, and E (`AGENT_EXPERIMENT_E.md`) reduced two-direction omission acceptance to `0/24` fixed, `0/40` dev, and `0/24` regression with `0` unauthorized/currency plans, but left `15/36` fixed wrong-tool and `12/16` extra-tool probes unblocked without local lexical evidence. Hosted HTTP planning therefore remains disabled (`AGENT_CLOUD_ALLOWED=false`), awaiting external human holdout collection and adjudication under [`AGENT_HOLDOUT_PROTOCOL.md`](AGENT_HOLDOUT_PROTOCOL.md).

---

## 8. Engineering Optimizations, Testing, and Real-Model Evidence

### Performance Optimizations (Phases E1 & E2)
* **E1 Startup Warm-Up & Contention Control:** Eliminated `16,463 ms` cold YOLO request timeout (`504`) via off-event-loop `MODEL_WARMUP=true` (`7,604 ms` warm disk cache / `13,487 ms` cold font cache), bringing first live agent detection down to **`48–72 ms` HTTP**. Replaced single-reader OCR thrashing with a bounded `4`-reader LRU cache and added cross-route `NATIVE_ADMISSION` (`2` OCR / `1` legacy OCR; `1` detection).
* **E2 Single-Pass Image Pipeline:** Eliminated redundant full-image Pillow decode and `original.copy()` before resizing, reducing image validation + preprocessing median latency by **`34.9%`** on `bus.jpg` (`10.43 -> 6.79 ms`), **`34.7%`** on `zidane.jpg` (`8.73 -> 5.70 ms`), and **`12.2%–21.2%`** on `2400x1800` JPEG/PNG/WebP/EXIF-6 fixtures with bit-for-bit identical quality metrics.

### Automated and Real-Model Verification Summary
* **Full Automated Offline Suite (`~/.venvs/visionassistant-agent`):** **`1,164 passed` in `14.73 s`** (`0` failures, `0` skips, `0` warnings; mocked ML for fast deterministic CI).
* **Core Automated Offline Suite (`.venv`):** **`295 passed` in `3.76 s`** (`0` failures, `0` skips, `0` warnings).
* **B8 Real-Model Offline Acceptance (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`, real YOLO11n + Tesseract `eng`/`hin`/`tam`, sockets blocked):** **`14/14` Core + `16/16` Agent + `8/8` Engineering PASS**, `0` external network attempts, peak RSS **`573.30 MiB`**, warm agent detection **`62.31–65.64 ms`** HTTP (`52.84–56.02 ms` turn), evidence-based follow-up **`5.48 ms`** (`0` extra OCR calls), clean shutdown drain (`outstanding=0`).

---

## 9. Key Development Challenges and Solutions

1. **Cold YOLO latency exceeding `5 s` tool deadline:** Solved in E1 with off-event-loop `MODEL_WARMUP=true` and passive `GET /health/ready` readiness gating.
2. **Thread-pool shutdown self-deadlock (`workers.py`):** Solved in E1 by publishing `_closed = True` under lock and calling `add_done_callback` / `executor.shutdown` outside lock.
3. **Core-only startup partial initialization when `AGENT_ENABLED=true`:** Solved in E2 with fail-fast `AgentDependencyError` checks in `create_app()` and `lifespan()` prior to model warm-up.
4. **Pillow 13 `PngImageFile._fp` stream closure on `Image.close()`:** Caught during B8 verification of `evaluate_currency_camera.py --synthetic`; solved via `_detach_stream()` clearing both `fp` and `_fp`.
5. **Disabled currency advertised in multilingual router options & naive `Accept-Language[:2]` parsing:** Solved in E2 with updated EN/HI/TA guidance, full RFC 9110 weighted `parse_accept_language()`, and explicit `execution_busy` overload localization.

---

## 10. Deployment, Known Limitations, and Future Work

* **Local Deployment:** Follow [`docs/DEPLOYMENT_LOCAL.md`](DEPLOYMENT_LOCAL.md) and run `bash scripts/run_backend_local.sh` (single-process `--workers 1`, loopback `127.0.0.1:8000`, `MODEL_WARMUP=true`, `AGENT_ENABLED=true`, `CURRENCY_ENABLED=false`).
* **Known Limitations:**
  1. Single-process in-memory sessions and admission limits (`--workers 1`); horizontal scaling requires external shared state/queues.
  2. Native C/C++ inference calls cannot be preemptively killed by `ThreadPoolExecutor.shutdown(wait=False)`; process-level supervision/restart is required for hang recovery.
  3. Dependency constraints (`backend/constraints-macos-arm64-py311.txt`) are verified on existing Apple Silicon macOS 15.7.9 + Python 3.11.18 environments, not clean-installed on Linux/Windows.
  4. Native-speaker review of Hindi/Tamil templates and real-device accessibility testing with visually impaired users remain open.
  5. Currency recognition and hosted semantic planning remain intentionally disabled pending human dataset/holdout completion.
* **Future Improvements:** Complete Vedant's frontend agent adapter and joint device/screen-reader testing (B7/B8); complete human-verified banknote dataset, calibration, and independent camera holdout for currency recognition; execute G2.5.3 external human multilingual holdout collection before any G2.6 hosted pilot; evaluate process-isolated inference workers and HTTPS reverse-proxy deployment for field pilots.


---

## 11. Full-Stack Integration Checkpoint (`feat/full-integration`)

To unify Ayushi's completed backend/agent branch (`feat/ai-agent-development@15f82d5`) with Vedant's accessible PWA frontend (`origin/feat/frontend-development@faf38a4`) without modifying either contributor's branch, an isolated integration branch (`feat/full-integration`) was created and verified:

* **Frontend Agent Client (`frontend/agent-client.mjs`):** Implements `createAgentClient` with strictly in-memory bearer tokens, `/health/ready` and `/api/v1/agent/capabilities` probing, session lifecycle (`POST /sessions`, `POST /analyze`, `POST /followup`, `POST /sessions/{id}/clear`, `DELETE /sessions/{id}`), monotonic `revision` tracking, explicit 30-second idempotent `retryLast()`, `409` conflict reconciliation, `401` session reset, `Accept-Language` localization, `503 agent_disabled` fallback guidance, and script-preserving verbatim OCR routing via `documentSpeech()`.
* **Accessible UI & Upload Integration (`frontend/index.html`, `frontend/camera.js`, `frontend/assistant.mjs`, `frontend/styles.css`, `frontend/api-client.mjs`):** Added an accessible **Upload Photo** fallback (`JPEG`/`PNG`/`WebP`, `<= 10 MiB`) for environments without camera permission, a live **Backend** readiness/capability status indicator and **Settings → Backend connection** configurator (defaulting to `http://127.0.0.1:8000` while preserving `DEFAULT_API_BASE_URL = "http://127.0.0.1:8001"` for Vedant's existing unit tests), and the **Conversational AI Assistant** panel (`#assistant-panel`).
* **Local Launch Tooling (`scripts/serve_frontend.py`, `scripts/run_full_app_local.sh`, `docs/DEMO_GUIDE.md`):** Added a no-DNS-stall local static server with explicit `.mjs` MIME typing and a single-command full-stack launch script with clean `SIGINT`/`SIGTERM` shutdown.
* **Verified Test & E2E Counts on `feat/full-integration`:**
  * Backend + Agent full regression suite (`~/.venvs/visionassistant-agent`): **`1,164 passed, 0 failed`**
  * Core backend suite (`.venv`): **`295 passed, 0 failed`**
  * Frontend unit tests (`node --experimental-vm-modules --test frontend/tests/*.test.mjs`): **`94 passed, 0 failed`** (`84` Vedant baseline + `10` new agent integration tests)
  * Live real-model integrated HTTP + CORS E2E (real YOLO11n + real Tesseract OCR, `MODEL_WARMUP=true`, `AGENT_ENABLED=true`): **`15/15 PASS`** (`1.54 s` warm startup, `40 ms` YOLO detection, `52 ms` OCR, `28 ms` compound agent analyze, `4 ms` evidence-based follow-up)
  * Remaining manual verification: live browser webcam capture, live microphone Web Speech API recognition, and physical screen-reader (VoiceOver/NVDA) testing.


---

## 12. Voice-First Product Engineering, Live Vision, Visual Intelligence, and Literature Comparison (Phases R1–R14 & J)

### 12.1 Literature Survey & Established Assistive Application Comparison

| System | Primary Platform | Core Strengths (Verified Public Capabilities) | Key Differences / Research Gap Addressed by VisionAssistant |
| --- | --- | --- | --- |
| **Microsoft Seeing AI** | Native iOS & Android | Short text, document reading, product barcodes, currency, people/scene descriptions (cloud + on-device hybrid) | Closed proprietary mobile app; limited Indian code-mixed conversational follow-up (Hinglish/Tanglish) and non-inspectable planning |
| **Google Lookout** | Native Android | Explore mode, Text, Food Labels, Documents, Images, Currency (on-device + cloud models) | Android-only; not an open academic architecture with deterministic LangGraph safety auditing and inspectable local evidence reuse |
| **Be My Eyes** | Native iOS & Android | Live human-volunteer video calls plus cloud-hosted Be My AI multimodal descriptions | Relies on continuous cloud connectivity / human volunteers; sends user camera frames to third-party hosted services |
| **VisionAssistant-minor (This Project)** | Accessible Mobile-First Web PWA + Local FastAPI/LangGraph Backend | Offline-capable local YOLO11n + Tesseract (`en`/`hi`/`ta`), deterministic LangGraph multi-step tool planning with evidence reuse, EN/HI/TA/Hinglish/Tanglish voice routing, progressive-disclosure Voice First UI, explicit uncertainty & safety disclaimers | **Honest limitations:** Fixed COCO-80 object vocabulary (no open-vocabulary VLM locally yet); currency recognition blocked on human dataset verification; browser PWA cannot run always-on background wake words when closed |

### 12.2 Voice-First UX Redesign & Unified Assistant State Machine (`R2–R6`)
Following manual blind-usability testing that exposed dashboard congestion, silent default speech output, manual capture friction, and closed-alias voice rejection, the frontend on `feat/full-integration` was refactored around four new modular services while preserving 100% of Vedant's existing accessibility foundation and 552 command aliases:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> STARTING: Start Assistance
    STARTING --> SPEAKING: Ready confirmation
    SPEAKING --> OBSERVING: Camera live
    STARTING --> RECOVERY: Camera denied (Upload fallback)
    OBSERVING --> UNDERSTANDING: Spoken question (Live Vision paused)
    UNDERSTANDING --> CAMERA_GUIDANCE: Image required (dark/blurry/moving)
    CAMERA_GUIDANCE --> CAPTURING: Sharp & steady frame
    UNDERSTANDING --> ANALYZING: Held photo or cached evidence
    CAPTURING --> ANALYZING: Auto-captured JPEG
    ANALYZING --> SPEAKING: Spoken reply (typed speech_segments)
    SPEAKING --> OBSERVING: Resume Live Vision
    OBSERVING --> PAUSED: Pause Observing
    PAUSED --> OBSERVING: Resume Observing
    OBSERVING --> STOPPED: Stop Assistance
    STOPPED --> IDLE: Streams & mic released
```

- **Minimal Voice First Primary Screen (`frontend/index.html`, `frontend/styles.css`):** Displays only status (`Ready` / `Listening` / `Observing` / `Speaking` / `Paused`), one prominent primary toggle (**Start Assistance** / **Stop Assistance**, `>= 82 px`), **Ask Question**, **Repeat Last Response**, **Audio Check**, and a high-contrast live spoken caption card. All technical/manual tools (Quick Action ML buttons, manual camera buttons, Upload Photo, manual text chat, searchable command list, backend URL settings) are tucked inside an accessible `<details id="manual-tools-disclosure">` (collapsed in Voice First, auto-expanded in Low Vision and Camera First modes).
- **Speech Output Repair (`frontend/speech-service.mjs`, `frontend/voice.js`, `frontend/assistant.mjs`):** Voice First mode enables speech by default (subject to explicit **Audio Muted** / **Stop** controls), gracefully speaks using `utterance.lang` when Chrome/Safari returns an empty initial voice list, prioritizes direct answers over ambient Live Vision updates, suppresses duplicate announcements within `4.5 s`, stops active microphone listening before speaking to prevent self-echo, and provides a one-tap **Audio Check** startup diagnostic.
- **Quality-Aware Auto-Capture (`frontend/auto-capture.mjs`):** Evaluates brightness (`42–235`), Laplacian sharpness (`>= 20`), and consecutive inter-frame motion delta (`<= 14`) with bounded retries (`<= 6`) and localized EN/HI/TA audible guidance (`"Please hold your phone steady."`, `"The image is too dark."`) without inventing unverified framing or distance claims.
- **Bounded Live Vision (`frontend/live-vision.mjs`):** Uses adaptive sampling (`4 s` active / `7 s` unchanged backoff), brightness/sharpness gating, pixel-delta duplicate-frame suppression, single-in-flight inference backpressure, `8 s` announcement cooldown, and confident-object (`>= 0.65`) scene-change diffing.

### 12.3 Visual Intelligence Investigation & Hybrid Adapter Evaluation (`R7`)
Manual testing revealed that earbuds inside a charging case were reported as a `remote` (`56.7%` confidence) alongside a correctly detected `person`.
- **Root Cause:** YOLO11n is bounded to the 80 MS COCO classes (no `earbuds`, `charging case`, `keys`, `wallet`, `medicine strip`, `spectacles`, or `white cane`). Previous uncertainty thresholds (`< 0.50` on `objects[0]` only) allowed a `56.7%` confusable handheld class to be announced as a confident fact.
- **Implemented Fix (`backend/app/services/visual_intelligence.py`):** Introduced evidence-based certainty tiers (`>= 0.68` for confusable small handheld classes such as `remote`, `cell phone`, `mouse`, `scissors`, `toothbrush`, `book`; `>= 0.65` for general classes; `0.50–0.67` marked `"possible"`; `< 0.50` marked `"uncertain"`). Moderate/uncertain objects now trigger honest localized EN/HI/TA uncertainty disclaimers and `"objects_uncertain"` warnings instead of false assertions, and are excluded from ambient Live Vision facts.
- **Candidate Broader Visual Understanding Evaluation (MacBook Air M4, CPU-Only):**

| Option | Size / Memory (Est.) | CPU Latency (M4) | Offline / Privacy | License / Cost | Decision |
| --- | --- | --- | --- | --- | --- |
| **A. YOLO11n + Uncertainty Tiering (Implemented)** | `5.6 MB` weights / `~559 MiB` RSS | **`41 ms`** avg (measured) | 100% offline / private | AGPL-3.0 (existing) | **Deployed now** for fast Live Vision & core detection |
| **B. Lightweight Open-Vocab (YOLO-World / CLIP-ViT-B/32)** | `~150–350 MB` weights / `+400–700 MiB` RAM | `~250–800 ms` CPU | 100% offline | MIT / Apache-2.0 / AGPL | **Adapter prepared** (`BroadVisualVerifier`); deferred to avoid unapproved large downloads |
| **C. Small Local VLM (SmolVLM / Moondream2 quantized)** | `~1.0–2.0 GB` weights / `+1.5–3.0 GB` RAM | `~2–8 s` per frame CPU | 100% offline | Apache-2.0 | Feasible only as on-demand slow path, unsuitable for Live Vision |
| **D. Hosted Multimodal VLM API** | `0 MB` local | `~1–3 s` network | Sends user photos to third-party cloud | Paid API + privacy review | **Disabled by default**; requires explicit user consent & privacy policy |

### 12.4 Failed Approaches & Lessons Learned
1. **Closed alias dictionary for voice commands (`552` exact phrases):** Failed immediately on natural user phrasing (`"yah picture Mein Kya Hai"`). Solved by two-tier routing (deterministic local controls + LangGraph natural-language forwarding) and grammatical multilingual intent patterns.
2. **Global `requireVoice = true` before async `voiceschanged`:** Silently suppressed speech synthesis on browsers whose `getVoices()` array starts empty. Solved by gating strict voice matching on `getVoices().length > 0` and unifying playback in `speech-service.mjs`.
3. **Python `http.server` default `server_bind` (`socket.getfqdn`):** Caused multi-second reverse-DNS stalls on macOS loopback and lacked explicit `.mjs` MIME typing. Solved with `scripts/serve_frontend.py`.
4. **Comparing Live Vision frames 4 seconds apart for hand-shake:** Treated genuine scene changes as motion blur. Solved by gating Live Vision ticks on per-frame brightness/sharpness and pixel-delta duplicate suppression while keeping consecutive-frame motion checks inside `auto-capture.mjs`.

### 12.5 Observed Real-Model Performance Measurements (Apple Silicon M4 CPU, `feat/full-integration`)
- **Warm Backend Startup (`MODEL_WARMUP=true AGENT_ENABLED=true`):** `1.81 s`
- **Live Vision 5-frame real YOLO11n workload (`137.4 KB` JPEG):** `[57, 37, 35, 39, 37] ms` (**`41 ms` average**)
- **Agent Hinglish `"yah picture Mein Kya Hai"` (real YOLO11n -> Hindi):** **`43 ms`**
- **Agent Follow-up `"Tell me in Hindi"` (cached evidence reuse):** **`4 ms`**
- **Backend Peak RSS Memory:** `516.80 MiB` (post-warmup) → **`559.19 MiB`** (post-workload)
- **Live Vision Max Upload Rate (`4 s` active interval, every frame changing):** `~2.0 MB/min` (`0 KB/min` when unchanged via duplicate-frame suppression)


---

## 13. Final Acceptance Classification Matrix (Phase K29)

| Capability | Status | Evidence / Blocker |
| --- | :---: | --- |
| FastAPI Backend, Health/Readiness, CORS, Session Security | **IMPLEMENTED AND VERIFIED** | `1,222` full pytest / `295` core pytest / `16/16` live E2E / K1 real Chrome CDP |
| YOLO11n Object Detection + Uncertainty Tiering (`R7`, `K4–K5`) | **IMPLEMENTED AND VERIFIED** | Real YOLO11n `41 ms` avg; `56.7%` confusable handheld flagged uncertain; `describe_detailed_scene` |
| Multilingual Tesseract OCR (`en`/`hi`/`ta`) + Product Section Extraction (`K8`) | **IMPLEMENTED AND VERIFIED** | Real Tesseract `53 ms`; verbatim section extraction (`product_ocr.py`) |
| Expiry Date Detection + FSSAI Relative Packaging Dates (`K9`) | **IMPLEMENTED AND VERIFIED** | `resolve_expiry` covers explicit, month-year, and relative `PKD` packaging durations |
| Deterministic LangGraph Agent + EN/HI/TA/Hinglish/Tanglish Routing (`K10–K11`) | **IMPLEMENTED AND VERIFIED** | `100%` frozen G2.2 benchmarks preserved + `31` multilingual voice routing + `14` K4–K11 tests |
| Minimal Voice-First Home UX + Progressive Disclosure (`R2`, `K13`) | **IMPLEMENTED AND VERIFIED** | Verified in real headless Chrome (`1280x800` desktop & `390x844` iPhone 16, `0` console/network errors, `0` overflow, real screenshots) |
| Unified Speech Service + Volume/Voice/Settings (`R6`, `K2`, `K14`) | **IMPLEMENTED — HUMAN TESTING REQUIRED** | Automated unit/DOM verified; physical speaker & microphone audio require live human verification |
| Live Vision 2.0 + Auto-Capture + Obstruction/Positioning Guidance (`R4–R5`, `K6–K7`) | **IMPLEMENTED — HUMAN TESTING REQUIRED** | `107/107` frontend tests + `41 ms` real-model Live Vision benchmark; real webcam & VoiceOver walk-through pending |
| Continuous Conversation + Emergency `Escape` Stop (`K3`, `K28`) | **IMPLEMENTED — HUMAN TESTING REQUIRED** | Automated state machine & anti-loop guard verified; live mic loop requires physical device test |
| Foreground `"Hey Vision"` Wake-Word Prototype (`K18`) | **EXPERIMENTAL** | Opt-in foreground-only Web Speech prototype (`wake-word.mjs`); cannot run when closed/locked |
| Installable Mobile PWA + Siri/Action Button/Back Tap Setup (`K15–K17`) | **IMPLEMENTED — HUMAN TESTING REQUIRED** | `manifest.json` shortcuts, `?launch=voice`, Capacitor blueprint (`mobile/`), iPhone setup guide; physical iPhone 16 test pending |
| Indian Banknote Currency Recognition (`A2.4–A2.6`, `K12`) | **DISABLED PENDING VALIDATION** | `171` originals intact (`0` reviewed); `CURRENCY_ENABLED=false` strictly enforced |
| Hosted Groq Planning (`G2.5.3` / `G2.6`) | **BLOCKED** | Requires independent human multilingual holdout and explicit authorization (`AGENT_CLOUD_ALLOWED=false`) |
| Open-Vocabulary Local VLM Beyond COCO-80 (`K4`) | **NOT IMPLEMENTED (ADAPTER READY)** | `BroadVisualVerifier` protocol ready; large weights not downloaded without authorization |
