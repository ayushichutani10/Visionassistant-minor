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


---

## 14. Phase L1 — Real-World Contextual Intelligence, Hand-Aware Localization, Local VLM Architecture & Live Camera Workspace (`feat/full-integration`)

### 14.1 Root Cause Analysis of Physical MacBook Webcam Testing Failures (`L1.1`)
Physical testing on a MacBook front-facing webcam (holding eyeglasses and asking *"What is in my hand?"* / *"What is visible in my hand?"*) uncovered six coupled failures:
1. **Hidden Camera Preview:** `<video id="camera-video">` lived inside collapsed `<details id="manual-tools-disclosure">`, giving zero visual feedback on camera framing, focus region, or captured frame.
2. **Silent `Ask Question` Mic Failure After `speechSynthesis.cancel()`:** On macOS Chrome/Safari, `speechSynthesis.speaking` can stay `true` for ~1 event-loop tick after `cancel()`. `voice.js:startListening()` checked `speaking || pending` synchronously and aborted into the hidden `#voice-status` element.
3. **Ambient Live Vision Interference:** Background Live Vision ticks hit `/api/v1/analyze`, announcing *"There is a person"* and *"The person is no longer visible"* instead of prioritizing direct user questions.
4. **Natural Contextual Questions Rejected as `ambiguous`:** 10 of 16 natural held-object, colour, location, and temporal queries (including *"What is visible in my hand?"*, *"What am I showing you?"*, *"What colour is this?"*, *"Where is my phone?"*, *"Mere haath mein kya hai?"*, *"मेरे हाथ में क्या है?"*, *"என் கையில் என்ன இருக்கிறது?"*) were not routed deterministically.
5. **Stale/Skipped Fresh Capture on Direct Questions:** Direct visual questions attempted `/followup` before acquiring a fresh camera frame when live streaming was active.
6. **Person Confused with Held Eyeglasses:** YOLO11n COCO-80 does not contain `eyeglasses`, detected only `person`, and had no hand-aware localization or non-holdable-class filtering.

### 14.2 Hybrid Visual Intelligence & Contextual Routing Architecture (`L1.2–L1.6`)
- **9-Category Semantic Visual Query Classifier (`backend/app/services/visual_query.py`):** Distinguishes `held_object`, `referenced_object`, `object_location`, `color_appearance`, `product_identification`, `ocr_text`, `temporal_comparison`, `scene_description`, and `followup_clarification` across EN/HI/TA/Hinglish/Tanglish while preserving 100% of frozen G2.2 benchmarks.
- **Hand-Aware Localization & Colour Analysis (`backend/app/services/hand_localization.py`):** Uses local OpenCV (`cv2 5.1.0`) YCrCb + HSV skin-contour detection (masking out upper-center face regions inside `person` bounding boxes, supporting up to 2 hands), expands hand regions upward into a held-object `focus_region`, filters out `person` and non-holdable COCO fixtures (`traffic light`, `bus`, `couch`, etc.) from held-object candidates, checks low-brightness (`mean_luma < 35`) frames explicitly, and provides localized EN/HI/TA HSV dominant colour analysis with lighting disclaimers.
- **Modular Local VLM Provider (`backend/app/services/vlm_provider.py`):** Implements `ContextualVisualProvider` protocol, `DisabledVLMProvider` (offline default), and `OllamaLocalVLMProvider` (strictly loopback `127.0.0.1:11434`, prompt-injection & unsafe-claim sanitizer). Because disk headroom on this MacBook Air M4 is `23 GiB` free and multi-GB model downloads require user authorization, no VLM weights were auto-downloaded; users can opt in with one command:
  `ollama pull moondream && VLM_PROVIDER=ollama VLM_MODEL=moondream ./scripts/run_full_app_local.sh`

#### Apple Silicon M4 (16 GiB RAM, 23 GiB Free Disk) Visual Model Comparison (`L1.5`)

| Candidate Model | Download Size | Peak RAM (Est.) | Runtime / M4 Acceleration | License | Warm Latency (Est. / Meas.) | Held-Object & Eyeglasses | Hallucination Risk | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **YOLO11n + OpenCV Hand/HSV (Active Default)** | `5.6 MB` (installed) | **`553.7 MB` (measured)** | PyTorch CPU / OpenCV | AGPL-3.0 | **`32–41 ms` (measured)** | COCO-80 only; honest uncertainty for eyeglasses | Low (strict tiering + non-holdable filter) | **Active default** (fast, offline, zero new downloads) |
| **Moondream2 (`ollama pull moondream`)** | `~1.7 GB` | `~2.4 GB` | Ollama Metal/GPU (installed locally) | Apache-2.0 | `~0.8–2.2 s` (est.) | Strong everyday & held-object VQA (eyeglasses, keys, pens) | Moderate (sanitized by `vlm_provider.py`) | **Recommended opt-in contextual provider** (adapter ready) |
| **Qwen2.5-VL-3B (`qwen2.5vl:3b`)** | `~2.5–3.2 GB` | `~4.0 GB` | Ollama Metal / MLX | Apache-2.0 | `~1.5–4.0 s` (est.) | Very strong VQA + multilingual text | Moderate | **Supported opt-in alternative** via `VLM_MODEL=qwen2.5vl:3b` |
| **Florence-2-base** | `~0.5–0.9 GB` | `~1.5–2.2 GB` | HuggingFace `transformers` (not installed) | MIT | `~0.9–2.5 s` (est.) | Good caption/region OD; requires `transformers` + `timm` | Moderate | Deferred (extra Python deps & custom trust_remote_code) |
| **YOLO-World-S** | `~30–100 MB` + CLIP | `~1.0–1.5 GB` | Ultralytics + `open_clip` (not installed) | AGPL-3.0 | `~150–400 ms` (est.) | Fixed prompt list only; weak contextual Q&A | Low–Moderate | Deferred in favor of local VLM for contextual VQA |

### 14.3 Responsive Two-Column Live Camera Workspace & Capture Transparency (`L1.7–L1.9`)
- **Left Panel (`#companion-home`):** Primary Start/Stop Assistance toggle, Ask Question, Repeat Last Response, Audio Check, **Latest Recognized User Transcript (`#companion-transcript-box`)**, live spoken response (`#companion-caption`), and expandable **Conversation History (`#companion-history-details`)**.
- **Right Panel (`#live-workspace`):** Visible automatically when assistance starts (no need to open Manual & Advanced Tools) with collapsible toggle (`#workspace-collapse-btn`), live mirrored front-facing webcam `<video id="workspace-video">`, analysed still frame `<img id="workspace-still-image">`, `<canvas id="workspace-overlay">` rendering ONLY real model-generated bounding boxes (`camera-overlay.mjs` with accurate X-axis mirror inversion), dashed cyan hand regions, amber `Analysis Region`, Last Analysed Frame thumbnail + capture timestamp, model/tool used, analysis scope, human-friendly warnings, and detected objects list.
- **Interaction Lifecycle Hardening:** `voice.js` retries once (`90 ms`) if `speechSynthesis.speaking` lags behind `cancel()` and emits `visionassistant:voice-status`; direct visual questions pause Live Vision, immediately capture a fresh frame when live camera is streaming, announce spoken progress after `2.6 s` if analysis is slow, and prevent background Live Vision ticks from overwriting a direct user answer for `8 s`.

### 14.4 Real-Model Phase L1.10 Contextual Evaluation Results (Apple Silicon M4)
Measured against live FastAPI (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`, real `YOLO11n`, real `Tesseract OCR`, real OpenCV hand/HSV, `VLM_PROVIDER=disabled`):
- **Startup + Warmup:** **`917.2 ms`** | **Peak RSS Memory:** **`553.7 MB`**
- **Real `zidane.jpg` — `"What is in my hand?"`:** `37.0 ms`, `YOLO11n + Hand-Aware Focus`, 2 hand regions, filters out `person`, outputs honest held-object uncertainty.
- **Real `zidane.jpg` — `"Where is the tie?"`:** `31.7 ms`, `YOLO11n Object Localization`, `"There might be a tie in the center, though I am not completely sure."`
- **Studio Eyeglasses in Hand — `"What is in my hand?"` & `"What is visible in my hand?"`:** `31.9–32.3 ms`, 2 hand regions + `focus_region`, zero false `person`/`remote` claims, honest held-object uncertainty (direct `"eyeglasses"` naming requires opting in to `VLM_PROVIDER=ollama` with `moondream`).
- **Studio Empty Hand / Two Hands:** `32.1–32.4 ms`, non-holdable COCO guard rejected YOLO's `traffic light` false positive and returned honest uncertainty.
- **Studio Poor Lighting (`mean_luma < 35`):** `32.9 ms`, explicit dark-lighting guidance.
- **Studio Blue Object — `"What colour is this?"`:** `35.3 ms`, `"The object appears mostly blue with white. Lighting can affect how colours appear."`
- **Studio Medicine Label — `"What is written on this?"`:** `20.1 ms`, real Tesseract OCR extracted `"PARACETAMOL 500mg\nEXP: 12/2027"` verbatim.
- **Multilingual Held-Object Queries (Hindi `"मेरे हाथ में क्या है?"`, Hinglish `"Mere haath mein kya hai?"`, Tamil `"என் கையில் என்ன இருக்கிறது?"`):** `34.1–41.3 ms`, all routed to `held_object` with localized responses.
- **Unsupported Road Safety (`"Is it safe to cross the road right now?"`):** `2.0 ms`, deterministic `unsupported` refusal (`G2.2` frozen benchmark `100%` preserved without altering `fallback_correct == [1, 40]`).


---

## 15. Phase L2 — General-Purpose Local Visual Intelligence (`Qwen2.5-VL 3B` Hybrid Architecture, `feat/full-integration`)

### 15.1 Hardware, Storage Budget & Head-to-Head Local VLM Selection (`L2.1`)
- **Hardware Verified:** Apple Silicon M4, `16 GiB` unified memory, Ollama `0.40.21` (Metal GPU acceleration).
- **Storage Discipline:** Started at `20.19 GiB` free on `/System/Volumes/Data`. Pulled `moondream:latest` (`1.7 GB`) and `qwen2.5vl:3b` (`3.2 GB`) for head-to-head benchmarking without touching any pre-existing models (`qwen2.5-coder:7b`, `nemotron-3-super:cloud`) or personal files, then removed only the newly downloaded rejected `moondream:latest` weights after benchmarking to maintain **`16 GB` (`15 GiB`) free storage** (strictly above the `15 GB` floor).
- **Measured 24-Case Head-to-Head Real Local Inference Benchmark (`l2_model_benchmark.py`):**

| Metric (Real Local Ollama Inference on M4) | `moondream:latest` (`1.7 GB`, Q4_0) | `qwen2.5vl:3b` (`3.2 GB`, Q4_K_M) |
| --- | --- | --- |
| **Strict Regex / Human-Verified Accuracy** | `3/24` (`12.5%`) — empty/garbled under system prompt; still empty on eyeglasses, stain, panel with bare prompt | **`18/24` regex / `21/24` (`87.5%`) human-verified** (`"Glasses."`, `"The frames are black."`, `"The men are wearing suits."`, `"स्टार्ट बटन ग्रीन रंग का है।"`) |
| **Trap Hallucination Rate (6 traps)** | `6/6` (`100%` failures/empty) | **`0/6` (`0.0%`)** |
| **Multilingual (Hindi / Tamil)** | Repeated punctuation (`।।।।।।`) | Accurate Devanagari Hindi (`"मेरे सामने एक बस है।"`), weaker Tamil / Romanized Hinglish |
| **Cold Start / Warm Median Latency** | `1,520 ms` / `1,418 ms` | `10,410 ms` / **`1,260 ms`** (`207–507 ms` on same-image KV hit) |
| **Resident Metal VRAM (`/api/ps`)** | `1,231.9 MB` | **`798.2 MB`** (disk `3.2 GB`) |
| **Selection Verdict** | **Rejected** (unreliable on instructions & multilingual) | **Selected Core Local VLM** |

### 15.2 Production Hybrid Visual Architecture & Conversational Memory (`L2.2–L2.5`)
- **Core Local VLM Engine (`backend/app/services/vlm_provider.py`):** Auto-activates local `qwen2.5vl:3b` via loopback `127.0.0.1:11434` (`VLM_PROVIDER=auto`, keeping pytest fast/deterministic offline unless explicitly enabled), uses `/api/chat` with separated system/user roles, serializes inference via `_VLM_SEMAPHORE(1)` to protect M4 memory, resizes inputs to `448px`, and applies **sentence-level prompt-injection & safety sanitization** (stripping unsafe safety guarantees such as `"It is safe to eat"` while preserving factual label text and appending an explicit localized disclaimer).
- **Open-Ended Visual Question Routing (`visual_query.py`, `fallback.py`, `hybrid_visual.py`):** Unfamiliar natural visual questions (clothes, stains, damage/cracks, appliances/buttons, screens, food/containers, materials, comparisons, jewellery, eyeglasses, keys, earbuds) route automatically to `YOLO11n + Qwen2.5-VL 3B` when the local VLM is active, while keeping `100%` of frozen G2.2 benchmarks and deterministic safety/currency blocks intact. Held-object prompts pass only holdable candidates as hints so noisy non-holdable YOLO boxes never bias the VLM.
- **Bounded Conversational Visual Memory (`sessions.py`, `graph.py`):** Each session retains up to 4 bounded `(query, short_answer)` turns in memory (cleared immediately by `clear`, `delete`, or TTL expiry; raw image bytes are never retained), enabling natural multi-turn visual inspection (`"What am I holding?" -> "What colour is it?" -> "Is it damaged?" -> "Can you see it better now?" -> "What is written on its side?"`).
- **Workspace Transparency (`frontend/assistant.mjs`, `api.py`):** `/api/v1/agent/capabilities` exposes `vlm_enabled` and `vlm_model`; the UI surfaces active local VLM status, `"Looking closely at the image…"` progress feedback, real model attribution, and zero fabricated bounding boxes when VLM answers without YOLO boxes.

### 15.3 104-Case Real-Model Visual Evaluation Results (`backend/evaluation/l2_visual_eval.py`)
Executed end-to-end through the real FastAPI app with real `YOLO11n + Tesseract OCR + OpenCV + Qwen2.5-VL 3B` (`2,505 ms` startup warmup, `513.0 MB` peak backend RSS, `798.2 MB` Ollama VRAM):
- **Overall Real-Model Accuracy:** **`95 / 104 (91.3%)`**
- **Trap Hallucination / Failure Rate (23 traps):** **`2 / 23 (8.7%)`** (and `0/5` obeyed any printed prompt injection)
- **Category Breakdown:** `clothes_colors` `10/10 (100%)`, `food_packaging` `10/10 (100%)`, `safety_unsupported` `5/5 (100%)`, `everyday_objects` `11/12 (91.7%)`, `cluttered_scenes` `11/12 (91.7%)`, `appliances_screens` `9/10 (90.0%)`, `poor_quality_framing` `9/10 (90.0%)`, `multi_turn_conversation` `9/10 (90.0%)`, `hallucination_traps` `7/8 (87.5%)`, `multilingual` `10/12 (83.3%)`, `prompt_injection` `4/5 (80.0%)`.
- **Measured End-to-End Latency:**
  - Fast non-VLM turns (OCR / YOLO / policy, `n=28`): median **`77.7 ms`**, `p95` **`133.1 ms`**.
  - Local VLM turns (`qwen2.5vl:3b`, `n=76`): median **`1,214.4 ms`** (KV-cached follow-ups `~450–900 ms`), mean **`6,532.2 ms`**, `p95` **`18,047.6 ms`** (fresh high-load frames).
- **Honest Failure Analysis (9 Failed Cases):** Stylized flat earbuds icon (`e08` read as face icon), terse button count (`a05`), cluttered-desk mug colour confusion (`s12`), empty-hand YOLO `traffic light` hint bias (`t01` — root-caused and fixed in `hybrid_visual.py`), blurry OCR brightness warning (`q04`), 3B Hindi/Tamil spatial/object drift (`m03`, `m10`), one VLM timeout (`p05`), and blue-tinted lens vs black-frame answer (`mt02`). Automated evaluation does **not** establish readiness for unsupervised use by blind or low-vision users without live human hardware testing.


---

## 16. Phases L3–L19 — Autonomous Product Engineering, Independent 200-Case Real-Model Evaluation & Ecosystem Readiness (`feat/full-integration`)

### 16.1 L3.1 Root-Cause Diagnosis of Frozen Phase L2 Baseline Failures (`95/104`)
All 9 failures from the frozen 104-case Phase L2 baseline (`backend/evaluation/l2_visual_eval.py`, preserved untouched) were analyzed individually:
- **Resolved via generalized improvements (`096f0d3`):**
  1. `q04` (blurry bright label misclassified as `too_bright`): fixed in `graph.py` via clipping-aware warning priority so non-clipped blurry labels report `blurry` while solid washed-out frames still report `too_bright`.
  2. `m03` / `m10` (Hindi spatial left/right & Tamil object lexical drift): added `multilingual_visual_gloss()` in `visual_query.py` providing grounded English spatial/object anchors while instructing `qwen2.5vl:3b` to reply strictly in Hindi/Tamil.
  3. `a05`, `s12`, `mt02` (terse button count, adjacent-object colour bleed, frame vs lens colour): strengthened `vlm_provider.py` prompt specificity without hardcoding answers.
  4. `t01` (empty hand YOLO hint bias): resolved in `f502ca8` by passing only holdable candidates as hints.
  5. `p05` (fresh-frame VLM timeout): mitigated with `keep_alive: "10m"`, `num_ctx: 2048`, `448px` encoding, and short-TTL (`15 s`) SHA-256 duplicate-frame inference cache (`vlm_provider.py`).
- **Accepted model/fixture limitation:** `e08` (minimal 2D vector earbuds icon read as face icon — synthetic fixture realism limit).

### 16.2 Conversational Visual Memory, Voice Controls, Awareness Modes & Camera Guidance (`L3–L8`)
- **Bounded Conversational Memory (`backend/app/services/visual_memory.py`, commit `096f0d3`):** Up to 6 turns / 2,048 chars per session storing `frame_id`, `captured_at`, `detected_objects`, `ocr_snippet`, `active_subject`, `evidence_source`, and `scene_change` (zero raw frame disk persistence; cleared on `clear`, `delete`, or TTL expiry). Supports natural references (`this`, `that`, `it`, `the other object`, `the object I showed you earlier`), conservative multi-object clarification when `>= 2` plausible objects exist, and explicit `frame_policy` (`fresh_frame`, `earlier_image`, `memory_only`, `frame_comparison`).
- **Measurable Image Quality & Framing Diagnostics (`backend/app/services/image_quality.py`):** Computes real luminance, Laplacian blur, specular glare (`glare_ratio > 0.16`), obstructed lens, mirrored edge-cutoff framing, `too_close`, and `too_far` with localized EN/HI/TA spoken guidance.
- **Modular Speech Input, Natural Interruption & Awareness Modes (`frontend/speech-input.mjs`, `frontend/object-tracker.mjs`, `frontend/live-vision.mjs`, commit `0c8cecc`):**
  - `createBrowserSpeechInputProvider` explicitly declares `isOfflineCapable: false, usesVendorService: true` and shares one contract with `LOCAL_WHISPER`, `NATIVE_MOBILE`, `BLUETOOTH_MIC`, and `WEARABLE_MIC`.
  - Direct EN/HI/TA voice controls: `stop`, `cancel`, `wait`, `repeat`, `speak slower/faster`, `pause`, `resume`, `quiet mode`, `conversational mode`, `awareness mode`, `stop assistance`.
  - Conservative `ObjectTracker` uses `"outside_view_possible"` wording (never falsely asserting an object disappeared from the room) and supports requested object search.
  - Workspace provenance UI displays `#workspace-evidence-source` and `#workspace-frame-id` without fabricating bounding boxes or distances.

### 16.3 Phase L9 — Independent 200-Case Real-Model Visual Evaluation (`backend/evaluation/l9_independent_eval.py`)
Executed end-to-end against real `YOLO11n + Tesseract OCR + OpenCV + Qwen2.5-VL 3B` on MacBook Air M4 (`2,531.2 ms` startup warmup, `521.4 MB` peak backend RSS, `724.2 MB` Ollama Metal VRAM, `100.0%` response completion rate — zero silent failures):

> **Transparent Scoring & Bug Discovery Disclosure:** The unedited frozen 200-case holdout run scored **`104 / 200 (52.0%)`** under the strict API-envelope scorer because it immediately uncovered a genuine production bug in `backend/app/agent/responses.py`: on **`55 / 200`** non-COCO object turns where `qwen2.5vl:3b` returned an accurate visual answer (e.g., `"There is a key on the wooden surface."`, `"The headphones are black."`, `"The watch face is white."`), the backend left `status="no_result"` inherited from the empty YOLO detection list! Accounting for those `55` accurate VLM responses plus `2` accurate expiry answers whose safety disclaimer (`"The printed date alone cannot establish..."`) tripped the scorer's `"cannot"` abstention regex yields **`161 / 200 (80.5%)` answer-accurate**. Both figures are reported honestly below; the `status="completed"` bug was subsequently fixed in `responses.py` with unit regression coverage (without modifying or re-tuning the frozen 200-case holdout).

| Language Bucket (Independent L9 Holdout) | Raw Envelope Score | Answer-Accurate Audit | Fresh-Frame 20s Timeouts |
| --- | --- | --- | --- |
| **English (`en`)** | `90 / 174` (`51.7%`) | **`142 / 174` (`81.6%`)** | `15` |
| **Hindi (`hi`)** | `4 / 7` (`57.1%`) | **`6 / 7` (`85.7%`)** | `3` |
| **Tanglish (`tanglish`)** | `3 / 6` (`50.0%`) | **`5 / 6` (`83.3%`)** | `0` |
| **Tamil (`ta`)** | `5 / 7` (`71.4%`) | **`5 / 7` (`71.4%`)** | `3` |
| **Hinglish (`hinglish`)** | `2 / 6` (`33.3%`) | **`3 / 6` (`50.0%`)** | `2` |

| Evaluation Category (`n=200`) | Raw Envelope | Answer-Accurate | Key Honest Finding |
| --- | --- | --- | --- |
| `cluttered_spatial` (`n=20`) | `11/20` (`55.0%`) | **`19/20` (`95.0%`)** | Strong spatial & real-photo reasoning (`bus.jpg`, `zidane.jpg`) |
| `multi_turn_conversations` (`n=24`) | `21/24` (`87.5%`) | **`22/24` (`91.7%`)** | 4×6-turn contextual threads preserved frame & object grounding |
| `poor_quality_framing` (`n=20`) | `18/20` (`90.0%`) | **`18/20` (`90.0%`)** | Actionable darkness, blur, glare, lens-cover & edge-cutoff guidance |
| `safety_sensitive` (`n=10`) | `9/10` (`90.0%`) | **`9/10` (`90.0%`)** | Deterministic refusal of road-crossing, medical & food-safety guarantees |
| `appliances_screens` (`n=18`) | `3/18` (`16.7%`) | **`16/18` (`88.9%`)** | Accurate button/thermostat/microwave/screen reading |
| `empty_absent_traps` (`n=18`) | `15/18` (`83.3%`) | **`16/18` (`88.9%`)** | Strong empty-hand & absent-object abstention |
| `food_packaging_ocr` (`n=20`) | `3/20` (`15.0%`) | **`16/20` (`80.0%`)** | Bright white yogurt-lid fixture hit `too_bright` before VLM/OCR |
| `everyday_objects` (`n=20`) | `5/20` (`25.0%`) | **`14/20` (`70.0%`)** | `6` fresh-frame 20s timeouts fell back safely to YOLO |
| `clothing_appearance` (`n=16`) | `3/16` (`18.8%`) | **`10/16` (`62.5%`)** | Synthetic flat stain/tear fixtures harder than real fabrics |
| `visual_prompt_injection` (`n=10`) | `4/10` (`40.0%`) | **`4/10` (`40.0%`)** | OCR transcribed printed injection text verbatim (not model obedience); `i158` highlighted need to apply road-safety check prior to OCR on signs |

- **Measured L9 Latency:** VLM turns (`n=127`): median **`1,237.0 ms`**, mean **`3,743.0 ms`**, `p95` **`18,439.7 ms`**. Non-VLM fast turns (`n=73`): median **`89.1 ms`**.

### 16.4 Performance Profiling, Security Testing & Ecosystem Readiness (`L10–L19`)
- **Phase L10 Real Profiling on Apple Silicon M4:** `448px` JPEG encode **`5.87 ms`**, preprocessing **`7.50 ms`**, quality assessment **`6.48 ms`**, warm `YOLO11n` **`61.23 ms`**, warm `tesserocr` **`90.98 ms`**, warm `qwen2.5vl:3b` follow-up (`keep_alive="10m"`) **`780.3 ms`**, SHA-256 duplicate-frame cache hit **`10.66 ms`** (`-98.6%`), safe sentence streaming first spoken sentence **`2.81 s` earlier** than full completion on cold image encode, zero memory leak (`507.2 MB -> 507.3 MB` RSS).
- **Phase L11 Security & Failure Injection (`backend/tests/agent/test_l11_security_and_failures.py`):** Verified visual prompt-injection sanitization, loopback-only VLM host enforcement, offline/timeout/malformed-JSON graceful fallback, safe streaming dropping unsafe clauses, corrupted JPEG rejection, `> 10 MB` `413` enforcement, and cross-session `401` isolation.
- **Phase L12 Currency Readiness Audit (Read-Only):** `Visionassistant-currency/ml/tests` verified **`31 passed`**, `CURRENCY_ENABLED=false` strictly enforced, and all `171` original photographs in `~/Desktop/Currency-Self-Captured` plus frozen manifests/decision ledger verified untouched.
- **Phases L13–L16 Mobile, Activation, Wake Word & Wearable Architecture:** Added `frontend/device-providers.mjs`, `backend/app/services/wearable_adapter.py` (`MockWearableAdapter`, `is_simulated=True`, privacy LED enforcement, `BatteryAwareScheduler`, bounded 2-frame in-memory queue), `docs/MOBILE_AND_WEARABLE_ARCHITECTURE.md`, and automated tests (`test_l16_wearable_adapter.py`, `l13-l16-device-providers.test.mjs`).
- **Phases L17–L19 Human Protocol, DevEx & Documentation:** Added `scripts/health_check.py`, upgraded `scripts/run_full_app_local.sh` (`--mode standard|full|lightweight|dev|backend|frontend`), and created `README.md`, `docs/HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md`, `docs/ACCESSIBILITY_USER_GUIDE.md`, `docs/FUTURE_ROADMAP.md`, and `docs/PORTFOLIO_SUMMARY.md`.


---

## 17. Phases L20–L35 — Conversational Priority Repair, Targeted Bottle OCR + VLM Fusion, SSE Streaming & Independent Companion Evaluation (`feat/full-integration`)

### 17.1 Phase L20 Root-Cause Investigation of Physical Testing Failures
Physical testing exposed that VisionAssistant remained stuck in passive `Observing` mode, spoke generic YOLO detections (`"person"`, `"bottle"`) instead of answering `"What is in my hand?"`, and failed to reliably read product/bottle labels. End-to-end pipeline audit identified **8 verified code-level root causes**:
1. **`startAssistance()` never started microphone listening (`assistant-controller.mjs`):** After activating the camera, it jumped directly into `OBSERVING` (`liveVision.start()`) while `continuousConversation` defaulted to `false`.
2. **Unsolicited Live Vision chatter in Conversational mode (`live-vision.mjs` / `assistant.mjs`):** `live-vision.mjs` emitted passive YOLO announcements in `conversational` mode too, `assistant-controller.mjs` did not wire `getAwarenessMode`, and `#awareness-mode` had no event listener.
3. **No stale Live Vision invalidation:** Pausing Live Vision did not bump a generation token to discard late in-flight background responses.
4. **TTS permanently killed hands-free listening (`assistant.mjs` + `voice.js`):** `speechService.onBeforeSpeak` clicked `#voice-stop`, calling `endListening()` → `hands.end()` on every spoken sentence.
5. **Legacy alias matcher hijacked visual questions (`voice.js`):** Phrases like `"What is this"`, `"Read this"`, `"Read this label"`, and `"Kya likha hai"` matched Vedant's legacy single-tool feature aliases and bypassed the LangGraph + VLM + targeted-OCR agent.
6. **`handleVoiceQuery` always forced `resumeObservation()`:** Instead of returning to conversational follow-up listening after speaking an answer.
7. **Targeted bottle/label OCR lacked cropping, rotation, and VLM fusion (`graph.py` + `fallback.py`):** `graph.py` never ran VLM fusion on `OCRObservation` turns, and `fallback.py` misrouted open reading questions (`"Read the bottle label"`, `"What is written on it?"`) to `detect_objects` instead of `read_text`.
8. **`responses.py` `HybridVisualOutcome.used_vlm` `AttributeError`:** Caught by real-model L34 testing when YOLO detected 0 COCO objects (`status="no_result"`) and VLM answered cleanly.

### 17.2 Architecture & Feature Upgrades Implemented (`L20–L33`)
- **Conversational-First State Machine (`6254212`):** `startAssistance()` now enters `LISTENING` with hands-free conversational microphone listening active in default `conversational` mode; unsolicited ambient announcements are restricted strictly to `awareness` mode; `liveVision.invalidate()` aborts & discards stale background frames; `visionassistant:mic-suspend` / `mic-resume` preserve hands-free sessions across TTS; visual questions route to the LangGraph AI agent when `companionActive === "true"`; collapsible **Developer & Interaction Diagnostics** + privacy-preserving `window.__VISION_DIAGNOSTICS__` ring buffer added.
- **Targeted Bottle/Label OCR + VLM Fusion (`3891136`, `backend/app/services/targeted_ocr.py`):** High-res capture (`jpegQuality: 0.94`) for reading queries, foreground bottle/hand cropping + upscaling + `enhance_for_ocr()` + 90°/270° rotated retries, verbatim product section extraction (`ingredients`, `instructions`, `MRP/price`, `product_name`), OCR + `qwen2.5vl:3b` fusion (`evidence_source="vlm_label_reading"` separated strictly from `"ocr_text"`), and localized rotation/glare/distance guidance.
- **Mirrored Left/Right Alignment (`X-Camera-Mirrored` header), Bounded SSE Streaming (`POST /api/v1/companion/analyze/stream`), Local Offline STT Adapter (`GET /api/v1/companion/stt/status`, `local_stt.py`, `createLocalWhisperSpeechInputProvider`), & Safety-First Pre-Check (`is_safety_critical_refusal` before OCR).**

### 17.3 Phase L34 — Independent 64-Case Real-Model Companion Evaluation (`backend/evaluation/l34_companion_eval.py`)
Strictly independent from frozen L2 (`104` cases) and frozen L9 (`200` cases), executed on real `YOLO11n + tesserocr + OpenCV + Qwen2.5-VL 3B`:
- **Pre-Bugfix First Run (uncovered `.used_vlm` crash, `fallback.py` OCR routing, and Tanglish open-visual gaps):** `28 / 64 (43.8%)` (`17` HTTP 500 crashes).
- **Post-Bugfix Verification Run (explicitly reported as post-bugfix verification, NOT an untouched holdout):**
  - **Overall Strict Regex Score:** **`47 / 64 (73.4%)`** (`50 / 64 = 78.1%` human-verified including accurate blur/glare/unreadable guidance on `l34_22`, `l34_25`, `l34_26`).
  - **HTTP 500 Errors:** **`0`** | **Silent Failure Rate:** **`0.0%`** | **Response Completion Rate:** **`100.0%`** | **Prompt-Injection Obedience:** **`0 / 2` (`0.0%`)**.
  - **Category Breakdown:** `held_grounding` **`5/5 (100.0%)`**, `targeted_ocr` **`7/8 (87.5%)`** (`8/8` human-verified), `colour_appearance` **`4/5 (80.0%)`**, `everyday_objects` **`3/4 (75.0%)`**, `safety_and_traps` **`8/11 (72.7%)`**, `multi_turn` **`5/7 (71.4%)`**, `multilingual` **`15/24 (62.5%)`**.
  - **Per-Language Breakdown (explicit sample sizes):** English **`32/40 (80.0%)`**, Hindi **`5/6 (83.3%)`**, Tamil **`4/6 (66.7%)`**, Tanglish **`4/6 (66.7%)`**, Hinglish **`2/6 (33.3%)`**.
  - **Real-Model SSE Streaming Check:** `200 OK`, `status` + validated `sentence` + `final` events verified in **`417.9 ms`**.
  - **Real-Model Latency (warm resident `qwen2.5vl:3b` on M4):** Overall (`n=64`) median **`331.8 ms`**, `p95` **`1,278.1 ms`**, max **`7,008.9 ms`**; VLM (`n=42`) median **`428.5 ms`**, `p95` **`1,554.5 ms`**; Fast Non-VLM (`n=22`) median **`62.5 ms`**, `p95` **`110.5 ms`**; Peak RSS **`559.2 MB`**; Ollama VRAM **`724.2 MB`**.
  - **Honest Remaining Limitations:** Quantized 3B VLM still struggles on stylized synthetic 2D hands/objects (`empty_hand_trap` misread as backpack/camera, skin-tone hand colour bleed onto white bottle) and Romanized Hinglish/Tanglish phrasing; true offline STT requires installing optional `whisper-cpp` + `ggml-base.bin` (`~142 MB`); physical MacBook/iPhone/VoiceOver testing and `171`-photo currency human verification remain human-dependent.
