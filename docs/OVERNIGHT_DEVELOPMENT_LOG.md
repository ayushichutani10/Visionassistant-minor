# VisionAssistant — Overnight Autonomous Development Log

**Branch:** `feat/ai-agent-development`
**Starting Checkpoint:** `0346073781e54571358c4ca233d647dd2890d8cd` (`feat: harden native inference lifecycle and cross-route admission control`)
**Machine:** Apple Silicon M4, macOS 15.7.9 arm64, Python 3.11.18 (CPU-only ML)
**Verified Protected Model:** `ml/models/yolo11n.pt` SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`

---

## Milestone 1: Phase E2 — Backend Refinement and Reproducibility (`E2.1`–`E2.6`)

* **Starting checkpoint:** `0346073781e54571358c4ca233d647dd2890d8cd` (clean tree, synced with `origin/feat/ai-agent-development`).
* **Implementation summary:**
  * **E2.1:** Added `backend/constraints-macos-arm64-py311.txt` pinning `78` verified runtime + dev/test packages across core runtime (`50`), agent runtime (`24`), and dev/test (`4`), excluding `pip` and unrelated `.venv` package `pi-heif==1.4.0`. Documented bundled `tesserocr==2.13.0` (`libtesseract 5.5.4` / `libleptonica 6.0.0`) wheel linkage and `tessdata_fast` prerequisites.
  * **E2.2:** Added `backend/app/agent/dependencies.py` (`AgentDependencyError`, `missing_agent_dependencies`, `ensure_agent_dependencies`) and integrated fail-fast startup guards into `create_app()` and `lifespan()` prior to `_warmup_models()`. Verified core-only `.venv` remains functional when `AGENT_ENABLED=false` and aborts cleanly with path-free guidance when `AGENT_ENABLED=true`.
  * **E2.3:** Removed disabled currency advertising from `ROUTER_GUIDANCE` in EN/HI/TA, added Hindi/Tamil `unsupported_language` guidance, implemented RFC 9110 `parse_accept_language()`, improved missing-image (`422 missing_image` on agent analyze), empty-image (`422 empty_image`), media-type (`415 media_type`), upload error, and overload (`execution_busy` -> `service_busy`) localization while preserving verbatim OCR `source` segments.
  * **E2.4:** Implemented single-pass `validate_and_load_image()` + `preprocess_image(..., decoded=...)` + zero-copy `_fit_size()` resizing, preserving all validation, EXIF, RGB, quality, ownership, and lease protections.
* **Files changed:**
  * `backend/constraints-macos-arm64-py311.txt` (new)
  * `backend/app/agent/dependencies.py` (new)
  * `backend/app/main.py`
  * `backend/app/language.py`
  * `backend/app/analyze.py`
  * `backend/app/agent/uploads.py`
  * `backend/app/agent/api.py`
  * `backend/app/agent/responses.py`
  * `backend/app/services/image_validation.py`
  * `backend/app/services/preprocessing.py`
  * `backend/app/agent/image_context.py`
  * `backend/tests/test_startup_and_constraints.py` (new)
  * `backend/tests/test_multilingual_accessibility.py` (new)
  * `backend/tests/agent/test_accessibility_localization.py` (new)
  * `backend/tests/test_preprocessing.py`
  * `docs/AGENT_ENGINEERING_E2.md` (new)
  * `docs/AGENT_DEVELOPMENT_ROADMAP.md`
  * `docs/OVERNIGHT_DEVELOPMENT_LOG.md` (new)
* **Defects encountered & fixed:**
  1. Initial `ormsgpack` pin typo (`1.13.0` vs `1.13.1`) caught by programmatic closure verification against installed metadata; fixed.
  2. Initial `service_busy` copy change and legacy English 413 copy broke 7 existing exact-string assertions in `test_analyze.py`; restored baseline legacy assertions while keeping agent overload (`execution_busy` -> `service_busy`) and HI/TA localization fixed.
  3. Pillow `ImageFile.close()` on grayscale PNGs closed the caller's `BytesIO` stream when `opened.fp` remained attached; fixed by detaching `fp = None` after `load()` and using `with Image.open(file)` on the standalone path.
* **Tests executed & actual results:**
  * Full backend + agent suite (`~/.venvs/visionassistant-agent`): **`1,155 passed` in `16.01 s`** (`0` failures, `0` skips, `0` warnings; `+58` over `1,097` baseline).
  * Core backend suite (`.venv`): **`292 passed` in `4.69 s`** (`0` failures, `0` skips, `0` warnings; `+45` over `247` baseline).
  * `pip check` clean in both environments.
* **Benchmark measurements (E2.4, 5-run median, `.venv`, M4 CPU):**
  * `bus.jpg` (`810x1080`): `10.43 ms -> 6.79 ms` (`-34.9%`, `load_calls: 7 -> 4`, exact quality match).
  * `zidane.jpg` (`1280x720`): `8.73 ms -> 5.70 ms` (`-34.7%`, `load_calls: 7 -> 4`, exact quality match).
  * Synthetic `2400x1800` JPEG / PNG / WebP / EXIF-6: `-12.9%` / `-15.0%` / `-21.2%` / `-12.2%`, exact quality match.
* **Commit & push status:** Pending E2 commit below.
* **Remaining tasks:** B7 backend integration readiness, B8 real-model end-to-end acceptance, security review, deployment preparation, deferred tracks checklist, final consolidated documentation and morning report.
* **Human-input blockers:** None for E2 (clean-room non-macOS reinstall & native-speaker copy review noted as limitations).

---

## Milestone 2: Phase B7 — Backend & Frontend Integration Readiness

* **Starting checkpoint:** `cd56614996987f80456953d1deea7fe8965befe7` (`feat: improve backend reproducibility accessibility and image processing`).
* **Frontend checkpoint inspected (read-only):** `origin/feat/frontend-development` at `faf38a4` (`feat: implement phase 5.7 unified accessible results and speech coordination`). Branch untouched.
* **Implementation summary:**
  * Verified full compatibility of Vedant's unmodified `api-client.mjs`, `object-detection.mjs`, `ocr.mjs`, `expiry.mjs`, and `currency.mjs` against the live backend (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`) in an isolated Node v22.19.0 check (`health`, `object`, `ocr`, `expiry (hi)`, `disabled currency (ta) 501` all passed).
  * Added `"Accept-Language"` explicitly to `CORSMiddleware` `allow_headers` in `backend/app/main.py` so cross-origin agent requests carrying explicit `Accept-Language` pass CORS preflight cleanly without weakening origin restrictions or credentials policy.
  * Added `backend/tests/agent/test_b7_integration_contract.py` (`6` new contract tests covering CORS preflight with `Accept-Language`, full agent session lifecycle, idempotent retry, `409` stale revision, disabled currency, clear/delete, `401` post-delete, and legacy fallback when `AGENT_ENABLED=false`).
  * Authored comprehensive `docs/B7_FRONTEND_INTEGRATION_HANDOVER.md` and updated `docs/AGENT_FRONTEND_INTEGRATION.md` with complete API contract, readiness behavior, error codes, port alignment note (`8000` vs `8001`), and remaining frontend handover checklist for Vedant.
* **Files changed:**
  * `backend/app/main.py`
  * `backend/tests/agent/test_b7_integration_contract.py` (new)
  * `docs/B7_FRONTEND_INTEGRATION_HANDOVER.md` (new)
  * `docs/AGENT_FRONTEND_INTEGRATION.md`
  * `docs/OVERNIGHT_DEVELOPMENT_LOG.md`
* **Defects encountered:** None.
* **Tests executed & actual results:**
  * `test_b7_integration_contract.py`: `6 passed in 0.30s`.
  * Isolated Node v22.19.0 live check of Vedant's `faf38a4` client modules against real YOLO + OCR backend: `5/5` workflows passed (`health`, `object`, `ocr`, `expiry (hi)`, `disabled currency (ta)`).
  * Full regression verification run prior to commit below.
* **Human-input / joint integration blockers:** Joint device integration (camera/mic/TTS/PWA + agent UI adapter) awaits Vedant's frontend agent client implementation on `feat/frontend-development`; marked pending while backend integration readiness is complete.

---

## Milestone 3: Phase B8 Real-Model Acceptance, Security Audit & Local Deployment Preparation

* **Starting checkpoint:** `da5daf8a8c68b2283af295b276940be8dc5cd35c` (`feat: finalize B7 backend integration readiness and frontend handover`).
* **Implementation & verification summary:**
  * Executed offline real-model B8 acceptance suite (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`, real `ml/models/yolo11n.pt` + real `tesserocr` `eng`/`hin`/`tam`, sockets hard-blocked): **`14/14` Core**, **`16/16` Agent**, **`8/8` Engineering** checks passed (`0` network attempts, peak RSS `573.30 MiB`, startup `13,486.83 ms` cold font cache, warm agent detection `62.31–65.64 ms` HTTP / `52.84–56.02 ms` turn, evidence-based follow-up `5.48 ms` HTTP with `0` extra OCR calls).
  * Found and fixed Pillow 13 `PngImageFile._fp` stream-closure regression in `backend/app/services/image_validation.py` caught while running `ml/scripts/evaluate_currency_camera.py --synthetic`; added 3 format-parametrized regression tests (`JPEG`, `PNG`, `WEBP`) in `backend/tests/test_preprocessing.py` and re-verified `evaluate_currency_camera.py --synthetic` (`PASS`).
  * Corrected B7 example `Result` JSON schema in `docs/B7_FRONTEND_INTEGRATION_HANDOVER.md` to match `api_models.py` verbatim.
  * Completed security/privacy review (zero secrets, zero leaked private images, verified SHA-256 for `ml/models/yolo11n.pt` and OCR weights, zero diff across frozen G2/figures/frontend/ml protected paths).
  * Created local deployment guide (`docs/DEPLOYMENT_LOCAL.md`), single-process loopback startup script (`scripts/run_backend_local.sh`), and full acceptance report (`docs/B8_BACKEND_ACCEPTANCE_REPORT.md`).
* **Files changed:**
  * `backend/app/services/image_validation.py`
  * `backend/tests/test_preprocessing.py`
  * `docs/B7_FRONTEND_INTEGRATION_HANDOVER.md`
  * `docs/B8_BACKEND_ACCEPTANCE_REPORT.md` (new)
  * `docs/DEPLOYMENT_LOCAL.md` (new)
  * `scripts/run_backend_local.sh` (new)
  * `docs/OVERNIGHT_DEVELOPMENT_LOG.md`
* **Human-input blockers:** Joint B7/B8 device integration awaits Vedant's frontend agent adapter; currency dataset sorting/capture and G2.5.3 human holdout collection remain deferred pending human work.

---

## Milestone 4: Final Consolidated Documentation & Project Handover

* **Starting checkpoint:** `3e73d977e692240ef699cd080b8ecc73341c3b2a` (`feat: complete B8 real-model backend acceptance and local deployment prep`).
* **Implementation summary:**
  * Consolidated full academic minor project technical report in `docs/PROJECT_TECHNICAL_REPORT.md` covering objectives, accessibility problem statement, contributor responsibilities (Ayushi vs. Vedant), system & LangGraph Mermaid architecture diagrams, ML pipelines, security/privacy, dataset provenance, deferred currency & hosted planning tracks, E1/E2 optimizations, automated + B8 real-model test evidence, challenges/solutions, deployment instructions, and known limitations.
  * Updated `docs/AGENT_DEVELOPMENT_ROADMAP.md` with B7 backend readiness and B8 backend real-model acceptance status.
  * Verified all protected artifact hashes (`ml/models/yolo11n.pt` SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, OCR weights, frozen G2/figures/frontend/ml zero-diff), clean `git diff --check`, and final synchronization with `origin/feat/ai-agent-development`.
* **Commit history across overnight session:**
  1. `0346073781e54571358c4ca233d647dd2890d8cd` — Starting E1 checkpoint
  2. `cd56614996987f80456953d1deea7fe8965befe7` — Phase E2 (`feat: improve backend reproducibility accessibility and image processing`)
  3. `da5daf8a8c68b2283af295b276940be8dc5cd35c` — Phase B7 (`feat: finalize B7 backend integration readiness and frontend handover`)
  4. `3e73d977e692240ef699cd080b8ecc73341c3b2a` — Phase B8 (`feat: complete B8 real-model backend acceptance and local deployment prep`)
  5. Final documentation commit (below).
* **Final human-input blockers / deferred items:**
  * Vedant's frontend `/api/v1/agent/*` adapter & joint device accessibility tests (B7/B8).
  * Ayushi's human visual sorting/capture of banknote photos + calibration/holdout before enabling currency recognition.
  * External human multilingual holdout collection/adjudication (G2.5.3) before any G2.6 hosted pilot.


---

## Final Product Engineering & Accessibility Mission (`feat/full-integration`, Phases R1–R14 & J)

- **Starting checkpoint:** `c972f7e` on `feat/full-integration` (`Visionassistant-integration`)
- **Implemented:**
  - **R7 & R8 (Backend):** `backend/app/services/visual_intelligence.py` (confidence tiering `>= 0.65` / `>= 0.68` for confusable handheld COCO classes, honest EN/HI/TA uncertainty phrasing, `BroadVisualVerifier` adapter protocol), wired into `localized_responses.py` and `agent/responses.py`; expanded R8 natural queries in `query_rules.py` and `followups.py`; added `backend/tests/agent/test_visual_intelligence_and_r8.py` (`13` tests).
  - **R2–R6, R9, J (Frontend):** Created `frontend/speech-service.mjs`, `frontend/auto-capture.mjs`, `frontend/live-vision.mjs`, `frontend/assistant-controller.mjs`; redesigned `frontend/index.html`, `frontend/styles.css`, `frontend/assistant.mjs`, `frontend/voice.js`, and `frontend/manifest.json` around a calm, mobile-first Voice First primary screen with progressive disclosure (`<details id="manual-tools-disclosure">`), Audio On by default in Voice First mode, Quick Accessible Setup, and PWA `?launch=voice` / `?launch=live` shortcuts; added `docs/MOBILE_ACCESSIBILITY_GUIDE.md` and `frontend/tests/accessibility-companion.test.mjs`.
  - **R10 & R14 (Currency & Docs):** Verified all `171` originals untouched (`0` reviewed yet, `2` missing classes: `2000` out-of-scope + `background`, low counts `< 15` on `₹20`/`₹50`/`₹100`); expanded `docs/PROJECT_TECHNICAL_REPORT.md` Section 12 with literature comparison, Mermaid state machine, hybrid VLM evaluation, failed approaches, and live M4 CPU metrics.
- **Verified Counts:**
  - Backend + Agent (`~/.venvs/visionassistant-agent`): **`1,208 passed, 0 failed`**
  - Core Backend (`.venv`): **`295 passed, 0 failed`**
  - Frontend Unit + Voice-Agent + Companion (`node --experimental-vm-modules --test`): **`106 passed, 0 failed`**
  - Currency ML (`Visionassistant-currency`, `ml/tests`): **`31 passed, 0 failed`**
  - Real-model Live Vision benchmark: `1.81 s` warmup, `41 ms` avg YOLO frame, `43 ms` Hinglish analyze, `4 ms` follow-up, `559.19 MiB` RSS.
- **Human-Input Blockers:** Physical microphone/speaker/camera/VoiceOver/iPhone testing, human review of `171` currency photographs, and independent G2.5.3 multilingual holdout.


---

## Autonomous Overnight Mission K0–K30 Ledger (`feat/full-integration`)

- **K0 Baseline Push:** Pushed verified `feat/full-integration@e1b0ed7` (`git push -u origin feat/full-integration`) and `feat/currency-recognition@57540c9` to GitHub (`main` untouched at `babe19b`).
- **K1 Real Chrome Browser Testing:** Verified live `http://127.0.0.1:5500` + `http://127.0.0.1:8000` using isolated headless Chrome CDP (`0` console errors, `0` JS exceptions, `0` failed requests, `0` HTTP/CORS errors, desktop `1280x800` & iPhone 16 `390x844` zero overflow, real PNG screenshots saved). Discovered & fixed `"What can you do?"` help response (`capabilities` copy instead of generic `choose`).
- **K2–K3, K6–K7, K14, K18–K19, K28 (Commit `53123c8`, pushed to `origin/feat/full-integration`):** Added speech volume & preferred voice selection, continuous follow-up listening with anti-loop guard, Screen Wake Lock, Live Vision 2.0 appearance/disappearance diffing & verbosity modes, camera lens obstruction detection & bounding-box directional guidance, personalized companion settings (`visionassistant.companion`), emergency `Escape` instant stop, and opt-in foreground `"Hey Vision"` wake-word prototype (`frontend/wake-word.mjs`). Verified `107/107` frontend tests.
- **K4–K5, K8–K11 (Commit `b0619d6`, pushed to `origin/feat/full-integration`):** Added image-relative object sizing & OCR-assisted detailed scene descriptions (`visual_intelligence.py`), lightweight OCR contrast/sharpening helper & verbatim product label section extraction (`product_ocr.py`), FSSAI relative `"from packaging"` / `"from date of packaging"` expiry matching (`expiry_dates.py`), and capability help replies (`responses.py`). Verified `1,222/1,222` backend & agent tests (100% frozen G2.2 benchmarks preserved).
- **K15–K17, K24, K26–K30:** Hardened `scripts/run_full_app_local.sh` with model/port/readiness preflight checks, added non-intrusive Capacitor native mobile blueprint (`mobile/`), updated `PROJECT_TECHNICAL_REPORT.md` Section 13 feature matrix, re-ran full acceptance + final Chrome CDP verification, and synchronized to `origin/feat/full-integration`.
- **Continuation Instructions:** Start at `feat/full-integration` HEAD; remaining human-dependent tasks are live Mac/iPhone hardware & VoiceOver walk-through, reviewing the `171` self-captured currency photographs, and optional G2.5.3 human multilingual holdout collection.


---

## Phase L1 — Critical Real-World Intelligence & Live Camera Workspace Ledger (`feat/full-integration`)

- **L1.1–L1.6 Backend Contextual Visual Intelligence (Commit `d83598b`, pushed to `origin/feat/full-integration`):** Diagnosed all 6 physical MacBook webcam failures; implemented 9-category semantic visual query routing (`visual_query.py`), OpenCV skin-contour hand localization + non-holdable class filter + HSV colour analysis (`hand_localization.py`), modular loopback-only local VLM adapter (`vlm_provider.py` supporting `ollama pull moondream` / `qwen2.5vl:3b`, disabled offline by default), hybrid contextual orchestrator (`hybrid_visual.py`), and backward-compatible `Result` evidence fields (`bounding_box`, `image_size`, `focus_region`, `hand_regions`, `model_used`, `query_category`). Verified `1,228/1,228` backend+agent tests.
- **L1.7–L1.10 Live Camera Workspace, Voice Retry, Real-Model Eval & Chrome CDP Polish (current commit on `feat/full-integration`):**
  - Redesigned primary workspace into responsive 2-column desktop (`>= 880px`) / stacked mobile layout (`index.html`, `styles.css`, `assistant.mjs`, `camera-overlay.mjs`) showing live camera preview automatically on Start Assistance, real model bounding boxes + dashed hand regions + amber focus region (with front-facing mirror X-inversion), analysed still frame & thumbnail + timestamp, model/tool metadata, user transcript, and expandable conversation history.
  - Fixed macOS `speechSynthesis.cancel()` 1-tick mic race in `voice.js`, prevented background Live Vision from overwriting direct user answers, added fresh-frame capture priority for direct visual questions, filtered non-holdable COCO classes (`traffic light`, `bus`, etc.) from held-object candidates, added dark-lighting held-object guidance, and tightened `"Where is the tie?"` and `"cross the road"` routing while preserving 100% of frozen G2.2 benchmarks.
  - Real-model L1.10 evaluation (`17/17` scenarios on real YOLO11n + real Tesseract + OpenCV): `917.2 ms` startup warmup, `553.7 MB` peak RSS, `20.1–41.3 ms` warm latency.
  - Real headless Chrome CDP verification (`1280x800` desktop & `390x844` iPhone 16 on isolated ports `8011`/`5511`): `0` console errors, `0` JS exceptions, `0` HTTP errors, `0` horizontal overflow, real bounding-box overlay & collapse toggle verified, BEFORE/AFTER screenshots visually inspected.


---

## Phase L2 — General-Purpose Visual Intelligence Ledger (`feat/full-integration`)

- **L2.1 Storage-Safe VLM Downloads & Head-to-Head Benchmark:** Downloaded `moondream:latest` (`1.7 GB`) and `qwen2.5vl:3b` (`3.2 GB`) via local Ollama for head-to-head evaluation, kept winning `qwen2.5vl:3b`, and removed only the rejected `moondream:latest` eval weights afterward to preserve **`16 GB` (`15 GiB`) free storage** (`>= 15 GB` maintained; pre-existing `qwen2.5-coder:7b` and `nemotron-3-super:cloud` untouched). Head-to-head 24-case real benchmark proved `qwen2.5vl:3b` (`87.5%` human-verified, `0%` trap hallucination, `798.2 MB` VRAM) decisively outperformed `moondream` (`12.5%`, empty on eyeglasses/stain/panel even with bare prompts).
- **L2.2–L2.5 Core VLM Integration & Conversational Memory (Commit `86ca55b`, pushed to `origin/feat/full-integration`):** Upgraded `vlm_provider.py` (`VLM_PROVIDER=auto`, single-flight semaphore, `/api/chat`, sentence-level prompt-injection/safety sanitizer), `visual_query.py` (`general_visual_qa`, pronoun follow-ups), `hybrid_visual.py` (hybrid YOLO+OCR+OpenCV+VLM orchestration), `sessions.py` & `graph.py` (4-turn bounded visual conversation memory cleared on `clear`/`delete`/TTL), `api.py` (`vlm_enabled`, `vlm_model`), `assistant.mjs`, and `run_full_app_local.sh`. Verified `1,234/1,234` backend+agent tests and `112/112` frontend tests.
- **L2.6 104-Case Real-Model Evaluation & Final Refinement (current commit on `feat/full-integration`):** Created reproducible `backend/evaluation/l2_visual_eval.py` covering all 11 visual accessibility categories (`95/104 = 91.3%` real-model accuracy, `8.7%` trap rate across 23 traps, `0/5` prompt-injection obedience, `77.7 ms` median fast path, `1,214.4 ms` median VLM path, `513.0 MB` peak backend RSS). Root-caused and fixed `t01` YOLO non-holdable hint leakage into VLM held-object prompts, re-ran full regressions across all 4 suites + Chrome CDP + protected artifact verification, and pushed to `origin/feat/full-integration`.


---

## Phases L3–L19 — Autonomous Product Engineering, Independent 200-Case Evaluation & Ecosystem Readiness (`feat/full-integration`)

- **Milestone 1 (`096f0d3`, pushed):** Implemented `visual_memory.py` (bounded 6-turn memory, `frame_id`/`captured_at`/`evidence_source`, multi-object reference resolution), `image_quality.py` (blur/dark/glare/obstruction/mirrored edge-cutoff framing guidance), `visual_query.py` (`frame_policy`, `multilingual_visual_gloss`), `vlm_provider.py` (`keep_alive="10m"`, `num_ctx=2048`, short-TTL SHA-256 duplicate cache, safe sentence streaming), and L3.1 `q04` blurry-over-bright fix. Verified `1,238/1,238` backend+agent tests.
- **Milestone 2 (`0c8cecc`, pushed):** Implemented `frontend/speech-input.mjs` (modular provider contract declaring `isOfflineCapable: false` for browser Web Speech, EN/HI/TA interruption/rate/mode parser), `frontend/object-tracker.mjs` (conservative `"outside_view_possible"` wording & object search), 3 awareness modes (`quiet`, `conversational`, `awareness`), and `#workspace-evidence-source` / `#workspace-frame-id` provenance UI. Verified `116/116` frontend tests.
- **Milestone 3 (`dafe73f`, pushed):** Implemented `backend/tests/agent/test_l11_security_and_failures.py`, `backend/app/services/wearable_adapter.py` (`MockWearableAdapter`, privacy LED enforcement, `BatteryAwareScheduler`), `frontend/device-providers.mjs` (launch params, honest iOS/Android capability detection, haptics, experimental foreground wake-phrase matcher, simulated wearable providers), `scripts/health_check.py`, `scripts/run_full_app_local.sh` multi-mode launcher, `README.md`, and Phases L13–L19 documentation (`MOBILE_AND_WEARABLE_ARCHITECTURE.md`, `HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md`, `ACCESSIBILITY_USER_GUIDE.md`, `FUTURE_ROADMAP.md`, `PORTFOLIO_SUMMARY.md`). Verified `1,246/1,246` backend+agent, `295/295` core backend, `120/120` frontend, `31/31` currency ML, `health_check.py --require-vlm`, and headless Chrome CDP (`0` console/JS/HTTP errors).
- **Milestone 4 (Final Commit on `feat/full-integration`):** Executed `backend/evaluation/l9_independent_eval.py` across 200 real-model local `qwen2.5vl:3b` cases (`104/200 = 52.0%` strict raw envelope score, **`161/200 = 80.5%`** answer-accurate after uncovering a real production bug where `responses.py` left `status="no_result"` on `55` accurate non-COCO VLM answers; `100%` completion rate; `1,237 ms` median VLM / `89.1 ms` median fast path; `521.4 MB` peak RSS). Fixed the `status="completed"` VLM envelope bug in `backend/app/agent/responses.py` with unit regression test, updated `PROJECT_TECHNICAL_REPORT.md` Section 16, re-verified all regression suites + protected hashes + `>= 15 GB` free storage, and pushed to `origin/feat/full-integration`.


---

## Phases L20–L35 — Conversational Priority Repair, Targeted Bottle OCR & Companion Verification (`feat/full-integration`)

- **Milestone 1 (`6254212`, pushed):** Fixed all frontend L20–L21 physical interaction root causes (`startAssistance()` enters `LISTENING` in default `conversational` mode; Live Vision restricted to `awareness` mode with generation-token invalidation; `mic-suspend`/`mic-resume` prevent TTS from killing hands-free listening; visual questions route to the LangGraph agent when companion is active; added collapsible Developer & Interaction Diagnostics + `window.__VISION_DIAGNOSTICS__`). Verified `123/123` frontend tests.
- **Milestone 2 (`3891136`, pushed):** Implemented `targeted_ocr.py` (bottle/hand crop + `enhance_for_ocr` + 90°/270° rotation retry + verbatim section extraction + OCR/VLM label fusion), `local_stt.py` + `GET /api/v1/companion/stt/status` + `createLocalWhisperSpeechInputProvider`, `POST /api/v1/companion/analyze/stream` bounded SSE sentence streaming, `X-Camera-Mirrored` left/right alignment, and `is_safety_critical_refusal` deterministic pre-OCR safety guard. Verified `1,250/1,250` backend+agent, `295/295` core backend, `123/123` frontend, `31/31` currency ML, and headless Chrome CDP (`0` console/JS/HTTP errors).
- **Milestone 3 (Final Commit on `feat/full-integration`):** Built and executed independent 64-case real-model benchmark `backend/evaluation/l34_companion_eval.py`. First run (`28/64`) caught 3 genuine production bugs (`HybridVisualOutcome.used_vlm` `AttributeError` causing HTTP 500 on `no_result` VLM turns, `fallback.py` misrouting bottle reading queries to `detect_objects`, and Tanglish/Hinglish open-visual gaps). Fixed all 3 bugs with unit regression coverage (`1,251/1,251` passing), re-verified L34 (`47/64 = 73.4%` strict / `50/64 = 78.1%` human-verified, `0` HTTP 500, `0%` silent failures, `0/2` prompt-injection obedience, `5/5` held grounding, `7/8` targeted OCR, `331.8 ms` median latency, `417.9 ms` SSE streaming), added `docs/TROUBLESHOOTING.md`, updated `README.md` & `PROJECT_TECHNICAL_REPORT.md` Section 17, verified protected artifacts & `>= 15 GB` free storage, and pushed to `origin/feat/full-integration`.
