# Phase E1 Engineering Report — Native Inference Lifecycle, Bounded OCR Cache and Cross-Route Admission Control

## 1. Executive Summary and Scope

Phase E1 (`E1.1`–`E1.7`, built on verified checkpoint `d5888f6f257eae27cf4b64b9bfa6d40f850fa333`) resolves the core backend runtime reliability and contention bottlenecks identified in the G2.5.3 Engineering Readiness Audit (**ENG-1** and **ENG-4** within documented single-process scope) without modifying public API compatibility, frontend files, ML weights, dependencies, or frozen research artifacts.

* **Currency recognition remains disabled** (`CURRENCY_ENABLED=false`, excluded from `EXECUTABLE_TOOLS`).
* **Public HTTP agent planning remains strictly deterministic** (`cloud_planning: false`).
* **Unchanged execution deadlines:** `15.0 s` turn/execution limit, `5.0 s` detection timeout, `6.0 s` OCR timeout, `1.0 s` expiry processing timeout, and `2` native inferences per agent turn.

## 2. Original Engineering Problems and Baseline Measurements

Prior to Phase E1 (measured offline on Apple Silicon M4, `macOS-15.7.9-arm64`, Python `3.11.18`, local `ml/models/yolo11n.pt` + `ultralytics/assets/bus.jpg`, CPU):

1. **YOLO cold-start exceeded the `5.0 s` detection timeout:** Lazy `import torch` (`1,300.16 ms`), `from ultralytics import YOLO` (`13,638.31 ms` with an empty `MPLCONFIGDIR`/`YOLO_CONFIG_DIR` font cache; `447.95 ms` with a warm disk cache), weight load (`50.70 ms`), and first `model.predict()` (`1,473.89 ms`) totaled **`16,463.06 ms`** (`2,663.47 ms` warm disk cache) inside the first live request, causing deterministic `504 tool_timeout` failures on `/api/v1/agent/analyze` while warm inference required only `~61.5 ms`.
2. **Single-reader OCR thrashing:** `ocr._reader` cached only one `PyTessBaseAPI` language tuple; alternating profiles reloaded `.traineddata` from disk (`217.76 ms` vs. `89.00 ms` on `bus.jpg`) without explicit `End()` cleanup.
3. **Unowned global `WorkerPool`:** FastAPI `lifespan()` never retired `SHARED_WORKERS`, and shutting down the module singleton poisoned subsequent `create_app()` lifespans.
4. **Unbounded cross-route contention:** Legacy `POST /api/v1/analyze` ran on AnyIO's 40-thread pool without admission limits, contending for the same global `detection._model_lock` and OCR readers as `/api/v1/agent/analyze`.

## 3. Architecture and Lifecycle Changes

```mermaid
flowchart TD
    L["FastAPI lifespan()"] -->|"MODEL_WARMUP=true\n(off event loop)"| W["detection.warmup() + ocr.warmup()"]
    L -->|"AGENT_ENABLED=true"| R["App-owned Runtime\n(MemorySessions + WorkerPool(2))"]
    P1["POST /api/v1/analyze\n(Legacy)"] -->|"acquire_bounded()\n50 ms / <=4 waiters"| A["NATIVE_ADMISSION\n(Leaf Lock)\nOCR: 2 total / 1 legacy\nDetection: 1 total / 1 legacy"]
    P2["POST /api/v1/agent/analyze\n(Agent)"] --> R -->|"try_acquire()\n0 ms non-blocking"| A
    A -->|"ocr"| O["Bounded OCR Cache\nMAX_CACHED_READERS = 4\nMAX_LIVE_READERS = 6"]
    A -->|"detection"| D["YOLO11n Singleton\n(_model_lock, is_loaded / is_warmed)"]
    H["GET /health/ready &\nGET /api/v1/agent/capabilities"] -.->|"Passive lock-free\nboolean reads"| D
    H -.->|"Passive lock-free\nboolean reads"| O
```

### 3.1 Configurable YOLO and OCR Startup Warm-Up (`E1.1`, `E1.3`)
* **Configuration:** `MODEL_WARMUP` in `backend/app/config.py` (`Settings.model_warmup`, default `False` for lightweight unit tests; set `MODEL_WARMUP=true` for live server operation, documented in `.env.example`).
* **Off-event-loop execution:** When `MODEL_WARMUP=true`, `lifespan()` runs `_warmup_models()` via `asyncio.to_thread()` before serving requests:
  * `detection.warmup()` acquires `_model_lock`, loads local `ml/models/yolo11n.pt` (never downloading), and runs one synthetic `640x640` RGB `predict()` using production `device`, `conf`, `max_det`, `save=False`, and `verbose=False`. Tracks `is_loaded()` separately from `is_warmed()`.
  * `ocr.warmup()` initializes **only** the default configured `OCR_LANGUAGES` profile into the bounded cache (not every possible language combination).
* **Safe failure handling:** Missing weights or initialization errors log only sanitized exception class names (zero filesystem paths or raw exception messages) and mark warm-up `"failed"` without crashing startup.

### 3.2 Readiness Endpoint and Capability Semantics (`E1.2`, `E1.3`)
* `GET /health` is preserved unchanged (`200`, `{"status": "ok", "version": "0.1.0"}`).
* `GET /api/v1/agent/capabilities` adds `detector_warmed: bool` alongside all existing fields (`currency: false`, `cloud_planning: false`).
* `GET /health/ready` reads passive, lock-free state without loading models or waiting on inference locks:
  * **`MODEL_WARMUP=true`:** Returns HTTP `200` (`status: "ready"`, `ready: true`) only when `warmup_status == "ready" and detector_warmed and ocr_reader_warmed`; returns HTTP `503` (`status: "not_ready"`, `ready: false`) while `"warming"` or after `"failed"`.
  * **`MODEL_WARMUP=false`:** Preserves lazy loading (`200`, `warmup_status: "skipped"`, honest `detector_warmed: false`, `ocr_reader_warmed: false`).
* **Historical warm-up vs. current cache residency:** `ocr.is_warmed()` reports `_has_loaded_readers and _ocr_warmed`. If the default warmed OCR profile is later evicted by normal LRU traffic while `4` other profiles remain cached, `GET /health/ready` remains `200 ready` so healthy live servers stay in rotation; explicit `ocr.close_readers()` clears `_has_loaded_readers` and resets `ocr_reader_warmed` to `false`.

Example `GET /health/ready` (`MODEL_WARMUP=true`, ready, HTTP `200`):
```json
{
  "status": "ready",
  "ready": true,
  "warmup_enabled": true,
  "warmup_status": "ready",
  "detector_loaded": true,
  "detector_warmed": true,
  "ocr_reader_loaded": true,
  "ocr_reader_warmed": true,
  "agent_enabled": true,
  "version": "0.1.0"
}
```

### 3.3 Bounded Multilingual OCR Reader Cache (`E1.3`, `E1.4`, `E1.6`)
* **Key:** `(settings.model_dir.expanduser().resolve(), tuple(settings.languages))` — normalizes paths, preserves exact language ordering (`("en", "hi") != ("hi", "en")`), and shares readers across post-inference `confidence` thresholds.
* **Bounds:** `MAX_CACHED_READERS = 4` (LRU `OrderedDict`) and `MAX_LIVE_READERS = 6` (total cached + retired-in-use + currently-closing native `PyTessBaseAPI` instances).
* **Exact-once cleanup & lease safety:** Each `_ReaderEntry` serializes native inference on its own `infer_lock` while holding `in_use += 1`. Retired entries with `in_use > 0` defer `End()` until `_release_entry()` drops `in_use` to `0`. `_finish_ending()` invokes `End()` outside `_cache_lock` and decrements `_live_readers` **only after `End()` completes**. If all `6` live readers are active/closing, new uncached profiles fail fast with `OCRReaderCapacityError` (zero deadlock, zero indefinite wait).
* **Process-scoped ownership:** Global `ocr.close_readers()` is intentionally not called on individual app shutdown so one app cannot retire readers actively used by another app or legacy `/api/v1/analyze`.

### 3.4 Application-Owned Worker Lifecycle (`E1.4`)
```mermaid
stateDiagram-v2
    [*] --> Open: Runtime creates WorkerPool(2)
    Open --> Closing: Runtime.close() / shutdown(wait=False, cancel_futures=True)
    Closing --> Closing: Active native calls retain image lease + admission permit
    Closing --> Drained: Last finish_lease() runs (outstanding == 0)
    Drained --> [*]
```
* Each enabled FastAPI `Runtime` owns its own `WorkerPool(max_workers=2)` propagated through `Runtime -> MemorySessions -> _run_agent -> Turn -> _execute -> ExecutionEngine`. `SHARED_WORKERS` remains only as the fallback for direct internal callers.
* `WorkerPool.shutdown()` sets `_closed = True` under `self._lock`, releases `self._lock`, and calls `self._executor.shutdown(wait=..., cancel_futures=...)` outside `self._lock`. Post-shutdown submissions immediately return `None` (`agent_disabled`).
* One-shot `finish_lease()` attached via `future.add_done_callback(...)` outside `self._lock` guarantees image leases, admission permits, and `outstanding` counts release **exactly once** whether a future finishes, raises, or is cancelled while queued.

### 3.5 Cross-Route Admission Control (`E1.5`, `E1.6`)
* `backend/app/services/admission.py` provides process-wide `NATIVE_ADMISSION` using a strict leaf lock (`NativeAdmission._lock` / `Condition`), never nested with `ocr._cache_lock`, `entry.infer_lock`, or `detection._model_lock`:
  * **OCR (`ocr`, legacy `expiry`, agent `read_text`):** `2` total process-wide, `1` legacy max (`1` permit preserved for agent progress under legacy OCR saturation).
  * **Detection (legacy `object`, agent `detect_objects`):** `1` total process-wide, `1` legacy max (matches Ultralytics' serialized `_model_lock` without blocking unrelated OCR).
  * **Pure-Python steps (`check_expiry`, disabled `currency`, clarifications):** `0` native permits (prevents nested admission or double-counting).
* **Legacy grace window (`acquire_bounded`):** Legacy `POST /api/v1/analyze` uses `timeout=0.05` (`50 ms`) and `max_waiters=4` strictly at the legacy HTTP boundary to absorb sub-millisecond concurrent bursts without violating the `1` active legacy cap or creating unbounded queues. Agent `WorkerPool.submit()` remains strictly non-blocking (`try_acquire`, `0 ms`) so agent worker threads never sit idle waiting for admission.
* **Localized overload responses:** Legacy overload and `OCRReaderCapacityError` return HTTP `503` `AnalyzeError` (`{"status": "error", "detail": "<EN/HI/TA busy message>"}`); agent overload and `OCRReaderCapacityError` map to `execution_busy` -> HTTP `503` `Result` (`status="unavailable"`).

## 4. Defects Discovered and Resolved During Implementation
1. **E1.4 hanging test (`workers.py` self-deadlock):** Calling `future.add_done_callback(...)` and `self._executor.shutdown(cancel_futures=True)` while holding non-reentrant `self._lock` caused synchronous done-callbacks to re-acquire `self._lock` and deadlock. Resolved by calling both outside `self._lock` after `_closed = True` is published under `self._lock`.
2. **E1.6 native OCR capacity release timing (`ocr.py`):** `_live_readers` was previously decremented before `End()` finished outside `_cache_lock`. Resolved via `_finish_ending()` so capacity is released only after `End()` completes (verified deterministically while `End()` is blocked on an `Event`).
3. **E1.6 legacy burst compatibility regression (`test_concurrent_ocr_and_expiry_keep_their_own_languages`):** Zero-wait legacy `try_acquire()` rejected 5 sub-millisecond concurrent legacy requests in the existing baseline suite. Resolved by `acquire_bounded(timeout=0.05, max_waiters=4)` on legacy `/api/v1/analyze` without modifying any baseline test.

## 5. Final Automated Test Results (`faulthandler_timeout=30`, Offline)

| Suite | Environment | Result | Duration |
| --- | --- | --- | ---: |
| **Full backend & agent suite** (`backend/tests`) | `~/.venvs/visionassistant-agent/bin/python` | **`1,097` passed** (`1,055` baseline + `42` new E1 tests; `0` failures, `0` skips, `0` warnings) | `8.58 s` |
| **Core backend suite** (`backend/tests/test_*.py`, overlapping subset) | `.venv/bin/python` | **`247` passed** (`218` baseline + `29` new core E1 tests; `0` failures, `0` skips, `0` warnings) | `2.22 s` |

## 6. Real Offline HTTP Benchmark Results (Apple Silicon M4)

Executed in `~/.venvs/visionassistant-agent/bin/python` with `MODEL_WARMUP=true`, `AGENT_ENABLED=true`, `AGENT_PLANNER_PROVIDER=deterministic`, `AGENT_CLOUD_ALLOWED=false`, `CURRENCY_ENABLED=false`, `YOLO_OFFLINE=true`, sockets blocked (`0` network attempts), fresh temp `YOLO_CONFIG_DIR`/`MPLCONFIGDIR`, `ultralytics/assets/bus.jpg`, and synthetic printed expiry label (`MFG 15 MAY 2026 / EXP 31 DECEMBER 2030`). *(Note: E1.1 standalone detection, E1.3 synthetic `640x200` OCR cache, and E1.6 HTTP benchmarks use different fixtures and scopes and are reported separately rather than compared directly.)*

* **FastAPI `lifespan` startup (YOLO + default `en,hi` OCR warm-up):** **`7,604.36 ms`**
* **Peak process RSS:** **`567.22 MiB`** | **Timeouts / Overloads / Network attempts:** **`0 / 0 / 0`**
* **Shutdown:** `closed=True`, `outstanding=0`, `drained=True`

| Workflow (First Post-Startup Execution) | HTTP Status | HTTP Latency (`ms`) | Turn / Native Latency (`ms`) | Verified Output |
| --- | :---: | ---: | ---: | --- |
| Agent object detection (`Identify objects`) | `200` | `48.40` | `39.06` (agent turn) | `completed`, `detect_objects`, `bus` + `4` persons |
| Legacy object detection (`mode=object`) | `200` | `39.66` | `32.40` (native) | `ok`, `5` detections |
| Legacy OCR (`mode=ocr`, `en`, first `en` miss) | `200` | `73.83` | `67.29` (native) | `ok`, exact printed text |
| Agent OCR (`Read this label`, cached `en` hit) | `200` | `46.77` | `38.52` (agent turn) | `completed`, `read_text`, `2` speech segments |
| Agent expiry (`When does it expire?`) | `200` | `45.99` | `38.67` (agent turn) | `completed`, `2030-12-31` (`not_expired`) |
| Multilingual Hindi agent OCR (`language=hi`) | `200` | `45.13` | `37.87` (agent turn) | `completed`, `hi`, `["hi", null]` segments |
| Compound agent (`read_text` + `check_expiry`) | `200` | `45.82` | `37.63` (agent turn) | `completed`, `2030-12-31`, `3` speech segments |

* **Warm repeats (`3x`):** Agent detection HTTP `43.67–44.84 ms` (turn `36.23–37.06 ms`); Agent OCR HTTP `45.22–46.59 ms` (turn `37.99–38.61 ms`).

## 7. Protected Artifacts, Security, Limitations and Deployment

* **Protected artifacts verified unchanged against `d5888f6`:** All `14` frozen G2.2–G2.5.3 research and model hashes matched (`ml/models/yolo11n.pt` SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`), `14,715` ML files, `6` architecture figures, `frontend/`, and `backend/requirements*.txt` untouched.
* **Security & privacy:** Session bearer auth, upload/dimension limits, OCR prompt-injection isolation, sanitized error logs/responses (no local paths or raw exceptions), disabled currency, and local-only deterministic HTTP planning remain intact.
* **Known limitations:** (1) Same-profile OCR requests serialize on that profile's `infer_lock`; (2) detection concurrency is `1` under `detection._model_lock` with no guaranteed legacy-vs-agent fairness; (3) admission and sessions are process-local (`--workers 1`); (4) `ThreadPoolExecutor.shutdown(wait=False)` cannot preemptively terminate a permanently hung native C/C++ call (process-level restart required); (5) production-scale load testing and B7 frontend integration remain open.
* **Recommended single-process server command:**
  ```sh
  MODEL_WARMUP=true AGENT_ENABLED=true AGENT_PLANNER_PROVIDER=deterministic \
  AGENT_CLOUD_ALLOWED=false CURRENCY_ENABLED=false \
  LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
  ~/.venvs/visionassistant-agent/bin/python -m uvicorn backend.app.main:app \
    --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
  ```
* **Remaining project milestones:** Phase E2 (constraints lockfile, guidance/error localization, single-pass image decode), B7 (frontend-backend integration), B8 (release verification), and deferred G2.5.3 human holdout collection / G2.6 hosted pilot / currency recognition tracks.
