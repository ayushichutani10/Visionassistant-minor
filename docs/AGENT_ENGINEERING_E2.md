# Phase E2 Engineering Report — Reproducibility, Startup Guard, Multilingual Accessibility and Single-Pass Image Pipeline

## 1. Executive Summary and Scope

Phase E2 (`E2.1`–`E2.6`, built on verified E1 checkpoint `0346073781e54571358c4ca233d647dd2890d8cd`) completes backend reproducibility, startup environment safety, multilingual accessibility consistency, and single-pass image validation/preprocessing without altering ML weights, installed environments, frozen G2 research artifacts, or frontend code.

* **Currency recognition remains disabled** (`CURRENCY_ENABLED=false`) and is no longer advertised as an executable option in spoken guidance.
* **Public HTTP agent planning remains strictly deterministic** (`cloud_planning: false`).
* **All E1 runtime guarantees remain intact** (`MODEL_WARMUP`, `/health/ready`, bounded LRU OCR cache, app-owned `WorkerPool`, and cross-route `NATIVE_ADMISSION`).

## 2. E2.1 — Platform-Specific Dependency Reproducibility

* **Preserved direct requirements:** `backend/requirements.txt` (`11` pins) and `backend/requirements-agent.txt` (`27` additional pins) remain untouched for backward compatibility.
* **Added verified constraints:** `backend/constraints-macos-arm64-py311.txt` pins all `78` runtime and development/test packages verified on Apple Silicon `macOS-15.7.9-arm64` with Python `3.11.18`, grouped cleanly into:
  * **Core runtime (`50` packages):** `9` direct + `41` transitive dependencies.
  * **Agent runtime (`24` additional packages):** `langgraph==1.3.3`, `langsmith==0.16.12`, `langchain-core==1.9.4`, and closure (`httpx==0.29.0` and `httpcore==1.0.9` shared with test `TestClient`).
  * **Development / test (`4` additional packages):** `pytest==9.2.0`, `iniconfig==2.3.1`, `pluggy==1.7.0`, `Pygments==2.21.0`.
* **Excluded unrelated packages:** `pip` and `.venv`-only unrelated package `pi-heif==1.4.0` are excluded.
* **System-level Tesseract prerequisites:**
  * On Apple Silicon macOS arm64, the `tesserocr==2.13.0` wheel bundles `@loader_path/.dylibs/libtesseract.5.5.4.dylib` and `@loader_path/.dylibs/libleptonica.6.0.0.dylib` (verified via `otool -L`). No separate Homebrew `tesseract` binary is required when using this wheel.
  * Building `tesserocr` from source or on other OS/architectures requires system `tesseract`, `leptonica`, and `pkg-config` development headers.
  * All platforms require the official `tessdata_fast` LSTM models (`eng.traineddata`, `hin.traineddata`, `tam.traineddata`) in `OCR_MODEL_DIR` (`ml/models/ocr`).
* **Recommended development environment:** `~/.venvs/visionassistant-agent` (Python `3.11.18` arm64, complete backend + LangGraph agent). Keep `.venv` for core-only verification (`AGENT_ENABLED=false`).
* **Reproducible installation commands (macOS arm64, Python 3.11):**
  ```sh
  # Core-only backend (AGENT_ENABLED=false)
  python3.11 -m pip install -r backend/requirements.txt -c backend/constraints-macos-arm64-py311.txt

  # Complete backend + LangGraph agent (recommended)
  python3.11 -m pip install -r backend/requirements-agent.txt -c backend/constraints-macos-arm64-py311.txt
  ```
* **Verification scope & limitation:** Verified mathematically against both existing environments (`78/78` exact pins in `~/.venvs/visionassistant-agent`, `56/56` project pins in `.venv`, all `Requires-Dist` specifiers satisfied, `pip check` clean in both environments). Fresh clean-install and non-macOS/non-arm64 reproducibility have **not** been executed and are not claimed.

## 3. E2.2 — Startup Environment Guard (`AGENT_ENABLED=true`)

* Added `backend/app/agent/dependencies.py` (`AgentDependencyError`, `missing_agent_dependencies()`, `ensure_agent_dependencies()`).
* **`AGENT_ENABLED=false` (core-only):** Never invokes agent dependency checks or imports LangGraph; `.venv` starts and serves `/health`, `/health/ready`, and `/api/v1/analyze` normally.
* **`AGENT_ENABLED=true` with missing dependencies:**
  * `create_app()` fails fast before registering routes or returning an app instance.
  * `lifespan()` validates dependencies and imports `Runtime` **before** running `_warmup_models()`, preventing wasted ~7.6 s model warm-up and partial initialization.
  * Transitive `ModuleNotFoundError` failures are wrapped into sanitized `AgentDependencyError` messages listing only top-level package names and repository-relative install commands (zero user paths, zero `site-packages` paths).
* **Real `.venv` verification:** Running `AGENT_ENABLED=true .venv/bin/python -B -c "import backend.app.main"` fails immediately with `AgentDependencyError` listing `(missing: langgraph, langsmith)` and actionable install / `AGENT_ENABLED=false` guidance.

## 4. E2.3 — Multilingual Accessibility and Error Localization

* **No advertising of disabled currency:** Removed `"identify currency"` / `"मुद्रा पहचान सकता हूँ"` / `"பணத்தை அடையாளம் காணவும்"` from `ROUTER_GUIDANCE[lang]["options"]` across English, Hindi, and Tamil. Currency-related queries still preserve intent recognition and explain unavailability clearly in all three languages.
* **Complete `ROUTER_GUIDANCE` parity:** Added missing `"unsupported_language"` guidance strings in Hindi and Tamil.
* **RFC 9110 `Accept-Language` parsing:** Replaced naive `header[:2]` slicing with `parse_accept_language()` in `backend/app/language.py`, handling weighted `q=` values, `q=0` exclusions, whitespace, regional subtags (`en-IN`, `hi-IN`, `ta-SG`), tie-breaking order, and non-matching 3-letter ISO tags (`hit`, `tag`) safely across both agent and legacy error handlers.
* **Accessible error & guidance copy:**
  * Agent `POST /api/v1/agent/analyze` missing `image` now returns `422` `missing_image` with clear EN/HI/TA guidance instead of generic `invalid_request`.
  * Empty uploads on agent routes map to `422` `empty_image` with localized guidance; wrong `Content-Type` (`415` `media_type`), malformed multipart (`400` `invalid_multipart`), origin denial (`403` `origin_denied`), and disconnects (`400` `disconnected`) use dedicated accessible localized messages.
  * Agent `compose()` distinguishes `execution_busy` (`service_busy` temporary overload message) and `ocr_weights_unavailable` from generic feature unavailability, and appends available capabilities (without currency) on `unsupported` responses.
  * Verbatim OCR `Segment(kind="source", language=None, text=...)` and typed speech segment semantics are preserved untouched.

## 5. E2.4 — Single-Pass Image Validation and Preprocessing Optimization

* **Before:** Every upload opened the stream 3 times and performed 2 full pixel decodes (`validate_image` called `verify()` then `load()` and discarded the image; `preprocess_image` re-opened, decoded again, copied via `convert("RGB")`, and copied again via `original.copy()` before `thumbnail()`).
* **After:**
  * `validate_and_load_image()` retains full protection (byte limit `413`, empty `422`, format allowlist `JPEG`/`PNG`/`WEBP` `415`, `1..4096` dimension bounds `422`, decompression-bomb guard `422`, structural `verify()`, single full pixel `load()`, and stream pointer detachment `loaded.fp = None` so `Image.close()` never closes the caller's stream).
  * `preprocess_image(..., decoded=decoded)` takes ownership of the decoded image, applies EXIF orientation in-place, avoids redundant RGB copy when already RGB and detached, and resizes directly with `_fit_size()` + `Image.resize(..., LANCZOS, reducing_gap=2.0)` without `original.copy()`.
  * Legacy `analyze.py` explicitly closes `PreprocessedImage` buffers in `finally:`; `TrustedImageContext` preserves single-claim ownership and active lease protection.

### Measured Before-vs-After Latency (`5` runs median, `.venv`, Python `3.11.18`, Apple M4 CPU)

| Fixture | Size (bytes) | Dimensions -> Resized | Pillow `load()` calls (Before -> After) | Median Latency Before (`ms`) | Median Latency After (`ms`) | Change | Quality Match |
| --- | ---: | --- | :---: | ---: | ---: | ---: | :---: |
| `ultralytics/assets/bus.jpg` | `137,419` | `810x1080 -> 810x1080` | `7 -> 4` | `10.43` | `6.79` | **`-34.9%`** | Exact |
| `ultralytics/assets/zidane.jpg` | `50,427` | `1280x720 -> 1280x720` | `7 -> 4` | `8.73` | `5.70` | **`-34.7%`** | Exact |
| Synthetic `2400x1800` JPEG | `251,804` | `2400x1800 -> 2048x1536` | `9 -> 5` | `91.56` | `79.77` | **`-12.9%`** | Exact |
| Synthetic `2400x1800` PNG | `16,739` | `2400x1800 -> 2048x1536` | `10 -> 6` | `103.38` | `87.91` | **`-15.0%`** | Exact |
| Synthetic `2400x1800` WebP | `12,840` | `2400x1800 -> 2048x1536` | `9 -> 5` | `120.48` | `94.97` | **`-21.2%`** | Exact |
| Synthetic `2400x1800` JPEG EXIF-6 | `251,840` | `2400x1800 -> 1536x2048` | `9 -> 5` | `94.04` | `82.60` | **`-12.2%`** | Exact |

*(Python `tracemalloc` peak remained `5.02–5.29 MiB` for standard assets and `24.75 MiB` for `2400x1800` fixtures because NumPy/OpenCV quality assessment dominates Python-traced allocations; eliminated Pillow C-heap decode/copy buffers live outside `tracemalloc`.)*

## 6. E2.5 — Full Acceptance Regression Results

| Suite | Environment | Result | Duration |
| --- | --- | --- | ---: |
| **Full backend & agent suite** (`backend/tests`) | `~/.venvs/visionassistant-agent/bin/python` | **`1,155` passed** (`1,097` baseline + `58` new E2 tests; `0` failures, `0` skips, `0` warnings) | `16.01 s` |
| **Core backend suite** (`backend/tests/test_*.py`) | `.venv/bin/python` | **`292` passed** (`247` baseline + `45` new core E2 tests; `0` failures, `0` skips, `0` warnings) | `4.69 s` |
| **Dependency integrity (`pip check`)** | Both `.venv` and `~/.venvs/visionassistant-agent` | `No broken requirements found.` | `< 1 s` |

## 7. Known Limitations

1. Constraints file `backend/constraints-macos-arm64-py311.txt` is verified against existing macOS 15.7.9 arm64 Python 3.11.18 environments; clean-room offline reinstall and Linux/Windows/x86_64 builds remain unverified.
2. Legacy `/api/v1/analyze` preserves `"image: Field required"` for English missing-image requests without an `Accept-Language` override for backward compatibility with existing Phase 3 contract tests; Hindi/Tamil `language` or `Accept-Language` headers return accessible localized guidance, and `/api/v1/agent/analyze` returns `missing_image` across all three languages.
3. Native-speaker review of Hindi and Tamil accessibility copy remains recommended prior to public release.
