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
