# VisionAssistant — Active & Deferred Model Inventory (Phases A10, A20, A21)

| Component | Model / Runtime | Footprint (Disk / RAM) | Acceleration (M4) | Offline? | Status |
| --- | --- | --- | --- | --- | --- |
| **Object Detection** | `YOLO11n` (`ml/models/yolo11n.pt`, SHA-256 `0ebbc80d…`) | `5.4 MB` disk / `~180 MB` RSS | CPU (`~61 ms` warm) | **Yes** | **Active Production** |
| **Multilingual OCR** | `tesserocr 2.13.0` (`libtesseract 5.5.4`, `eng`/`hin`/`tam` `tessdata_fast`) | `~18 MB` disk / `~40 MB` RSS | CPU (`~91 ms` warm) | **Yes** | **Active Production** |
| **General Visual Reasoning (VLM)** | Ollama `qwen2.5vl:3b` (Q4_K_M, loopback `127.0.0.1:11434`) | `3.2 GB` disk / `724.2 MB` Metal VRAM | Apple Silicon Metal (`~428 ms` warm median) | **Yes** | **Active Production** |
| **Hand & Quality / Framing CV** | OpenCV 4.x + Pillow (`image_quality.py`, `hand_localization.py`, `continuous_vision.py`, `document_understanding.py`) | Bundled / `< 20 MB` | CPU (`< 15 ms`) | **Yes** | **Active Production** |
| **Local Offline STT (Optional)** | `whisper.cpp` (`whisper-cli`) or `faster-whisper` behind `local_stt.py` | `~142 MB` (`ggml-base.bin`, not yet installed) | Apple Silicon CPU/Metal | **Yes (when installed)** | **Pluggable Ready (Not Installed — Preserves >= 15 GB Floor)** |
| **Indian Currency Classifier** | `MobileNetV3-Small` (training & independent eval pipeline on `feat/currency-recognition`) | `~10 MB` weights | CPU / MPS | **Yes (when trained)** | **DISABLED (`CURRENCY_ENABLED=false`) — Pending Human Review of 171 Photos** |

---

## Currency Recognition Readiness Summary (Phase A10 — Read-Only Audit)
- **Automated Currency ML Suite (`Visionassistant-currency/ml/tests`):** **`31 passed, 0 failed`** (`2.03 s`).
- **Protected Artifacts Verified Untouched:**
  - `~/Desktop/Currency-Self-Captured`: `171` original photographs untouched.
  - `a14-local/manifests/train.csv` (`91625466…`) & `assisted-review-local/visual-decisions.json` (`110b3127…`) byte-identical.
- **Exact Remaining Manual Steps for Ayushi Before Enabling `CURRENCY_ENABLED=true`:**
  1. Launch the assisted review UI on `feat/currency-recognition` and visually confirm denomination, front/back, design series, quality, duplicates, and physical-note grouping for the `171` original photographs.
  2. Verify minimum coverage per target denomination (`₹10`, `₹20`, `₹50`, `₹100`, `₹200`, `₹500`, plus `background`; `₹2000` kept outside active scope) and ensure zero physical-note / capture-session leakage between train/val/test splits.
  3. Train `MobileNetV3-Small` strictly on human-verified labels with resolved usage rights, calibrate rejection thresholds, and pass independent camera holdout evaluation.


---

## Addendum (Phases A26 & A27 Updates)
- **Offline Speech-to-Text (`faster-whisper 1.2.1` + `base` int8 CTranslate2, MIT License):** Installed in `~/.venvs/visionassistant-agent` (`pip check` clean, `~0.35 GB` total disk including `145 MB` int8 weights; free disk remains `17.63 GB >= 15.0 GB` floor). Cached singleton behind single-flight semaphore, strictly in-memory `io.BytesIO` decoding (zero raw audio written to disk), Devanagari/Tamil script-anchoring prompts, `303–380 ms` warm M4 latency, `19/20 (95%)` on synthetic TTS audio fixtures. Controlled via `LOCAL_STT_ENABLED` (`true`/`false`), `LOCAL_STT_OFFLINE_ONLY`, and `FASTER_WHISPER_MODEL` (`base`).
- **Local VLM (`qwen2.5vl:3b`, Apache-2.0):** Empirically profiled on M4 (`100% GPU` Metal, `724–759 MB` VRAM, uniform `448 px` cap preserving KV-cache `0.35–0.65 s` follow-ups, `repeat_penalty=1.18`, dynamic `num_ctx`/`num_predict`). See `docs/MODEL_PERFORMANCE_COMPARISON.md` for full comparison and disk-floor rationale for deferring larger 4B/7B models.
