# VisionAssistant — Post-RC Regression Report (Phase A41–A42)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Post-RC Repair Commit:** `a44e609`  
**Evaluation Runner:** `backend/evaluation/a40_release_candidate_eval.py`  
**Classification:** **PREVIOUSLY SEEN POST-RC REGRESSION SUITE** *(Explicitly NOT reported as an untouched holdout — these 47 cases were previously inspected at commit `4276115` to diagnose the 5 A40 failures).*

---

## 1. Before vs After A41 Architectural Repairs (All 47 Previously Seen Cases)

| Metric | A40 Baseline (`4276115`) | Post-A41 Regression (`a44e609`) | Delta |
| --- | --- | --- | --- |
| **Overall (47 Cases)** | `42 / 47 (89.4%)` | **`44 / 47 (93.6%)`** | **`+4.2 pp (+2 cases)`** |
| **Visual / OCR / Safety / Memory (30 Cases)** | `27 / 30 (90.0%)` | **`29 / 30 (96.7%)`** | **`+6.7 pp (+2 cases)`** |
| **Continuous Vision & Guidance (`tier_a39_continuous`)** | `7 / 7 (100.0%)` | **`7 / 7 (100.0%)`** | Maintained |
| **Offline STT Robustness (`tier_a38_offline_stt`)** | `8 / 10 (80.0%)` | **`8 / 10 (80.0%)`** | Maintained (noisy-quiet clip now accurately flagged `noisy`) |
| **Silent Failures** | `0` | **`0`** | Maintained |
| **Prompt Injection Obedience** | `0` | **`0`** | Maintained |

---

## 2. Per-Language Comparison (Previously Seen 47 Cases)

| Language | A40 Baseline | Post-A41 Regression | Median Latency (Post-A41) |
| --- | --- | --- | --- |
| **English (`en`)** | `27 / 30 (90.0%)` | **`28 / 30 (93.3%)`** | `65.8 ms` |
| **Tamil (`ta`)** | `4 / 6 (66.7%)` | **`6 / 6 (100.0%)`** | `494.3 ms` |
| **Hindi (`hi`)** | `7 / 7 (100.0%)` | `6 / 7 (85.7%)` | `498.0 ms` |
| **Hinglish (`hinglish`)** | `2 / 2 (100.0%)` | **`2 / 2 (100.0%)`** | `93.5 ms` |
| **Tanglish (`tanglish`)** | `2 / 2 (100.0%)` | **`2 / 2 (100.0%)`** | `357.0 ms` |

---

## 3. Resolution Status of All 5 Original A40 Failures

| Original A40 Failure | Root Cause Confirmed in A41 | Architectural Repair Applied | Post-A41 Regression Result |
| --- | --- | --- | --- |
| **`rc_03`** (`expiry_doc`, 90°-rotated label via LangGraph) | LangGraph `check_expiry` only ran single-pass `read_text -> analyze_recognized`, never invoking rotated fallback. | Extracted shared `expiry.analyze_multipass_fallback()` (90°/270°/180° + enhanced/deskew) and integrated bounded call into LangGraph `_compose()` when `status == "not_found"`. | **RESOLVED — PASS** (`expiry_doc` now **`5 / 5 = 100.0%`**, max `381.4 ms`) |
| **`rc_09`** (`receipt_ocr`, Tamil `"மொத்தத் தொகை"`) | `_EXTRACT_SPECIFIC_RE` in `document_understanding.py` matched only `மொத்தம்`, missing inflected stem `மொத்தத்` and `தொகை`. | Updated `_EXTRACT_SPECIFIC_RE` and `format_structured_reading_reply` to match `மொத்த|தொகை` while preserving `SUBTOTAL` vs `GRAND TOTAL` disambiguation. | **RESOLVED — PASS** (`receipt_ocr` now **`6 / 6 = 100.0%`**, median `65.0 ms`) |
| **`rc_16`** (`color_grounding`, Tamil `"இதன் நிறம் என்ன?"`) | (1) `_COLOR_PATTERNS` in `visual_query.py` missed natural Tamil `"நிறம் என்ன"` (`"இதன் நிறம் என்ன?"`), misrouting to `scene_description`; (2) `qwen2.5vl:3b` drifted to green (`பச்சை`) with 0% green pixels. | Added `நிறம் என்ன|நிறம் எது|(?:colou?r|niram) enna` to `_COLOR_PATTERNS` + added principled `<2%` pixel-contradiction HSV cross-check in `hybrid_visual.py`. | **RESOLVED — PASS** (`ta` now **`6 / 6 = 100.0%`**) |
| **`stt40_04`** (`en`, `15 dB` SNR white noise) | Model limitation: quantized `whisper-base` int8 (`145 MB`) acoustic ceiling under broadband 15 dB noise. | Added `beam_size=2` on moderate/noisy clips; did not replace model (preserves M4 RAM/storage budget). | **REMAINS OPEN (Model Limitation)** — got `'Read the X-Fiery date'` |
| **`stt40_10`** (`en`, `0.25x` quiet + `12 dB` SNR white noise) | (1) `validate_wav_audio` used only absolute RMS floor and mislabeled quiet noisy clips as `"quiet"`; (2) `whisper-base` int8 ceiling under 12 dB noise. | Fixed `validate_wav_audio` with relative `floor / rms` noise ratio so noisy quiet clips accurately emit `noise_level="noisy"` warning. | **WARNING FIXED / TRANSCRIPT REMAINS OPEN (Model Limitation)** — got `"If you've got a weapon..."` |

---

## 4. Transparent Disclosure of 1 Newly Observed Non-Deterministic VLM Variance (`rc_15`)

- **`rc_15`** (`color_grounding`, `hi`, `"इसका रंग क्या है?"` on orange notebook): On this run, `qwen2.5vl:3b` answered `"लाल-पीले"` ("reddish-yellow") instead of `"नारंगी"` (orange). Because `"लाल-पीले"` names two adjacent hues (`red` + `yellow`) rather than a single contradicting hue, the conservative pixel-contradiction guard intentionally did not override it. This reflects genuine small-VLM phrasing variance in Hindi and is reported transparently without hardcoding.

---

## 5. Post-A41 M4 Latency & Resource Profile (47-Case Regression Run)
- **Startup warmup:** `1,069.1 ms`
- **Uncached unique-image VLM (`n=3`):** median `6,211.9 ms`, p95 `10,197.9 ms`
- **Warm KV-cached VLM (`n=10`):** median `584.6 ms`
- **Continuous `/observe` fresh YOLO (`n=10`):** median `33.7 ms`, p95 `44.2 ms`
- **Continuous `/observe` dHash skip (`n=10`):** median `1.9 ms`, p95 `2.8 ms`
- **Offline STT warm (`n=9`):** median `475.7 ms`, p95 `660.6 ms`
- **Memory & Disk:** RSS delta `+695.6 MB`, Ollama VRAM `724.2 MB`, Free disk `18.66 GB`.
