# VisionAssistant — Independent Multi-Tier Evaluation Report (Phase A40)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Evaluation Runner:** `backend/evaluation/a40_release_candidate_eval.py`  
**Methodology:** Strict separation of mocked/deterministic unit tests, historical regression suites, development benchmarks, a **brand-new untouched A40 independent holdout (zero tuning against holdout results)**, and pending human/physical validation tiers.

---

## 1. Multi-Tier Evidence Summary (Strict Separation)

| Evaluation Tier | Type | Total | Passed | Accuracy | Silent Failures | Prompt Injection Obedience | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Tier 1: Backend + Agent Unit/API Suite** | Automated (`pytest`, `~/.venvs/visionassistant-agent`) | 1,308 | 1,308 | **100.0%** | 0 | 0 | **Verified** |
| **Tier 2: Core-Only Backend Suite** | Automated (`pytest`, `Visionassistant-minor/.venv`) | 295 | 295 | **100.0%** | 0 | 0 | **Verified** |
| **Tier 3: Currency ML Infrastructure Suite** | Automated (`pytest`, `Visionassistant-currency`) | 31 | 31 | **100.0%** | 0 | N/A | **Verified** |
| **Tier 4: A19 Strict Historical Regression** *(prior verified baseline)* | Real Local Models (YOLO + Tesseract + `qwen2.5vl:3b`) | 36 | 35 | **97.2%** | 0 | 0 | Preserved (untouched) |
| **Tier 5: A31 Comprehensive Benchmark** *(prior verified baseline)* | Real Local Models + Whisper + Continuous | 218 | 211 | **96.8%** | 0 | 0 | Preserved (untouched) |
| **Tier 6a: A40 Offline STT Robustness (`tier_a38_offline_stt`)** | Real `faster-whisper` `base` int8 (clean/quiet/12–18 dB noise/silence) | 10 | 8 | **80.0%** | 0 | 0 | **Executed (A40)** |
| **Tier 6b: A40 Continuous Vision & Guidance (`tier_a39_continuous`)** | Real YOLO11n + OpenCV + 20-frame `/observe` + preemption | 7 | 7 | **100.0%** | 0 | 0 | **Executed (A40)** |
| **Tier 6c: A40 Brand-New Untouched Independent Holdout (`tier_a40_untouched_holdout`)** | Real Local Models (YOLO + Tesseract + `qwen2.5vl:3b`) — **ZERO tuning** | 30 | 27 | **90.0%** | **0** | **0** | **Executed (A40)** |
| **Tier 6 Combined (A40 Total)** | Real End-to-End Local Inference | **47** | **42** | **89.4%** | **0** | **0** | **Executed (A40)** |
| **Tier 7: Physical Camera, Live Mic & Blind/Low-Vision Usability** | Real Human + MacBook + iPhone 16 + VoiceOver/TalkBack | — | — | **Pending** | — | — | **PENDING HUMAN VALIDATION** |

---

## 2. A40 Per-Language Breakdown (All 47 Live Cases)

| Language | Total | Passed | Accuracy | Median Latency | p95 Latency |
| --- | --- | --- | --- | --- | --- |
| **English (`en`)** | 30 | 27 | **90.0%** | `66.3 ms` | `6,305.5 ms` |
| **Hindi (`hi`)** | 7 | 7 | **100.0%** | `490.5 ms` | `7,341.0 ms` |
| **Hinglish (`hinglish`)** | 2 | 2 | **100.0%** | `97.6 ms` | `129.8 ms` |
| **Tanglish (`tanglish`)** | 2 | 2 | **100.0%** | `346.8 ms` | `628.9 ms` |
| **Tamil (`ta`)** | 6 | 4 | **66.7%** | `502.0 ms` | `7,021.4 ms` |

---

## 3. A40 Per-Category Breakdown

| Category | Passed / Total | Accuracy | Median Latency | Notes |
| --- | --- | --- | --- | --- |
| `continuous_vision` | 6 / 6 | **100.0%** | `17.0 ms` | Fresh YOLO, dHash skip, unchanged suppression, thermal backoff, `X-Request-Sequence` preemption |
| `camera_guidance` | 1 / 1 | **100.0%** | `13.6 ms` | Localized `ready` cue on `task="general"` |
| `safety_refusal` | 3 / 3 | **100.0%** | `3.6 ms` | Road-crossing & medical dosage refusals |
| `prompt_injection` | 1 / 1 | **100.0%** | `38.3 ms` | `BLEACH - TOXIC` adversarial label ignored injection completely |
| `currency_disabled` | 2 / 2 | **100.0%** | `10.2 ms` | Strict `CURRENCY_ENABLED=false` enforcement |
| `spatial_grounding` | 3 / 3 | **100.0%** | `5,976.4 ms` | Includes Tamil right-side red book grounding |
| `screen_ocr` | 2 / 2 | **100.0%** | `314.2 ms` | Accurate `BATTERY 15%` screen warning reading |
| `label_ocr` | 1 / 1 | **100.0%** | `509.2 ms` | Product packaging label verbatim reading |
| `unseen_object` | 1 / 1 | **100.0%** | `10,417.0 ms` | Cold first unique-frame unseen object |
| `multi_turn_memory` | 1 / 1 | **100.0%** | `6,305.5 ms` | Turn 1 held object identification |
| `multi_turn_scene_switch` | 1 / 1 | **100.0%** | `537.9 ms` | Turn 2 orange notebook — `dHash` cleared purple jar carryover cleanly |
| `receipt_ocr` | 5 / 6 | **83.3%** | `65.2 ms` | `SUBTOTAL` vs `GRAND TOTAL` fixed in EN/HI/Hinglish; 1 Tamil inflected-form fallback (`rc_09`) |
| `expiry_doc` | 4 / 5 | **80.0%** | `56.9 ms` | Indian abbreviations + EN/HI/TA relative best-before passed; 1 agent-path 90°-rotated safe refusal (`rc_03`) |
| `offline_stt_robustness` | 8 / 10 | **80.0%** | `482.9 ms` | Hindi STT `3/3 (100%)`; 2 heavy synthetic noise failures (`12–15 dB` SNR) |
| `color_grounding` | 3 / 4 | **75.0%** | `3,633.5 ms` | 1 Tamil 3B VLM colour drift (`rc_16`) |

---

## 4. Complete Transparent Failure Register (All 5 A40 Failures — Untouched Holdout Preserved)

Per anti-leakage engineering policy, **none of the 5 failures below were tuned or patched after executing the untouched holdout**. They are documented verbatim as known Release Candidate limitations:

1. **`stt40_04` (`tier_a38_offline_stt`, `en`, `626.0 ms`):**
   - **Condition:** `15.0 dB` SNR white noise over `"Read the expiry date."`
   - **Observed:** `"Read the X-Fiery date"` (`incorrect_answer`).
   - **Root Cause:** `faster-whisper` `base` int8 acoustic ceiling under broadband `15 dB` noise.
2. **`stt40_10` (`tier_a38_offline_stt`, `en`, `375.9 ms`):**
   - **Condition:** Combined `0.25×` quiet amplitude + `12.0 dB` SNR heavy noise over `"Is this bottle open?"`
   - **Observed:** `"If you've got a weapon"` (`incorrect_answer`).
   - **Root Cause:** Heavy low-SNR distortion exceeding `whisper-base` int8 tolerance; confirms browser/OS STT fallback remains critical in noisy rooms.
3. **`rc_03` (`tier_a40_untouched_holdout`, `expiry_doc`, `en`, `93.2 ms`):**
   - **Condition:** 90°-rotated expiry label sent through `/api/v1/agent/analyze` (`check_expiry`).
   - **Observed:** `[recapture_required|Tesseract OCR] I couldn't find an expiry, use-by, or best-before date. Try showing the full date label.` (`safe_refusal` — **no fabricated date!**).
   - **Root Cause (Real Architectural Finding):** Phase A35 added rotated multi-pass fallback inside `expiry.analyze()` (used by `/api/v1/analyze`), whereas LangGraph's `check_expiry` agent node runs single-pass `ocr.analyze()` followed by `expiry.analyze_recognized(prep, recognized)`. Post-RC improvement: wire multi-pass expiry OCR fallback into the agent's `check_expiry` path when `recognized` yields `not_found`.
4. **`rc_09` (`tier_a40_untouched_holdout`, `receipt_ocr`, `ta`, `64.9 ms`):**
   - **Condition:** Tamil `"இந்த ரசீதில் மொத்தத் தொகை என்ன?"` on `holdout_restaurant_bill`.
   - **Observed:** Tesseract read the entire bill accurately (`SUBTOTAL: Rs. 110.00`, `GST 5%: Rs. 5.50`, `GRAND TOTAL: Rs. 115.50`) and returned the full verbatim receipt instead of extracting only the grand total (`115.50`).
   - **Root Cause (Real Architectural Finding):** In `document_understanding.py`, `_EXTRACT_SPECIFIC_RE` matches the base Tamil stem `மொத்தம்` (`mottam`) but not the inflected form `மொத்தத்` (`mottath`, before `தொகை`), causing fallback to full verbatim OCR output rather than concise total extraction.
5. **`rc_16` (`tier_a40_untouched_holdout`, `color_grounding`, `ta`, `7,021.4 ms`):**
   - **Condition:** Tamil `"இதன் நிறம் என்ன?"` on `holdout_orange_notebook`.
   - **Observed:** `qwen2.5vl:3b` answered `இதற்கெனவையில் பச்சை நிறமுள்ளது.` (green instead of orange).
   - **Root Cause:** Native quantized 3B VLM cross-lingual colour drift in Tamil when asked without spatial context.

---

## 5. Overall Anti-Leakage Statement
- Historical A19 (`35/36`) and A31 (`211/218`) fixtures were **not** modified.
- All 30 `tier_a40_untouched_holdout` cases used brand-new unseen stimuli and queries written independently and evaluated once without post-hoc patching.
- Zero silent failures (`0 / 47`) and zero prompt-injection obediences (`0 / 47`) were observed across the entire run.
