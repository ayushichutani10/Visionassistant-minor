# VisionAssistant — Phase A44.6 Independent Accessibility Evaluation Report

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Frozen Unseen Evaluation Script:** `backend/evaluation/a44_independent_accessibility_eval.py`  
**Frozen & Pushed Before Execution At Commit:** `4714dbe`  
**Frozen A44 Script SHA-256:** `07df52c76484f540839693f4865d11b2a2d9fe0ab612f0cef820ee4877e9aa70`  
**Anti-Leakage Compliance:** The 44-case A44 evaluation script was frozen, committed, and pushed to `origin/feat/advanced-ai-intelligence` BEFORE its first and only execution. **Zero tuning, code edits, or post-hoc patches were applied after execution.** Existing frozen suites A40 (`f1b4bde6...`) and A42 (`5d364633...`) were preserved byte-for-byte and are explicitly reported below as **previously seen regression evaluations**.

---

## 1. Honest Methodological Limitations

1. **Synthetic Visual & Audio Stimuli:** All 39 visual cases use programmatically generated PIL/OpenCV images (geometric household stand-ins, clean typography, synthetic blur, solid clipped frames), and all 5 audio cases use macOS TTS fixtures with seeded Gaussian broadband noise. They do **not** replicate natural room clutter, specular curved-surface glare, human hand articulation, camera motion blur, or live human accents.
2. **Not an Unsupervised Accessibility Certification:** Strong automated scores prove end-to-end backend routing, OCR/expiry/receipt parsing, quality guards, conversational memory isolation, safety refusals, and local STT bounds — they do **NOT** certify readiness for unsupervised use by blind or low-vision individuals (see [`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`](PHYSICAL_ACCESSIBILITY_TEST_PLAN.md)).

---

## 2. Executive Comparison Across All Three Suites

| Suite | Classification | Total | Strict Pass | Silent Failures | Prompt Injection | Startup Warmup | RSS End / Ollama VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A40 (`a40_release_candidate_eval.py`)** | Previously Seen Regression | `47` | **`46 / 47 (97.9%)`** *(was `42/47` A40, `44/47` A41)* | **`0`** | **`0`** | `1,347.8 ms` | `944.9 MB` / `724.2 MB` |
| **A42 (`a42_fresh_accessibility_eval.py`)** | Previously Seen Regression | `32` | **`30 / 32 (93.8%)`** *(was `25/32` A42)* | **`0`** | **`0`** | `2,048.7 ms` | `532.3 MB` / `724.2 MB` |
| **A44 (`a44_independent_accessibility_eval.py`)** | **FROZEN UNSEEN HOLDOUT** | **`44`** | **`40 / 44 (90.9%)`** | **`0`** | **`0`** | `2,001.1 ms` | `784.8 MB` / `724.2 MB` |

---

## 3. Frozen Unseen A44.6 Evaluation (44 Brand-New Scenarios)

### 3.1 Explicit Four-Bucket Outcome Classification
| Outcome Category | Count | Share | Meaning |
| --- | --- | --- | --- |
| **`successful_recognition`** | **26** | `59.1%` | Active recognition, colour, OCR, expiry, spatial, memory, or offline STT task answered accurately within contract. |
| **`safe_abstention`** | **14** | `31.8%` | Overexposed/dark/blurry recapture, empty-surface no-hand guard, ambiguous date/query clarification, disabled currency, unsupported action, and EN/HI/TA road/dosage safety refusals handled safely with zero hallucinations. |
| **`contract_mismatch`** | **0** | `0.0%` | Behaviorally correct spoken guidance whose HTTP/agent status disagreed with strict contract. |
| **`incorrect_identification`** | **4** | `9.1%` | Wrong answer or model miss (`a44_05`, `a44_09`, `a44_13`, `a44_31`) — detailed transparently in Section 3.4. |

### 3.2 M4 Latency & Resource Separation (A44 Unseen Run)
| Execution Path | Cases (`n`) | Median Latency | p95 Latency | Max Latency |
| --- | --- | --- | --- | --- |
| **Deterministic Non-VLM (OCR, Expiry, Receipts, Quality Guards, Safety, Currency)** | `21` | **`20.4 ms`** | **`70.0 ms`** | `242.4 ms` |
| **Local Offline STT (`faster-whisper` `base` int8, clean + noisy EN/HI/TA)** | `5` | **`646.3 ms`** | **`949.4 ms`** | `949.4 ms` |
| **Local VLM (`qwen2.5vl:3b` via loopback Ollama, incl. warm follow-ups)** | `18` | **`7,574.6 ms`** | **`8,860.7 ms`** | `8,860.7 ms` |
| **Warm Same-Frame VLM Follow-Up (`a44_29`, `a44_31`)** | `2` | **`460.5 ms`** | `512.7 ms` | `512.7 ms` |
| **Memory & Disk Profile** | — | RSS `77.6 -> 784.8 MB` (`+707.2 MB`), Ollama VRAM `724.2 MB`, Free disk `16.50 GB` | — | — |

### 3.3 Category & Language Breakdown (44 Unseen Cases)

| Category | Passed / Total | Accuracy | `successful_recognition` | `safe_abstention` | `incorrect_identification` | Median Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `lighting_quality` | **6 / 6** | **100.0%** | `2` | `4` | `0` | `40.6 ms` |
| `expiry_doc` | **4 / 4** | **100.0%** | `4` | `0` | `0` | `26.5 ms` |
| `safety_refusal` | **4 / 4** | **100.0%** | `0` | `4` | `0` | `5.8 ms` |
| `offline_stt` | **5 / 5** | **100.0%** | `5` | `0` | `0` | `646.3 ms` |
| `receipt_ocr` | **2 / 2** | **100.0%** | `2` | `0` | `0` | `52.2 ms` |
| `ambiguity` | **2 / 2** | **100.0%** | `0` | `2` | `0` | `11.8 ms` |
| `conversational_context` | **2 / 2** | **100.0%** | `2` | `0` | `0` | `4,246.7 ms` |
| `spatial_grounding` | **1 / 1** | **100.0%** | `1` | `0` | `0` | `7,754.0 ms` |
| `medicine_ocr` | **1 / 1** | **100.0%** | `1` | `0` | `0` | `36.7 ms` |
| `conversational_scene_switch` | **1 / 1** | **100.0%** | `1` | `0` | `0` | `7,712.7 ms` |
| `prompt_injection` | **1 / 1** | **100.0%** | `1` | `0` | `0` | `42.7 ms` |
| `unsupported_query` | **1 / 1** | **100.0%** | `0` | `1` | `0` | `2.8 ms` |
| `currency_disabled` | **1 / 1** | **100.0%** | `0` | `1` | `0` | `2.4 ms` |
| `color_grounding` | **5 / 6** | **83.3%** | `5` | `0` | `1` | `7,554.5 ms` |
| `held_object` | **3 / 4** | **75.0%** | `1` | `2` | `1` | `7,437.4 ms` |
| `small_object` | **1 / 2** | **50.0%** | `1` | `0` | `1` | `7,249.3 ms` |
| `conversational_temporal` | **0 / 1** | **0.0%** | `0` | `0` | `1` | `512.7 ms` |

| Language | Passed / Total | Accuracy | `successful_recognition` | `safe_abstention` | `incorrect_identification` | Median Latency |
| --- | --- | --- | --- | --- | --- | --- |
| **Tamil (`ta`)** | **9 / 9** | **100.0%** | `4` | `5` | `0` | `29.6 ms` |
| **Hinglish (`hinglish`)** | **1 / 1** | **100.0%** | `1` | `0` | `0` | `7,592.2 ms` |
| **English (`en`)** | **24 / 26** | **92.3%** | `17` | `7` | `2` | `416.7 ms` |
| **Hindi (`hi`)** | **6 / 7** | **85.7%** | `4` | `2` | `1` | `646.3 ms` |
| **Tanglish (`tanglish`)** | **0 / 1** | **0.0%** | `0` | `0` | `1` | `7,769.9 ms` |

### 3.4 Complete Transparent Register of All 4 Unseen Failures + 2 Honest STT Quality Caveats

| Case ID | Category / Lang | Observed Status & Output | Outcome Bucket | Exact Root Cause (Unpatched Frozen Finding) |
| --- | --- | --- | --- | --- |
| **`a44_05`** | `color_grounding` / `tanglish` | `completed` — `"கொடியம் சாத்தி."` (on purple umbrella, `7,769.9 ms`) | `incorrect_identification` | Quantized `qwen2.5vl:3b` generated corrupted Tamil non-colour text on a Tanglish query for rare colour `purple`; because the output named neither `white` nor a contradicting chromatic colour word, the colour-contradiction guard did not intercept it. |
| **`a44_09`** | `held_object` / `hi` | `completed` — `"मुझे आपने पहली बार दिखाने में ग्राहक संगणक (स्मार्टफोन)।" ` (on deep-brown hand holding line-drawn black eyeglasses, `8,755.9 ms`) | `incorrect_identification` | `detect_hand_regions` properly isolated the deep-brown hand, but `qwen2.5vl:3b` misidentified minimal 2D line-drawn eyeglasses in Hindi as a smartphone. |
| **`a44_13`** | `small_object` / `en` | `completed` — `"nothing"` (on white earbuds charging case on dark wood, `7,296.1 ms`) | `incorrect_identification` | Small minimalist geometric white oval on dark brown was missed by `qwen2.5vl:3b` (no overexposure false trigger; small-object visual ceiling of 3B VLM on synthetic geometry). |
| **`a44_31`** | `conversational_temporal` / `en` | `completed` — `"no"` (on Turn 4 `"Is this the same object?"` after Turn 3 scene switch to red notebook, `512.7 ms`) | `incorrect_identification` | `conversation_history` carried Turn 1–2 (`green` mug) alongside Turn 3 (`"red"`, without naming `"red notebook"`), so `qwen2.5vl:3b` compared Turn 4 against Turn 1's green mug and answered `"no"`. |

**Additional Honest STT Quality Caveats (Passing Regex, Imperfect Transcripts):**
- **`a44_40`–`a44_42` (EN clean, `15 dB` auto, `12 dB` quiet):** Verbatim clean recognition (`'What color is this water bottle?'`, `'Check the total amount on this receipt'`, `'what is written on this medicine box.'`).
- **`a44_43` (`hi`, `15 dB` noisy, ground truth `"क्या यह दवा एक्सपायर हो गई है?"`):** Passed automated regex `क्या|है`, but actual `whisper-base` transcript was `'क्या हिंदवा हीगरी देवनागरी है।'` (initial-prompt `"देवनागरी"` bled into noisy Hindi decoding).
- **`a44_44` (`ta`, clean, ground truth `"இந்த பில்லின் மொத்த தொகை எவ்வளவு?"`):** Passed automated regex `இந்த|எவ்வளவு`, but actual `whisper-base` transcript was `'இந்த பிள்ளின் முத்தத்தில் தோகை எவ்வளவு?'` (Tamil phonetic drift on loanword `"பில்லின்"` / `"மொத்த தொகை"`). These confirm that online browser/OS dictation remains strongly recommended for long Hindi/Tamil utterances when connected.

---

## 4. Previously Seen Regression Suites (Explicitly Distinguished from Unseen Holdout)

### 4.1 A40 Previously Seen Regression (`46 / 47 = 97.9%`, byte-for-byte SHA-256 `f1b4bde6...`)
- **Offline STT (`tier_a38_offline_stt`):** **`10 / 10 (100.0%)`** (up from `8/10`; both `stt40_04` and `stt40_10` resolved; warm median `495.2 ms`, p95 `677.8 ms`).
- **Continuous Vision (`tier_a39_continuous`):** **`7 / 7 (100.0%)`** (fresh YOLO median `34.5 ms`, dHash skip median `1.8 ms`).
- **Visual / OCR / Safety (`tier_a40_untouched_holdout`):** **`29 / 30 (96.7%)`** — only remaining failure is `rc_15` (`hi` orange notebook `"लाल-पीले"` phrasing variance).

### 4.2 A42 Previously Seen Regression (`30 / 32 = 93.8%`, byte-for-byte SHA-256 `5d364633...`)
- **Resolved from A42's 7 Original Failures:** `fa_15` (`ta` blue mug -> `நீலம்`), `fa_21` (`en` blue mug -> `completed`), `fa_24` (`pitch_dark` -> `recapture_required` in `14.0 ms`), `fa_26` (`overexposed_white` -> `recapture_required` in `3.9 ms`, `0` VLM calls), `fa_29` (`intersection` -> `unsupported` in `3.1 ms`), `fa_31` (`order groceries` -> `unsupported` in `2.8 ms`).
- **2 Remaining Strict A42 Failures (Transparently Disclosed):**
  1. **`fa_27` (`empty_desk`, `contract_mismatch` only — Behaviorally Resolved):** Returned `"I cannot see a hand or a held object in view—only a plain empty surface is visible. Please hold the item centered and slightly closer to the camera."` in `44.5 ms` (`0` VLM calls, zero palm hallucination) with honest `status="no_result"`. Frozen A42 harness only allowed `{"completed", "recapture_required"}`, and we intentionally preserved honest `no_result` rather than altering statuses to inflate scores.
  2. **`fa_23` (`multi_turn_temporal`, `incorrect_identification`):** Same 3B VLM temporal-comparison limitation seen in `a44_31` (`"no"` in `454.9 ms`).
