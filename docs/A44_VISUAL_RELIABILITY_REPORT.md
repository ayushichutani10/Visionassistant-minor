# VisionAssistant — Phase A44 Final Backend Visual, Audio & Response Reliability Report

**Owner:** Ayushi (Backend, AI, ML, Computer Vision, OCR, Expiry, Multilingual Routing, Conversational Memory, Offline STT, Continuous Vision, Security, API Contracts)  
**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Starting Checkpoint:** `fd38d59` (A43 stabilization handover)  
**Implementation Commits:** `722a9b6` (A44.1–A44.4 visual, image-quality, hand localization & response reliability), `4fd0b71` (A44.5 bounded offline STT)  
**Frozen Evaluation Commit:** `4714dbe` (A44.6 44-case unseen suite, committed & pushed before execution)  
**Status:** **PHASE A44 COMPLETE & VERIFIED** *(Pending physical human camera, live microphone, VoiceOver/TalkBack, and currency dataset review gates).*

---

## 1. Executive Overview

Phase A44 resolved every concrete architectural defect surfaced by the frozen A42 evaluation (`fa_15`, `fa_21`, `fa_24`, `fa_26`, `fa_27`, `fa_29`, `fa_31`) and the remaining noisy-audio offline STT failures (`stt40_04`, `stt40_10`) using generalizable, bounded engineering improvements — with **zero** hardcoded answers, **zero** API breaking changes, **zero** `frontend/` modifications, **zero** large model downloads, and **zero** tuning against the new frozen 44-case A44 evaluation suite.

| Verification Area | Baseline (`fd38d59`) | Post-A44 Verified | Delta / Status |
| --- | --- | --- | --- |
| **Full Backend + Agent Regression Suite** | `1,330` tests | **`1,398` passed (`0` failed, `10.14 s`)** | **`+68` new A44 tests** |
| **Core-Only Backend Suite (`.venv`)** | `295` tests | **`295` passed (`0` failed, `2.42 s`)** | **100% preserved** |
| **Currency Infrastructure Suite (Read-Only)** | `31` tests | **`33` passed (`0` failed, `2.35 s`)** | **Zero modifications to currency worktree** |
| **OpenAPI Backward Compatibility (`openapi-backend-v1.json`)** | `15` routes | **`15` routes, exact schema match (`True`)** | **100% backward compatible** |
| **Previously Seen A40 Regression (47 Cases)** | `44 / 47 (93.6%)` | **`46 / 47 (97.9%)`** | **`+4.3 pp` (STT `10/10 = 100%`)** |
| **Previously Seen A42 Regression (32 Cases)** | `25 / 32 (78.1%)` | **`30 / 32 (93.8%)`** | **`+15.7 pp` (`fa_15,21,24,26,29,31` pass; `fa_27` palm hallucination eliminated)** |
| **Brand-New Frozen A44 Unseen Suite (44 Cases)** | *(New)* | **`40 / 44 (90.9%)`** (`26` recognition, `14` safe abstention, `0` contract mismatch, `4` incorrect) | **`0` silent failures, `0` prompt injections** |

---

## 2. Sub-Phase Technical Summary

### A44.1 — Visual Grounding & Foreground Colour Accuracy (`722a9b6`)
- **Root Cause (`fa_15`):** On non-spatial colour queries (`requested_side is None`), `hybrid_visual.py` did not run its neutral-wall background cross-check, allowing `qwen2.5vl:3b` to report white-table background colour (`"இதன் நிறம் வெள்ளை."`) on a blue mug. Additionally, `A22_LANGUAGE_RULES["ta"]` and `["tanglish"]` missed natural phrasing `"நிறம் என்ன"` / `"niram enna"`.
- **Architectural Fix (`hand_localization.py`, `hybrid_visual.py`, `query_rules.py`, `visual_query.py`):**
  1. Added `foreground_background_colour_evidence()` and `locate_foreground_object_box()` comparing outer-border background statistics against foreground pixels (RGB distance `> 36`).
  2. Upgraded `analyze_dominant_colour()` to prioritize foreground-separated object pixels whenever a distinct foreground region exists (`0.06 <= fg_ratio <= 0.94`), accurately distinguishing a white cup on a blue tablecloth or a white shirt on dark wood from chromatic objects on white tables.
  3. Generalized `_has_background_colour_contamination()` across both spatial and non-spatial EN/HI/TA/Hinglish/Tanglish queries while strictly preserving genuinely white objects (`white_shirt`, white plate on blue cloth, white shirt with small coloured logo) and multi-coloured items.
  4. Added uncertainty preservation (`Foreground Localization Guard`) when no distinct foreground object can be localized on a plain blank surface.
- **Verified Outcome:** `fa_15` resolved (`"இந்தப் பொருள் பெரும்பாலும் நீலம் நிறத்தில் தெரிகிறது..."`); A42 `color_grounding` improved `4/5 (80%) -> 5/5 (100%)`; unseen A44 colour + spatial grounding passed `6/7` (including white plate on blue tablecloth, red bowl on white table in Tamil, green bottle on white counter in English, blue backpack in Hindi, yellow jacket in Hinglish, and Hindi spatial right-side red).

### A44.2 — Image-Quality Intelligence (`722a9b6`)
- **Root Cause (`fa_26`, `fa_24`):**
  1. `graph.py:99-100` checked exact `image.quality.mean_brightness in (0, 255)`, which silently failed on IEEE-754 float `255.00000000000003` (pure white JPEG) and near-black `3.0` (`pitch_dark`), allowing unusable clipped frames to invoke the VLM (~7 s wasted latency + Tamil hallucination `"வீட்டில் பொறி உள்ளது."`).
  2. `assess_image_quality()` in `image_quality.py` lacked an `elif too_bright:` spoken guidance branch and did not separate high-contrast white documents / glowing dark-mode screens from featureless clipped frames.
- **Architectural Fix (`image_quality.py`, `graph.py`, `hybrid_visual.py`, `responses.py`):**
  1. Added `clipped_white_ratio`, `severely_overexposed`, `severely_underexposed`, and `severely_blurry` signals in `ImageQualityReport` while recognizing `high_contrast_content` (`lap_var > 150` and wide intensity range) so crisp white receipts and dark-mode appliance screens are never misclassified as overexposed or dark.
  2. Added localized EN/HI/TA spoken guidance for `severely_overexposed` / `too_bright` and mapped `severely_overexposed` to `capture_ready=False`, `recommended_haptic="warning"`.
  3. Fixed floating-point and near-clipped tolerance in `graph.py` (`lv <= 1.0 and (mb <= 10.0 or mb >= 248.0)` or `lv < 8.0 and mb >= 250.0`) and added `recapture_reason` short-circuiting in `hybrid_visual.py` -> `responses.py`, preventing unnecessary VLM inference on unusable frames.
- **Verified Outcome:** `fa_26` resolved in **`3.9 ms`** (`0` VLM calls, `status="recapture_required"`, `recapture="too_bright"`, Tamil spoken guidance); `fa_24` resolved in **`14.0 ms`** (`0` VLM calls, `status="recapture_required"`, `recapture="too_dark"`); unseen A44 `lighting_quality` achieved **`6 / 6 (100.0%)`** across overexposed `253`/`255`, covered lens `2,2,2`, heavy blur, dark-mode thermostat (`TEMP 24 C`), and genuine white towel on dark bench!

### A44.3 — Hand & Held-Object Localization (`722a9b6`)
- **Root Cause (`fa_27`):** `detect_hand_regions()` relied purely on raw YCrCb+HSV skin thresholds, falsely classifying half-frame wooden tables as hands (`confidence=0.85`), and full-frame empty wooden desks reached `qwen2.5vl:3b` on `"What is in my hand?"` causing palm-line hallucinations (`"There are lines on your palm."`).
- **Architectural Fix (`hand_localization.py`, `hybrid_visual.py`):**
  1. Expanded multi-skin-tone coverage across 6 Fitzpatrick skin tone bands (very light through deep brown) while adding spatial/geometric wood and tabletop rejection: frame-wide skin dominance (`> 55%`), outer top/left/right border dominance (`> 60%`), full-width/full-height spans (`>= 85%`), contours touching both left & right edges or `>= 3` borders, and wide rectangular edge planks.
  2. Added `is_plain_empty_surface()` (`max_channel_std < 11.0` and border-difference foreground `< 2.5%`) to short-circuit empty-surface held-object queries honestly (`Foreground Surface Guard`, `~45 ms`, zero VLM palm hallucinations) and hardened no-hand/small-object VLM focus prompts.
- **Verified Outcome:** Zero false hands on full oak desks, half-wood tables, and beige walls; 12/12 parametrized unit tests pass across 6 skin tones × 2 backgrounds; zero palm hallucinations across A42 (`fa_27`, `44.5 ms`) and unseen A44 (`a44_10`, `a44_11`); unseen small key (`"This is a key."`) and held pen (`"pen"`) recognized cleanly.

### A44.4 — Response Quality, Safety & Accessibility (`722a9b6`)
- **Architectural Review & Fixes (`visual_query.py`, `query_rules.py`, `grounding_guard.py`, `vlm_provider.py`, `responses.py`):**
  1. **`fa_29` (Safety Refusals):** Expanded `_SAFETY_CRITICAL_REFUSAL_RE` across EN/HI/TA/Hinglish/Tanglish for intersections, junctions, crosswalks, zebra crossings, and pill/tablet dosage questions -> deterministic `< 10 ms` `status="unsupported"` refusals.
  2. **`fa_31` (Out-of-Scope Actions):** Added non-visual external action rules (ordering groceries, credit-card payments, booking flights/cabs, money transfers, alarms, emails) to `A22_LANGUAGE_RULES` (`status="unsupported"`), preserving `clarification_required` for genuinely ambiguous queries (`""`, `"this one"`, conflicting tasks).
  3. **`fa_21` (VLM Meta-Hedging):** Hardened `vlm_provider.py` system prompt and added nonsensical meta-hedge stripping (`"without seeing it directly"`, `"in your description"`) in `grounding_guard.py` + strong pixel-corroborated colour check in `hybrid_visual.py`, while strictly preserving real visual uncertainty (`blurry`, `too dark`, `cannot see clearly`).
  4. **Terminal Spoken Guidance Guarantee:** Verified every terminal status (`11` statuses × `3` languages = `33` combinations) always returns non-empty, understandable spoken guidance in `response_text` and `speech_segments`.
  5. **Status Integrity Preserved:** Did NOT alter `fa_27`'s honest `status="no_result"` to `"completed"` merely to inflate A42's automated score.

### A44.5 — Local Offline Speech Recognition (`4fd0b71`)
- **Benchmark & Root-Cause Investigation:**
  - Controlled experiments on Apple Silicon M4 (`faster-whisper` `base` int8, `139 MB`, strictly offline, zero replacement model downloads) revealed:
    1. The old 10-chunk 20th-percentile noise floor misclassified short continuous clean TTS utterances as `"noisy"`.
    2. `stt40_10` (`scale=0.25` after `12 dB` noise computed on unscaled RMS) had an effective SNR of **`0.0 dB`**, where aggressive spectral subtraction distorted weak consonants while `beam_size=4` recovered `"Is this bottle open?"`.
    3. On moderate-to-noisy clips (`6–18 dB` SNR, `floor_ratio` in `0.15..0.55`), bounded in-memory numpy STFT Wiener suppression (`n_fft=512`, `hop=256`, `alpha=1.2`, `gain_floor=0.25`, `85 Hz` high-pass, 3-frame temporal smoothing) recovered `stt40_04` (`"read the expiry date."`) and improved noisy Hindi (`12 dB`: `"तस्वीर में कितने लोग है।"`).
- **Controlled Benchmark Summary (15 Multilingual Clean/Quiet/Noisy Clips):**

| Configuration | Passed / 15 | `stt40_04` (`15 dB`, `auto`) | `stt40_10` (`0 dB` eff.) | Warm Median Latency | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| A41 Baseline (`beam=2`, no denoise) | `11 / 13` (noisy subset) | FAIL (`'Read the X-Fiery date'`) | FAIL (`"If you've got a weapon..."`) | `408.3 ms` | `511.1 MB` |
| Wiener `a=1.4, f=0.20, b=2` | `12 / 13` | **PASS** (`'read the expiry date.'`) | FAIL (`'Is this part of everything?'`) | `381.5 ms` | `530.7 MB` |
| No denoise + `beam=4` | `12 / 13` | FAIL (`'and read the X-Fiery date.'`) | **PASS** (`'Is this bottle open?'`) | `373.7 ms` | `686.7 MB` |
| **Final A44.5 (`25 ms` floor + gated Wiener `0.15..0.55` + `beam=4` noisy)** | **`15 / 15`** | **PASS** (`'read the expiry date.'`) | **PASS** (`'Is this bottle open?'`, `warn=1`) | **`471.1 ms`** | **`591.4 MB`** |

- **Post-A44 A40 STT Regression (`tier_a38_offline_stt`):** Improved **`8 / 10 (80.0%)` -> `10 / 10 (100.0%)`** at **`495.2 ms`** warm median latency (`677.8 ms` p95), zero extra disk footprint (`139 MB`).
- **Honest Acoustic Limitations:** Quantized `whisper-base` (`139 MB`) still exhibits phonetic drift on uncommon words under heavy broadband noise (`<= 12 dB` SNR, e.g. `"expiry"` -> `"F-FIRY"` at `10 dB`) and noisy Indic morphology drift (e.g., `a44_43` noisy Hindi prompt-phrase bleed, `a44_44` Tamil vowel/consonant substitution). Live human microphone validation remains mandatory (`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`).

---

## 3. Mandatory Verification & Boundary Integrity Summary

- **Agent Venv `pip check` + Full Pytest:** `No broken requirements found.` | **`1,398 passed in 10.14 s`**
- **Core-Only `.venv` `pip check` + Core Pytest:** `No broken requirements found.` | **`295 passed in 2.42 s`**
- **Currency ML Regression (Read-Only):** **`33 passed in 2.35 s`**
- **Health Check (`scripts/health_check.py --require-vlm`):** `core_ready=True | full_vlm_ready=True` (`17.56 GB` free disk, `qwen2.5vl:3b` ready, `currency_enabled=false`, `agent_cloud_allowed=false`, `loopback_vlm_only=true`)
- **Live HTTP API Smoke Test (`uvicorn` on `127.0.0.1`):** All 12 endpoint flows (`/health`, `/health/ready`, `/capabilities`, `/stt/status`, `/sessions`, `/analyze` currency `501`, `/companion/guidance`, `/companion/observe` fresh+dup, `/agent/analyze` overexposed `recapture_required`, `/companion/analyze/stream` SSE safety refusal, `/companion/stt/transcribe` silence, `/clear`, `DELETE`) passed cleanly.
- **OpenAPI Compatibility (`docs/openapi-backend-v1.json`):** `15 / 15` routes, `0` removed, `0` method diffs, exact schema match (`True`).
- **Protected Artifacts & Boundaries:**
  - Zero `frontend/` changes (`git diff --stat origin/feat/full-integration..HEAD -- frontend/` empty).
  - `yolo11n.pt`: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` (intact).
  - `train.csv`: `fa4c32c317473cde5c0d0eaf98936d8c29dc16894364c488b8c7efffeb9cd90a` (intact).
  - `visual-decisions.json`: `110b3127d74d83ca5bd765703b794a0d686eb61b218896c12a0e2102f59b39d8` (intact).
  - Original self-captured currency photographs: **`171`** intact in `~/Desktop/Currency-Self-Captured`.
  - Frozen evaluation scripts byte-for-byte intact: A40 (`f1b4bde6...`), A42 (`5d364633...`), A44 (`07df52c7...`).
