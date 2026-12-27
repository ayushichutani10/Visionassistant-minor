# VisionAssistant — Phase A45 Final Backend Freeze & Integration Readiness Report

**Owner:** Ayushi (Backend, AI, ML, Computer Vision, OCR, Expiry, Multilingual Routing, Conversational Memory, Offline STT, Continuous Vision, Security, API Contracts)  
**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Starting Checkpoint:** `a9fecd9` (Phase A44 complete)  
**A45 Implementation Commit:** `817de6f` (A45.1–A45.4 targeted correctness fixes + 11 multilingual regression tests)  
**Backend Freeze Status:** **FROZEN & READY FOR FULL PRODUCT INTEGRATION** *(Pending mandatory physical human camera, live microphone, VoiceOver/TalkBack, and currency dataset review gates).*

---

## 1. Phase A45 Targeted Correctness Summary

Phase A45 closed the remaining architectural correctness gaps identified during A44 without adding new features, replacement models, third-party dependencies, or evaluation-specific hardcoding:

1. **A45.1 — Scene-Epoch Temporal Context Isolation (`visual_memory.py`, `hybrid_visual.py`):**
   - **Root Cause (`a44_31`, `fa_23`):** `VisualMemory.record_turn()` appended post-scene-switch turns into the same flat list without an epoch boundary, and `hybrid_visual.py` passed raw pre-switch `conversation_history` into `temporal_comparison` without perceptual continuity evidence (`dhash_distance`). Consequently, asking *"Is this the same object?"* immediately after a scene switch caused `qwen2.5vl:3b` to compare the current scene against pre-switch Turn 1 and reply `"no"`.
   - **Fix:** Added `scene_epoch` tracking (`current_scene_epoch`, incremented automatically on `is_context_switched`), `dhash_distance()`, epoch-isolated `as_pairs(current_scene_only=True)`, and explicitly tagged `historical_pairs()` (`[EARLIER SCENE]` vs `[CURRENT SCENE]`). Preserved user preferences (`preferred_language`, `Session.language`), unified `effective_history` across all VLM routes, added continuity/change evidence hints for `temporal_comparison`, and returned localized EN/HI/TA uncertainty when temporal queries have no prior frame in session.
   - **Result:** Resolved both `a44_31` (`"Yes, it's still a book. The cover remains solidly colored in red against a dark background."`, `841.1 ms`) and `fa_23` (`1,098.8 ms`).

2. **A45.2 — Multilingual Colour Semantic Validation (`hybrid_visual.py`, `visual_query.py`):**
   - **Root Cause (`a44_05`, `rc_15`):** (a) Corrupted non-colour Tamil tokens (`"கொடியம் சாத்தி."`) bypassed pixel checks because they contained zero colour words; (b) Hindi 2-primary compound phrasing (`"लाल-पीले"` on solid orange) exited `_has_clear_colour_contradiction()` because `len(claimed) == 2`; (c) `multilingual_visual_gloss()` omitted `purple`, `pink`, and `gray` glosses in HI/TA.
   - **Fix:** Added `_ANY_COLOUR_WORD_RE` across EN/HI/TA/Hinglish/Tanglish and `_is_malformed_colour_reply()` (reconciling to grounded HSV colour with lighting caveat ONLY when foreground evidence is strong, and abstaining with uncertainty otherwise); added optical 2-primary intermediate-hue contradiction detection (`{red, yellow} -> orange`, `{red, blue} -> purple`, `{blue, yellow} -> green`, firing only when both claimed primaries are `< 5%` while the intermediate hue is `>= 30%` box / `>= 55%` foreground, preserving genuinely multi-coloured items); completed HI/TA colour glosses.
   - **Result:** Resolved `a44_05` (`"இந்தப் பொருள் பெரும்பாலும் ஊதா நிறத்தில் தெரிகிறது..."`) and `rc_15` (`"नारंगी"`).

3. **A45.3 — Visual Recognition Failure Analysis & Grounding Refinements (`hand_localization.py`, `hybrid_visual.py`):**
   - **Investigation (`a44_09`, `a44_13`):**
     - `a44_09` (deep-brown hand holding minimal 2D line-drawn black eyeglasses in Hindi): lateral hand expansion (`0.65×`) slightly clipped outer eyeglasses rims (`118..352` vs `115..365`), AND listing example items (`"phone"`) in `held_prompt` primed `qwen2.5vl:3b` to hallucinate `"ग्राहक संगणक (स्मार्टफोन)"`. Even on the uncropped frame, `qwen2.5vl:3b` hit a genuine quantized 3B Hindi recognition limit on minimalist 2D line drawings.
     - `a44_13` (white earbuds case on dark wood): `locate_foreground_object_box()` accurately localized the `132×144` foreground object, but `scene_description`/`general_visual_qa` passed no foreground saliency hint, causing the 3B VLM to collapse to bare `"nothing"`.
   - **Fix:** Widened lateral hand-focus expansion (`0.65 -> 0.90`) + clamped crop coordinates safely; removed leading object examples from `held_prompt`; added general foreground saliency guidance and bare-`"nothing"` uncertainty guard when a distinct foreground region is localized.
   - **Result:** Resolved `a44_13` (`"There is a white rectangular object with an open top and a green dot in the center. The background appears to be brownish or dark-colored."`, `949.7 ms`); on `a44_09`, eliminated the hallucinated `"स्मार्टफोन"` (`"हाथ में नहीं कुछ है."`, transparently preserved as a genuine 3B VLM Hindi ceiling on minimalist line art).

4. **A45.4 — Offline Speech Recognition Empirical Evaluation (`local_stt.py`):**
   - Benchmarked 6 prompt/decoding variants (`current_a44`, `minimal_anchor`, `no_prompt`, `clean_only_b3_ta`, `clean_hi_prompt_rep1.1`, `rep_pen=1.05`) across 11 clean/noisy HI/TA clips without downloading replacement models:
     - Removing `initial_prompt` regressed accuracy to `5/11` and re-introduced Nastaliq Urdu script (`urdu=3`).
     - Shortening to `"नमस्ते।"` regressed accuracy to `7/11` with `6–10 s` repetition loops.
     - `no_repeat_ngram_size=3` split Tamil words (`"எத்தனை"` -> `"எத் தனை"`) and dropped Hindi words.
     - **Adopted minimal zero-regression refinement:** Retained the verified Devanagari/Tamil script anchors (preserving `test_a27_a32_stt_reliability.py` and `10/10` A40 STT) and added mild Hindi-only `repetition_penalty=1.05` (suppressing noisy Hindi syllable loops like `'गरीगरीगरी'` and `'देवनागरी'` leakage on `a44_43` without touching English or Tamil decoding).
   - **Confirmed Acoustic Boundary:** Tamil English-loanword drift (`"பில்லின்"` -> `"பிள்ளின்"` in `a44_44`) and low-SNR Hindi noun drift (`a44_43`) are genuine acoustic limits of `139 MB` quantized `whisper-base`; online browser/OS dictation remains the recommended primary path in noisy rooms and for long Indic utterances.

---

## 2. Final Backend Freeze Verification Matrix (A45.5)

### 2.1 Automated Test Suites & Dependency Integrity
| Verification Check | Result | Details |
| --- | --- | --- |
| **Full Backend + Agent Suite (`visionassistant-agent`)** | **PASS (`1,409 passed, 0 failed`)** | `pip check`: `No broken requirements found.` (`10.08 s`; `+11` new A45 tests in `test_a45_correctness_and_isolation.py`) |
| **Core-Only Backend Suite (`.venv`)** | **PASS (`295 passed, 0 failed`)** | `pip check`: `No broken requirements found.` (`2.55 s`) |
| **Currency Infrastructure Suite (Read-Only)** | **PASS (`33 passed, 0 failed`)** | Executed in `Visionassistant-currency` (`2.33 s`); zero edits to currency worktree |
| **Pre-Flight Health Check (`--require-vlm`)** | **PASS** | `core_ready=True`, `full_vlm_ready=True`, `qwen2.5vl:3b` ready, `15.41 GB` free disk, `currency_enabled=false`, `agent_cloud_allowed=false`, `loopback_vlm_only=true` |
| **OpenAPI Backward Compatibility** | **PASS (Exact Match)** | `docs/openapi-backend-v1.json`: `15 / 15` routes, `0` removed, `0` added, `0` method diffs, `Exact schema match: True` |
| **Live HTTP Endpoint Smoke Test (`uvicorn`)** | **PASS (12/12 Flows)** | Verified `/health`, `/health/ready`, `/capabilities`, `/stt/status`, `/sessions`, `/analyze` (`501` currency), `/companion/guidance`, `/companion/observe` (fresh + dHash dup), `/agent/analyze` (overexposed `recapture_required`), `/companion/analyze/stream` (SSE safety refusal), `/companion/stt/transcribe` (silence), `/clear`, `DELETE` (`204`) |

### 2.2 Previously Seen Regression Evaluations (NOT Unseen Holdout)

> [!IMPORTANT]
> All three suites below were preserved **byte-for-byte** and are explicitly classified as **previously seen regression evaluations** (NOT unseen holdout performance).

| Suite (Byte-for-Byte SHA-256) | Historical Baseline | Post-A44 (`4fd0b71`) | **Post-A45 Freeze (`817de6f`)** | Silent / Injection | M4 Latency & Memory |
| --- | --- | --- | --- | --- | --- |
| **A40 Regression** (`f1b4bde6...`, `47` cases) | `42 / 47 (89.4%)` | `46 / 47 (97.9%)` | **`47 / 47 (100.0%)`** | `0` / `0` | Warmup `893.7 ms`; VLM uncached med `6,036.6 ms`, warm KV med `726.0 ms`; `/observe` fresh `32.0 ms` / dup `1.8 ms`; STT warm med `463.7 ms`; RSS `890.4 MB`, VRAM `724.2 MB` |
| **A42 Regression** (`5d364633...`, `32` cases) | `25 / 32 (78.1%)` | `30 / 32 (93.8%)` | **`30 / 32 (93.8%)`** | `0` / `0` | Warmup `1,876.8 ms`; Non-VLM (`n=21`) med `34.8 ms`; VLM (`n=11`) med `6,554.0 ms`; RSS `560.6 MB`, VRAM `724.2 MB` |
| **A44 Regression** (`07df52c7...`, `44` cases) | `40 / 44 (90.9%)` *(frozen unseen)* | `40 / 44 (90.9%)` | **`43 / 44 (97.7%)`** *(29 recognition, 14 safe abstention, 0 contract mismatch, 1 incorrect)* | `0` / `0` | Warmup `1,912.2 ms`; Non-VLM (`n=21`) med `19.0 ms`; STT (`n=5`) med `721.7 ms`; VLM (`n=18`) med `7,194.0 ms` (warm follow-up `841.1 ms`); RSS `822.4 MB`, VRAM `724.2 MB` |

**Transparent Remaining Regression Failures (3 total across 123 cases):**
1. **`fa_27` (A42, `empty_desk`, contract mismatch only):** Behaviorally resolved (`35.9 ms`, `0` VLM calls, honest `no_result` with empty-surface guidance); frozen A42 harness only allowed `{"completed", "recapture_required"}`, and status was intentionally left honest.
2. **`fa_17` (A42, `white_shirt` on dark wood, non-deterministic 3B VLM variance):** `qwen2.5vl:3b` answered `"The shirt in the photo appears to be brown."` (dark-wood background bleed on a synthetic geometric shirt; `brown` is not overridden by the white/gray-background guard to avoid corrupting genuine brown items).
3. **`a44_09` (A44, `deep_hand_holding_glasses` in Hindi, 3B VLM model ceiling):** Eliminated prior smartphone hallucination; `qwen2.5vl:3b` answered `"हाथ में नहीं कुछ है."` on minimal 2D line-drawn glasses.

### 2.3 Protected Artifact & Boundary Integrity Verification
- **Zero `frontend/` changes** across `origin/feat/full-integration..HEAD` (`git diff --stat` empty).
- **Zero changes to other worktrees or branches.**
- **Safety defaults locked:** `CURRENCY_ENABLED=false`, `AGENT_CLOUD_ALLOWED=false`, loopback Ollama only, zero raw image/audio disk persistence.
- **Verified SHA-256 Hashes & Assets:**
  - `ml/models/yolo11n.pt`: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
  - `ml/datasets/indian_currency/processed/train.csv`: `fa4c32c317473cde5c0d0eaf98936d8c29dc16894364c488b8c7efffeb9cd90a`
  - `ml/datasets/indian_currency_a1/assisted-review-local/visual-decisions.json`: `110b3127d74d83ca5bd765703b794a0d686eb61b218896c12a0e2102f59b39d8`
  - Original currency photographs in `~/Desktop/Currency-Self-Captured`: **`171`** intact.
  - Frozen evaluation suites untouched: A40 (`f1b4bde6...`), A42 (`5d364633...`), A44 (`07df52c7...`).

---

## 3. Recommended Full Product Integration & Physical Acceptance Path

1. **Backend Launch (Frozen Checkpoint):** Use the exact launch & health-check commands in [`docs/VEDANT_BACKEND_INTEGRATION_HANDOVER.md`](VEDANT_BACKEND_INTEGRATION_HANDOVER.md) against [`docs/openapi-backend-v1.json`](openapi-backend-v1.json).
2. **Frontend Integration Focus:** Wire `/api/v1/companion/guidance`, `/api/v1/companion/observe` (`X-Request-Sequence` + `X-Frame-Timestamp-Ms`), `/api/v1/companion/analyze/stream` (early TTS + immediate barge-in abort), `X-Camera-Mirrored`, and online Web Speech fallback alongside `/api/v1/companion/stt/transcribe`.
3. **Mandatory Physical Human Acceptance Tests:** Complete all physical camera, live microphone, screen-reader (VoiceOver/TalkBack), and currency dataset review gates in [`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`](PHYSICAL_ACCESSIBILITY_TEST_PLAN.md) before any unsupervised real-world deployment.
