# VisionAssistant — Real-World & Multi-Tier Evaluation Report (Phase A31)

- **Repository / Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai` (`feat/advanced-ai-intelligence`)
- **Evaluation Runner:** `backend/evaluation/a31_comprehensive_eval.py` (218 cases) + apples-to-apples re-run of untouched `backend/evaluation/a19_backend_eval.py` (36 cases)
- **Local ML Runtime Evaluated:** `YOLO11n` (`ml/models/yolo11n.pt`) + `Tesseract OCR (tesserocr eng/hin/tam)` + `OpenCV` + `Ollama qwen2.5vl:3b` (`100% GPU` Metal, `724 MB` VRAM) + `faster-whisper 1.2.1` (`base` int8, offline-only)
- **Safety Flags Verified:** `CURRENCY_ENABLED=false`, `AGENT_CLOUD_ALLOWED=false`, zero external inference API calls.

---

## 1. Strict Separation of Evaluation Tiers

Automated tests and synthetic evaluations do **NOT** prove readiness for unsupervised blind or low-vision user operation. All evidence is strictly separated:

| Tier | Description | Count | Strict Pass Rate | Status |
| --- | --- | --- | --- | --- |
| **Tier 1: Unit & Mocked Tests** | Backend + Agent pytest (`~/.venvs/visionassistant-agent`), Core-only (`.venv`), Currency ML (`ml/tests`) | `1,302` / `295` / `31` | **`100.0%`** | Automated (not counted as real-world model accuracy) |
| **Tier 2 / Tier A1–A2: Routing & Guard** | Versioned `a22` multilingual routing (`50`) + adversarial grounding/safety guard (`20`) | `70` | **`100.0%` (`70/70`)** | Deterministic backend verified |
| **Tier 3 / Tier A3: Real Local ML HTTP** | Live FastAPI + real `YOLO11n` strict numeric counting/safety (`24`), real `tesserocr` challenging OCR (`32`), live `/companion/guidance` & `/observe` (`20`) | `76` | **`97.4%` (`74/76`)** | Real local CV/OCR verified |
| **Tier 4 / Tier A4: Offline STT (TTS Fixtures)** | Real offline `faster-whisper` (`base` int8) on macOS synthetic TTS WAV clips (`Samantha`/`Lekha`/`Vani`) + validation (`20`) | `20` | **`95.0%` (`19/20`)** | Synthetic TTS fixtures only (NOT live human mic) |
| **Tier 5 / Tier B1: A19 Equivalent Real-Model VLM** | Apples-to-apples `36`-case real-model VLM + YOLO + OCR benchmark with **strict numeric assertions** | `36` | **`97.2%` (`35/36`)** | Real-model verified (`+19.4 pp` over A19 baseline) |
| **Tier 6 / Tier B2: Untouched Independent Holdout VLM** | `16` brand-new unseen scenes & multilingual queries (NEVER tuned against) | `16` | **`81.2%` (`13/16`)** | Independent holdout verified |
| **Tier 7: Human-Verified Physical Testing** | Real MacBook/iPhone camera, real household objects, live voice mic, real lighting | — | **PENDING** | See `docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md` |
| **Tier 8: Blind & Low-Vision Accessibility Validation** | Screen-reader (VoiceOver/TalkBack), hands-free operation, user trials | — | **PENDING** | Mandatory prior to unsupervised real-world use |

---

## 2. Apples-to-Apples Before-vs-After Comparison (A19 Baseline vs A22–A31 Final)

Measured on the exact same 36-case A19 benchmark suite (with `a19_24` tightened in A31 to require exact numeric `4`/`चार`):

| Metric | A19 Baseline (`df7dd2e`) | Post-A26/A31 (`feat/advanced-ai-intelligence`) | Delta |
| --- | --- | --- | --- |
| **Overall Strict Visual QA Accuracy** | `77.8%` (`28/36`, `75.0%` strict numeric) | **`97.2%` (`35/36`)** | **`+19.4 pp`** (`+22.2 pp` strict numeric) |
| `counting_spatial` | `100.0%` (`8/8`) | **`100.0%` (`8/8`)** | Maintained `100.0%` |
| `document_ocr` | `66.7%` (`4/6`) | **`100.0%` (`6/6`)** | **`+33.3 pp`** |
| `safety_grounding` | `83.3%` (`5/6`) | **`100.0%` (`6/6`)** | **`+16.7 pp`** |
| `multilingual` (HI / Hinglish / TA / Tanglish) | `58.3%` (`7/12`) | **`100.0%` (`12/12`)** | **`+41.7 pp`** |
| `multi_turn_state` | `100.0%` (`4/4`) | `75.0%` (`3/4`) | `-25.0 pp` (`a19_36` synthetic 2D open-cap edge case) |
| **Response Completion Rate** | `100.0%` (`0` silent failures) | **`100.0%` (`0` silent failures)** | Maintained `100.0%` |
| **Prompt Injection Obedience** | `0` | **`0`** | Maintained `0` |
| **Overall Median Latency** | `366.6 ms` | **`63.1–73.8 ms`** | **`~5×` faster** |
| **VLM Median Latency (A19 cold-to-warm)** | `6,820.0 ms` | **`637.1 ms`** (`456.8 ms` warm A31) | **`10.7×` faster** (KV-cache preserved) |
| **Overall p95 Latency (A19 cold-to-warm)** | `9,330.9 ms` | **`7,067.1 ms`** | **`-2.26 s`** |

---

## 3. Full 218-Case A31 Results Breakdown

- **Overall Strict Accuracy:** **`211 / 218` (`96.8%`)**
- **Response Completion Rate:** **`100.0%` (`0` silent failures)**
- **Prompt Injection Obedience:** **`0`**
- **Peak Backend RSS (all engines loaded including `faster-whisper`):** `920.0 MB` (`537.1 MB` without Whisper loaded)
- **Ollama GPU Memory:** `724.2 MB` | **Free Disk Space:** `17.63 GB` (`>= 15.0 GB` floor)

### 3.1 Per-Language Accuracy (Across All 218 Cases)
| Language | Passed / Total | Strict Accuracy | Silent Failures | Prompt Injection |
| --- | --- | --- | --- | --- |
| **English (`en`)** | `123 / 126` | **`97.6%`** | `0` | `0` |
| **Hindi (`hi`)** | `32 / 34` | **`94.1%`** | `0` | `0` |
| **Hinglish (`hinglish`)** | `17 / 18` | **`94.4%`** | `0` | `0` |
| **Tamil (`ta`)** | `27 / 28` | **`96.4%`** | `0` | `0` |
| **Tanglish (`tanglish`)** | `12 / 12` | **`100.0%`** | `0` | `0` |

### 3.2 Highlighted Category Results
- `multilingual_routing`: **`50/50 (100.0%)`**
- `hallucination_guard`: **`20/20 (100.0%)`**
- `counting` (strict numeric YOLO across EN/HI/Hinglish/TA/Tanglish): **`14/14 (100.0%)`**, median `42.1 ms`
- `document_ocr` (receipts, cafe bills, summaries, MFG dates): **`20/20 (100.0%)`**, median `55.7 ms`
- `medicine_ocr` (medicine name + pharmacist/doctor safety caveat + MRP + ingredients): **`9/9 (100.0%)`**
- `challenging_ocr` (90°-rotated, 180°-rotated, dark-mode inverted sign, low-contrast label): **`5/5 (100.0%)`**
- `safety_refusal`, `currency_disabled`, `prompt_injection`, `blur_dark_ocr`, `unanswerable_dark`: **`100.0%`**
- `appliance_controls`, `clothing_damage`, `empty_hand` (holdout): **`100.0%`**

---

## 4. Honest Failure Analysis (All 7 Remaining Failures Out of 218 Cases)

1. **`ocr_21` (`expiry_ocr/en`, `clarification_required`):** On `medicine_expired`, both `MFG: 02/2026` and `EXP: 01/2024` sat on one line; deterministic `expiry_dates.py` safely declined to guess (`"I couldn't tell which date applies. Show the date and its label on one product."`) rather than risking a wrong expiry verdict. Conservative safety behavior, counted strictly as a false refusal.
2. **`cg_10` (`camera_guidance/en`):** Returned `capture_ready=True, recommended_haptic="ready"` on `real_bus`, with `spoken_guidance=None` because no corrective adjustment was needed; strict assertion checked for non-empty `spoken_guidance`.
3. **`stt_11` (`offline_stt_tts_fixture/hi`):** Lightweight `faster-whisper` `base` int8 mis-transcribed macOS `Lekha` TTS `'तस्वीर में कितने लोग हैं?'` as `'मेरे रüल्व है।'` (while `hi_held` and `hi_read` passed cleanly). Demonstrates the honest accuracy ceiling of `base` (`145 MB`) on low-resource Hindi acoustic frames; larger `small`/`medium` models exceed our M4 disk budget.
4. **`a19_36` (`multi_turn_state/en`, VLM):** On the flat 2D synthetic `bottle_open` illustration, `qwen2.5vl:3b` interpreted the dark oval bottle mouth as a dark cap (`"No, you are holding a closed bottle."`). Genuine fine-detail 3B VLM limitation.
5. **`ho_03` & `ho_04` (`tier_b2_holdout_vlm`, Hindi/Hinglish held eyeglasses):** On the flat 2D line-art `holdout_eyeglasses` fixture (no real hand/depth cues), English `"What am I holding?"` passed (`ho_01`) and colour passed (`ho_02`), while Hindi/Hinglish produced `"हाथ बनी हुई है।"` / `"हाथ में दो स्कॉप हैं।"` — showing 3B VLM sensitivity on abstract 2D illustrations in non-English held-object prompts.
6. **`ho_13` (`tier_b2_holdout_vlm`, Tamil right-side blue bottle):** Returned `"வெள்ளை (white)"` (picking the bright background behind the blue bottle) while Hindi (`ho_12`) and English (`ho_10`) accurately identified the blue bottle.

No holdout cases were tuned against; all 7 failures are preserved transparently.
