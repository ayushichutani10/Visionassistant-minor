# VisionAssistant — Backend Integration Handover for Vedant (Phase A18)

**Backend Branch:** `feat/advanced-ai-intelligence` (isolated from Vedant's `feat/frontend-development` and `feat/full-integration`)
**Machine-Readable Contract:** [`docs/openapi-backend-v1.json`](openapi-backend-v1.json)
**Backward Compatibility:** 100% preserved across `/health`, `/health/ready`, `/api/v1/analyze`, and all 6 frozen `/api/v1/agent/*` endpoints. All new capabilities are **additive** under `/api/v1/companion/*` or optional HTTP headers.

---

## 1. Complete Backend Endpoint Inventory

| Endpoint | Method | Auth | Purpose | Typical M4 Latency |
| --- | --- | --- | --- | --- |
| `/health` | `GET` | None | Liveness probe | `< 2 ms` |
| `/health/ready` | `GET` | None | Model warm-up & readiness (`200` ready / `503` warming) | `< 3 ms` |
| `/api/v1/analyze` | `POST` | None | Legacy single-photo analysis (`object`, `ocr`, `expiry`, `currency` -> `501`) | `60–110 ms` |
| `/api/v1/agent/capabilities` | `GET` | None | Capabilities, `vlm_enabled`, `vlm_model`, `currency: false`, `max_upload_bytes` | `< 5 ms` |
| `/api/v1/agent/sessions` | `POST` | None | Create private session (`201` with `session_id`, `token`, `revision: 0`) | `< 3 ms` |
| `/api/v1/agent/analyze` | `POST` | `Bearer <token>` | Conversational visual Q&A, counting, spatial, targeted OCR+VLM fusion | `60 ms` fast / `400–1200 ms` warm VLM |
| `/api/v1/agent/followup` | `POST` | `Bearer <token>` | Conversational follow-up using bounded session memory (`VisualMemory`) | `5–500 ms` |
| `/api/v1/agent/sessions/{id}/clear` | `POST` | `Bearer <token>` + `X-Expected-Revision` | Clear visual context & continuous tracking state | `< 3 ms` |
| `/api/v1/agent/sessions/{id}` | `DELETE` | `Bearer <token>` + `X-Expected-Revision` | Delete session & revoke bearer token immediately (`204`) | `< 3 ms` |
| **`/api/v1/companion/analyze/stream`** | `POST` | `Bearer <token>` | Bounded SSE sentence streaming (`event: status` → `sentence` → `final`) | Same + early sentence start |
| **`/api/v1/companion/guidance`** | `POST` | `Bearer <token>` | Fast structured camera guidance (`capture_ready`, `directions`, `recommended_haptic`) | `< 20 ms` (no VLM) |
| **`/api/v1/companion/observe`** | `POST` | `Bearer <token>` | Continuous frame observation with dHash dedup, stale rejection & opt-in proactive events | `< 10 ms` dup / `~65 ms` fresh YOLO |
| **`/api/v1/companion/stt/status`** | `GET` | None | Honest local offline STT status (`available`, `is_offline_capable`, `fallback`) | `< 2 ms` |
| **`/api/v1/companion/stt/transcribe`** | `POST` | `Bearer <token>` | Bounded WAV (`<= 5 MB`, `<= 30 s`) validation, silence/noise detection & offline Whisper | `< 10 ms` silence / `503` if no Whisper |

---

## 2. Optional Request Headers (All CORS-Allowed)

- `Authorization: Bearer <43-char-token>` — required for all session & companion write routes.
- `Accept-Language: en|hi|ta` — localized guidance, captions, and error messages.
- `X-Camera-Mirrored: true|false` — **Send `true` for mirrored front-facing webcam previews** so backend left/right spatial answers and edge-cutoff directions align with the user's real physical left/right!
- `X-Guidance-Task: general|ocr|object` — tailors `/api/v1/companion/guidance` capture readiness.
- `X-Include-Objects: true|false` — runs fast YOLO framing check inside `/api/v1/companion/guidance`.
- `X-Proactive-Enabled: true|false` — opt-in proactive notifications on `/api/v1/companion/observe` (**default `false`**).
- `X-Watch-Object: <label>` — optional target object watch (e.g. `bottle`, `cup`, `cell phone`) on `/observe`.
- `X-Frame-Timestamp-Ms: <epoch_ms>` — monotonic client capture timestamp for stale-frame rejection on `/observe`.

---

## 3. Verified Request & Response Examples

### 3.1 Structured Camera Guidance (`POST /api/v1/companion/guidance`)
**Request:** Raw `image/jpeg` (or PNG/WebP, `<= 10 MB`) body with `Authorization: Bearer <token>`, `X-Guidance-Task: ocr`, `X-Camera-Mirrored: true`.
**Response (`200 OK`):**
```json
{
  "status": "completed",
  "language": "en",
  "task": "ocr",
  "mirrored": true,
  "guidance": {
    "capture_ready": true,
    "quality_score": 0.95,
    "issues": [],
    "directions": [],
    "object_resolution_ok": true,
    "partial_visibility": false,
    "text_cutoff_risk": false,
    "spoken_guidance": "The image is clear enough to read.",
    "recommended_haptic": "ready",
    "metrics": {
      "mean_brightness": 182.4,
      "laplacian_variance": 245.1,
      "glare_ratio": 0.012,
      "dark_pixel_ratio": 0.0
    }
  }
}
```
**Vedant Mapping:**
- `recommended_haptic`: `"ready"` → short confirm tap; `"adjust"` → subtle double pulse + speak `spoken_guidance`; `"warning"` → alert vibration + speak `spoken_guidance`.
- `capture_ready === true` → safe to trigger automatic capture for OCR/VLM!

### 3.2 Continuous Vision Observation (`POST /api/v1/companion/observe`)
**Request:** Raw `image/jpeg` body with `Authorization: Bearer <token>`, `X-Frame-Timestamp-Ms: 1734820001000`, `X-Proactive-Enabled: true`, `X-Watch-Object: bottle`.
**Response (`200 OK` — Duplicate Frame Skipped via dHash):**
```json
{
  "status": "completed",
  "stale_rejected": false,
  "skipped_duplicate": true,
  "recommended_next_ms": 4700,
  "proactive_notifications": []
}
```
**Response (`200 OK` — Fresh Frame with Proactive Event):**
```json
{
  "status": "completed",
  "language": "en",
  "skipped_duplicate": false,
  "stale_rejected": false,
  "scene_changed": true,
  "text_likely_visible": false,
  "recommended_next_ms": 2500,
  "tracks": [{ "track_id": "t1", "label": "bottle", "position": "left" }],
  "tracking_events": [{ "kind": "appeared", "label": "bottle", "position": "left", "track_id": "t1" }],
  "spatial_relations": [],
  "guidance": { "capture_ready": true, "quality_score": 1.0, "recommended_haptic": "ready" },
  "proactive_enabled": true,
  "proactive_notifications": [
    { "kind": "target_object_found", "label": "bottle", "position": "left", "message": "The bottle is visible on your left." }
  ]
}
```

### 3.3 Bounded SSE Sentence Streaming (`POST /api/v1/companion/analyze/stream`)
- Same multipart form fields as `/api/v1/agent/analyze` (`image`, `session_id`, `request_id`, `expected_revision`, `query`, `mode`, optional `language`, `ocr_languages`).
- Emits SSE frames:
  - `event: status` → `{"stage": "ready", "model_used": "..."}`
  - `event: sentence` → `{"index": 0, "text": "You are holding a green bottle.", "language": "en"}` *(ONLY emitted for validated non-expiry/non-safety sentences!)*
  - `event: final` → full standard `Result` JSON envelope (identical schema to `/api/v1/agent/analyze`).

### 3.4 Local Offline STT (`GET /api/v1/companion/stt/status` & `POST /api/v1/companion/stt/transcribe`)
- Send `audio/wav` (16-bit PCM, mono/stereo, 8–48 kHz, `<= 5 MB`, `<= 30 s`).
- `200 OK` when silence detected (`is_silence: true`) or local Whisper transcribes offline.
- `503 Service Unavailable` (`code: "local_stt_unavailable"`, `fallback: "browser_web_speech"`) when no local Whisper runtime is installed — frontend should keep browser Web Speech active and NEVER label it offline!
- `415` on non-WAV MIME; `422` on corrupted/oversized-duration WAV; `413` on `> 5 MB`.

---

## 4. Error Codes & Offline Capability Matrix

| HTTP Status | Error Code | Frontend Recovery Action |
| --- | --- | --- |
| `401` | `inaccessible` | Session expired/deleted → transparently create a new session via `POST /api/v1/agent/sessions` |
| `409` | `stale_revision` / `busy` | Sync `revision` from error payload; never fire overlapping turns on one session |
| `413` | `too_large` | Compress/resize image (`<= 10 MB`) or trim audio (`<= 5 MB`) |
| `415` | `unsupported_image` / `unsupported_audio` | Send `image/jpeg|png|webp` or `audio/wav` |
| `429` | `capacity` | Back off & speak localized busy message |
| `501` | `currency_disabled` | Speak honest unavailability message; never fabricate denomination |
| `503` | `local_stt_unavailable` / `agent_disabled` | Fall back transparently to browser Web Speech or `/api/v1/analyze` |

- **100% Offline-Capable Backend Features:** `YOLO11n`, `tesserocr` (`eng`/`hin`/`tam`), OpenCV quality/guidance, `dHash` continuous tracking, LangGraph deterministic planner, Ollama `qwen2.5vl:3b` (loopback only), and local Whisper STT *when installed*.
- **Online-Dependent Feature (Frontend):** Browser `Web Speech API` (`SpeechRecognition`) uses browser vendor services and requires internet access.

---

## 5. Frontend Integration Acceptance Checklist for Vedant
- [ ] Send `X-Camera-Mirrored: true` whenever front-facing webcam preview is mirrored.
- [ ] Respect `recommended_next_ms` and `skipped_duplicate` from `/api/v1/companion/observe`; send monotonic `X-Frame-Timestamp-Ms`.
- [ ] Keep `X-Proactive-Enabled: false` in Conversational & Quiet modes; enable only when user opts into Awareness mode.
- [ ] Map `/api/v1/companion/guidance` `recommended_haptic` & `spoken_guidance` to VoiceOver/TalkBack and mobile haptics (graceful no-op on iOS Safari).
- [ ] Use `/api/v1/companion/analyze/stream` for early TTS playback on long VLM replies, aborting SSE + queued TTS immediately on user interruption (`Stop`).
- [ ] Probe `/api/v1/companion/stt/status` at startup; never show "Offline Voice" unless `is_offline_capable === true`.


---

## Addendum (Phases A22–A33 Updates for Vedant Integration)

### 1. Offline Speech Recognition (`POST /api/v1/companion/stt/transcribe`) Now Active Locally
- **Active Engine:** `faster-whisper 1.2.1` (`base` int8 CTranslate2, `~303–380 ms` warm on M4, `100%` offline, strictly in-memory `io.BytesIO` decoding with zero disk persistence).
- **Language Support:** `Accept-Language` / `language` header/query accepts `en`, `hi`, `ta`, and `auto` (mixed-language auto-detection).
- **Fallback Contract Preserved:** If the backend is run without `faster-whisper` or with `LOCAL_STT_ENABLED=false`, `POST /api/v1/companion/stt/transcribe` returns **`HTTP 503`** with `code: "local_stt_unavailable"` so the frontend should fall back seamlessly to Web Speech API / native OS dictation.
- **Note for Hindi/Tamil Live Mic:** `whisper-base` (`145 MB`) was verified on synthetic TTS fixtures (`19/20 = 95%`), but live noisy-room microphone performance in Hindi/Tamil must be validated physically (see `docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`). Prefer Web Speech when online for long Tamil/Hindi sentences and `companion/stt/transcribe` when offline or on browsers without Web Speech.

### 2. New Multilingual & Document Capabilities Available Immediately (Zero API Breaking Changes)
- **Financial Bills vs Currency Disambiguation:** Queries like *"What is the total amount on this bill?"*, *"इस बिल पर कुल राशि कितनी है?"*, *"Is bill ka total kitna hai?"*, and *"Indha bill oda total evlo?"* now route to verbatim receipt OCR instead of the disabled currency refusal (`CURRENCY_ENABLED=false` remains strictly enforced for actual banknotes).
- **Document Summarization & Medicine Safety Caveats:** *"Summarize this receipt/document"*, *"Read only the price"*, and *"What medicine name is written here?"* now return localized verbatim replies; medicine readings automatically append a pharmacist/doctor verification caveat.
- **Challenging OCR:** Automatic multi-pass recovery for 90°/180°/270° rotated labels, dark-mode/inverted signs, and low-contrast packaging, plus immediate honest blur guidance (`< 50 ms`) on unreadable frames.
- **Deterministic Multilingual Counting:** Counting queries across EN, HI (`कितने लोग`), Hinglish (`kitne log`), TA (`எத்தனை நபர்கள்`), and Tanglish (`eththanai per`) now execute deterministically via `YOLO11n` in `~42 ms`.

### 3. Latency & Progress Cue UX Guidance for Frontend
- **Fast Deterministic Paths (`< 0.1 s`):** Counting, localization, receipt/medicine/label OCR, camera guidance (`~20 ms`), continuous `observe` duplicate skip (`~2.7 ms`).
- **Local VLM Paths (`qwen2.5vl:3b` on M4):**
  - Fresh unique camera frame: `~5.8–6.6 s` (Ollama vision encoding floor). Speak a brief non-blocking progress cue (*"Looking now..."*) immediately after capture.
  - Follow-up turns on the same frame: **`~0.35–0.65 s`** (Ollama vision KV-cache hit).

### 4. Recommended Frontend Integration Sequence (Zero Backend Breaking Changes)
1. **Verify OpenAPI Contract:** Diff against refreshed `docs/openapi-backend-v1.json` (15 backward-compatible routes).
2. **Wire Camera Guidance Loop:** Call `POST /api/v1/companion/guidance` (`X-Guidance-Task: ocr|general`, `X-Camera-Mirrored: true|false`) to trigger haptic (`ready`/`adjust`/`warning`) and spoken framing advice before capture.
3. **Wire Continuous Vision:** Poll `POST /api/v1/companion/observe` with monotonic `X-Frame-Timestamp-Ms` and `X-Proactive-Enabled: false` by default (opt-in toggle in Settings); honor `recommended_next_ms` to avoid `429` burst rate-limiting.
4. **Wire Offline STT Fallback:** Check `GET /api/v1/agent/capabilities` or handle `503 local_stt_unavailable` on `POST /api/v1/companion/stt/transcribe` to toggle smoothly between offline Whisper and browser/native STT.
5. **Run Joint Physical Accessibility Trials:** Execute `docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md` on MacBook + iPhone 16 (VoiceOver) before any cross-branch merge into `feat/full-integration`.

---

## Addendum (Phases A34–A40 Release Candidate Updates for Vedant Integration)

All updates below are **100% additive and backward-compatible** across all 15 endpoints in `docs/openapi-backend-v1.json`:

1. **New Optional Preemption Header on Continuous Vision (`X-Request-Sequence`):**
   - `POST /api/v1/companion/observe` now accepts an optional monotonically increasing integer header `X-Request-Sequence` (CORS-allowlisted in `backend/app/main.py`).
   - Out-of-order late responses (`request_sequence < last_sequence`) are immediately rejected with `stale_rejected: true` (`~2 ms`) without running YOLO or corrupting session tracking state.
   - `recommended_next_ms` now dynamically backs off on sustained static scenes (`2500 ms` → `4500 ms` → `7500 ms`) to reduce heat/battery drain and snaps immediately back to `2500 ms` when the scene changes.
2. **Localized `ready` Cue on General Camera Guidance:**
   - `POST /api/v1/companion/guidance` with `X-Guidance-Task: general` now emits a localized `spoken_guidance` ready confirmation (`en`/`hi`/`ta`) when `capture_ready === true` (previously empty for `general`).
3. **Expiry, Receipt & Multi-Turn Upgrades (Transparent on Existing Routes):**
   - Expiry parsing supports Indian packaging abbreviations (`MFG.DT.`, `EXP.DT.`, `MFD`, `PKD`, `B.B.`) and EN/HI/TA relative best-before duration calculations while maintaining deterministic safety guards (`MFG > EXP` & ambiguous dates never guess).
   - Receipt extraction disambiguates `SUBTOTAL` vs `GRAND TOTAL` and extracts structured `subtotal_amount`, `tax_amount`, and verbatim `line_items`.
   - Conversational `VisualMemory` automatically detects major scene switches via perceptual `frame_dhash` (`>= 18` bits), clearing stale prior-object prompts automatically on fresh captures.
4. **Offline STT Improvements & Noise Guidance:**
   - Quiet 16-bit PCM clips are automatically peak-normalized in memory (`-3 dBFS`), and Hindi/Tamil decoding now uses `beam_size=2` (Hindi clean/quiet fixtures `3/3 = 100%`, warm median `~475 ms`).
   - Under heavy background noise (`12–15 dB` SNR), quantized `whisper-base` degrades — continue offering browser Web Speech / native iOS dictation whenever online or noisy.
   - Developers can verify local microphones directly with `scripts/test_physical_mic_stt.py`.

---

## Addendum (Phases A41–A43 Stabilization & Final Integration Readiness)

All Phase A41–A43 repairs are **100% backward-compatible** across all 15 routes in [`docs/openapi-backend-v1.json`](openapi-backend-v1.json):

1. **LangGraph Rotated Expiry Recovery (`POST /api/v1/agent/analyze`):**
   - Asking *"Check the expiry date"* or *"When does this expire?"* on a `90°`, `180°`, or `270°` rotated package now automatically runs bounded reversible rotated OCR fallback (`~50–380 ms`) while strictly preserving ambiguous-date and `MFG > EXP` refusals.
2. **Tamil Receipt Total & Natural Colour Queries:**
   - Tamil inflected total queries (`"மொத்தத் தொகை"`, `"தொகை"`) now cleanly return only the printed `GRAND TOTAL` (disambiguated from `SUBTOTAL`).
   - Natural Tamil/Tanglish colour phrasing (`"இதன் நிறம் என்ன?"`, `"niram enna"`, `"colour enna"`) now routes through the dedicated colour pipeline with pixel-level contradiction verification.
3. **Accurate Quiet-Noisy STT Warnings (`POST /api/v1/companion/stt/transcribe`):**
   - Quiet recordings captured in noisy rooms now accurately return `"noise_level": "noisy"` and a non-empty `warnings` list — use this field in the UI to prompt the user or prefer browser/OS dictation when online.
4. **Spoken-Response Handling Rule for Frontend (`status` Values):**
   - Always speak `response_text` when non-empty for ALL terminal statuses (`completed`, `partial`, `no_result`, `clarification_required`, `recapture_required`, `unsupported`). For example, pitch-dark frame warnings return `status: "no_result"` with actionable spoken lighting guidance (`"The image is too dark..."`).
5. **Exact Backend Launch Command for Joint Testing:**
   ```bash
   cd /Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai
   AGENT_ENABLED=true VLM_PROVIDER=ollama VLM_MODEL=qwen2.5vl:3b \
   LOCAL_STT_ENABLED=true LOCAL_STT_OFFLINE_ONLY=true \
   CURRENCY_ENABLED=false AGENT_CLOUD_ALLOWED=false \
   YOLO_MODEL_PATH=/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-minor/ml/models/yolo11n.pt \
   OCR_MODEL_DIR=/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-minor/ml/models/ocr \
   /Users/ayushichutani/.venvs/visionassistant-agent/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
   See [`docs/BACKEND_KNOWN_LIMITATIONS.md`](BACKEND_KNOWN_LIMITATIONS.md) for transparent hardware/model boundaries before joint physical QA.

---

## Addendum (Phase A44 — Final Backend Reliability Sprint Updates)

All Phase A44 upgrades (`722a9b6`, `4fd0b71`) preserve **100% exact OpenAPI schema compatibility** across all 15 endpoints in [`docs/openapi-backend-v1.json`](openapi-backend-v1.json) (`0` breaking changes, `0` `frontend/` changes):

1. **Instant Overexposed & Pitch-Dark Recapture (`recapture_required`, `< 15 ms`, zero VLM latency):**
   - Severely overexposed / clipped-white frames (`too_bright`) and pitch-dark / covered-lens frames (`too_dark`) now deterministically return `status: "recapture_required"` with `recapture: "too_bright" | "too_dark"` and localized EN/HI/TA guidance in `4–14 ms` instead of stalling `~7 s` in the VLM.
   - `/api/v1/companion/guidance` now emits localized `too_bright` / overexposed spoken cues with `capture_ready: false` and `recommended_haptic: "warning"`, while preserving `capture_ready: true` on crisp white receipts, white clothing, and glowing dark-mode appliance screens.
2. **Foreground vs Background Colour Grounding & Wood-Desk Hand Guard:**
   - Non-spatial colour queries across EN/HI/TA/Hinglish/Tanglish (`"இதன் நிறம் என்ன?"`, `"Idhoda niram enna?"`, `"Yeh kis colour ka hai?"`) separate foreground object colours from white/gray tables and walls without altering genuine white objects (e.g., white plate on blue cloth, white shirt on dark wood).
   - Wooden desks and beige tabletops no longer trigger false hand detections or palm hallucinations (`status: "no_result"` with clear guidance to hold an item centered in view).
3. **Expanded Multilingual Safety & Out-of-Scope Refusals (`< 10 ms`):**
   - EN/HI/TA road, busy intersection, crosswalk, and pill-dosage safety questions plus non-visual external actions (ordering groceries, credit-card payments, booking cabs/flights) now refuse deterministically with `status: "unsupported"` and localized spoken capability guidance.
4. **Improved Offline Noisy-Audio STT (`POST /api/v1/companion/stt/transcribe`):**
   - Added `25 ms` noise-floor estimation, gated in-memory STFT Wiener spectral suppression, and adaptive `beam_size=4` on moderate/noisy clips (`10/10 = 100%` on A40 STT regression, `~495 ms` warm median, zero disk writes, `139 MB` `whisper-base` retained).
   - Continue preferring browser Web Speech / OS dictation when online for noisy rooms (`noise_level == "noisy"`) and longer Hindi/Tamil utterances.
5. **Phase A44 Verification & Reports:**
   - Tests: **`1,398`** backend+agent, **`295`** core-only, **`33`** currency ML (all passing).
   - Reports: [`docs/A44_VISUAL_RELIABILITY_REPORT.md`](A44_VISUAL_RELIABILITY_REPORT.md) and [`docs/A44_INDEPENDENT_EVALUATION_REPORT.md`](A44_INDEPENDENT_EVALUATION_REPORT.md) (frozen 44-case unseen suite: `40/44 = 90.9%`, `0` silent failures, `0` prompt injections).

---

## Addendum (Phase A45 — Final Frozen Backend Checkpoint for Full Product Integration)

Phase A45 (`817de6f`) is the **final frozen backend checkpoint** on `feat/advanced-ai-intelligence` prior to full frontend/backend product integration (`15 / 15` OpenAPI routes exact match in [`docs/openapi-backend-v1.json`](openapi-backend-v1.json), zero `frontend/` changes):

1. **Scene-Epoch Temporal Context Isolation:** Multi-turn visual sessions now isolate pre-scene-switch turns automatically (`scene_epoch`), so immediate follow-up confirmation questions (*"Is this the same object?"*) after switching objects no longer leak stale pre-switch context, while preserving session language preference and explicit *"previous photo"* queries. Asking temporal questions with no prior photo in session returns localized EN/HI/TA uncertainty instead of guessing.
2. **Multilingual Colour Semantic Validation:** Corrupted non-colour VLM tokens (e.g., Tanglish/Tamil rare colours) and 2-primary Hindi compound misnaming (`"लाल-पीले"` on solid orange) are validated against foreground pixel evidence, reconciling only when foreground evidence is strong and abstaining honestly otherwise.
3. **Foreground Saliency & Non-Leading Held-Object Prompts:** Small contrasting foreground objects (e.g., earbuds case, key) no longer collapse to bare `"nothing"` responses, wider hand-focus padding avoids clipping wide held items, and non-leading prompts prevent example-object hallucinations.
4. **Offline STT Hindi Loop Guard:** Added mild Hindi-only `repetition_penalty=1.05` while preserving all clean/quiet/noisy EN/HI/TA performance (`10/10` A40 STT, `~464 ms` warm median, `139 MB` `whisper-base`). Keep browser/OS dictation enabled when online for noisy rooms and longer Hindi/Tamil utterances.
5. **Final Freeze Verification (`docs/A45_FINAL_BACKEND_FREEZE_REPORT.md`):**
   - Automated suites: **`1,409`** backend+agent, **`295`** core-only, **`33`** currency ML (read-only) — `0` failures.
   - Previously seen regressions (byte-for-byte frozen suites): **A40 `47/47 (100.0%)`**, **A42 `30/32 (93.8%)`**, **A44 `43/44 (97.7%)`**, `0` silent failures, `0` prompt injections.
   - Ready for Vedant frontend integration and joint physical acceptance testing ([`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`](PHYSICAL_ACCESSIBILITY_TEST_PLAN.md)).
