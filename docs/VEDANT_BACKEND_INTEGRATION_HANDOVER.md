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
