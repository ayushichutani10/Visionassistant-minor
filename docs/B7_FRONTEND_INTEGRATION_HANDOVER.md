# Phase B7 — Backend & Frontend Integration Contract and Handover for Vedant

**Backend Checkpoint:** `feat/ai-agent-development` (Phase E1 + E2 complete)
**Frontend Checkpoint Audited (Read-Only):** `origin/feat/frontend-development` at `faf38a4` (`feat: implement phase 5.7 unified accessible results and speech coordination`)
**Status:** Backend integration readiness **PASS**; joint device & agent UI integration **PENDING** Vedant's agent client adapter on `feat/frontend-development`.

---

## 1. Compatibility Audit Against `origin/feat/frontend-development@faf38a4`

Read-only inspection (`git show`) and an isolated Node v22.19.0 test running Vedant's unmodified `api-client.mjs`, `object-detection.mjs`, `ocr.mjs`, `expiry.mjs`, and `currency.mjs` against the live backend (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`, real YOLO11n + Tesseract OCR) verified:

| Area | Status on `faf38a4` | Verified Result Against Current Backend |
| --- | :---: | --- |
| `GET /health` | Implemented | **PASS** — `{"status":"ok","version":"0.1.0"}` matches exactly. |
| `POST /api/v1/analyze` (Object detection) | Implemented | **PASS** — Live `bus.jpg` parsed (`state: "success"`, `5` detections, spoken narration). |
| `POST /api/v1/analyze` (Multilingual OCR) | Implemented | **PASS** — Live label parsed (`state: "success"`, verbatim `result.text`, script-aware `documentSpeech`). |
| `POST /api/v1/analyze` (Expiry date, Hindi) | Implemented | **PASS** — Live label parsed (`date: "2030-12-31"`, `speechLocale: "hi-IN"`). |
| `POST /api/v1/analyze` (Disabled currency, Tamil) | Implemented | **PASS** — `501` mapped to `ApiClientError("currency_disabled")` with Tamil unavailability copy. |
| Fetch security (`credentials: "omit"`, `cache: "no-store"`, `redirect: "error"`) | Implemented | **PASS** — Matches backend privacy requirements. |
| Default backend port | Mismatch (`8001` vs `8000`) | **ACTION NEEDED** — `api-client.mjs` defaults to `http://127.0.0.1:8001`; backend standard is `http://127.0.0.1:8000`. |
| `GET /health/ready` | Not yet implemented | **PENDING FRONTEND** — Add readiness check to show warming/not-ready state cleanly. |
| `/api/v1/agent/*` conversational API | Not yet implemented | **PENDING FRONTEND** — Add agent adapter for capabilities, sessions, analyze, follow-up, clear, delete, revisions, retries, and `speech_segments`. |
| `Accept-Language` CORS header | Backend updated in B7 | **PASS** — Backend `CORSMiddleware` now explicitly allows `Accept-Language` alongside `Authorization`, `Content-Type`, and `X-Expected-Revision`. |
| Service worker (`frontend/sw.js`) | Unregistered placeholder | **SAFE** — Ensure future PWA SW never caches `/api/v1/agent/*`, auth tokens, or photos. |

---

## 2. Authoritative Backend API Contract

### 2.1 Endpoints Summary

| Endpoint | Method | Auth | Content-Type (Request) | Purpose |
| --- | :---: | :---: | --- | --- |
| `/health` | `GET` | None | — | Liveness check (`200`) |
| `/health/ready` | `GET` | None | — | Passive model warm-up & readiness check (`200` / `503`) |
| `/api/v1/analyze` | `POST` | None | `multipart/form-data` | Legacy single-image analysis & fallback (`200` / `500` / `501`) |
| `/api/v1/agent/capabilities` | `GET` | None | — | Feature flags, languages, `detector_warmed`, `max_upload_bytes` (`200`) |
| `/api/v1/agent/sessions` | `POST` | None | Empty body | Create anonymous session + bearer token (`201`) |
| `/api/v1/agent/analyze` | `POST` | Bearer | `multipart/form-data` | Submit photo + query within session (`200` / `500` / `503` / `504`) |
| `/api/v1/agent/followup` | `POST` | Bearer | `application/json` | Conversational follow-up on current session context (`200` / `500` / `503` / `504`) |
| `/api/v1/agent/sessions/{session_id}/clear` | `POST` | Bearer | Empty body | Clear visual context and evidence (`200`) |
| `/api/v1/agent/sessions/{session_id}` | `DELETE` | Bearer | Empty body | Delete session and invalidate token (`204`) |

> **Strict transport rules for `/api/v1/agent/*`:**
> * Query strings on `/api/v1/agent/*` are rejected with `400` before routing (`AgentQueryGuard`).
> * All `/api/v1/agent/*` responses include `Cache-Control: no-store`.
> * Duplicate headers (`Authorization`, `Content-Type`, `Content-Length`, `Transfer-Encoding`, `X-Expected-Revision`, `Origin`, `Host`) or combined `Transfer-Encoding` + `Content-Length` return `400`.
> * `X-Expected-Revision` is allowed **only** on `POST .../clear` and `DELETE .../sessions/{id}` and must match `^[0-9]{1,16}$`.

### 2.2 Required Headers and Authentication

* **CORS allowed origins:** Exact match against `CORS_ORIGINS` (default: `http://localhost:{3000,5173,5500}` and `http://127.0.0.1:{3000,5173,5500}`). Wildcards are stripped; `Access-Control-Allow-Credentials` is never sent.
* **CORS allowed methods:** `GET`, `POST`, `DELETE` (+ automatic `OPTIONS` preflight).
* **CORS allowed headers:** `Accept-Language`, `Authorization`, `Content-Type`, `X-Expected-Revision`.
* **Session Bearer Token:** Returned once by `POST /api/v1/agent/sessions` (`43` URL-safe base64 characters). Send as `Authorization: Bearer <token>` on all session endpoints. Store **only in memory** (never in `localStorage`, `sessionStorage`, `IndexedDB`, cookies, URLs, or logs).
* **Language negotiation:** Set `Accept-Language` (e.g., `en-IN`, `hi-IN`, `ta-IN`, or weighted RFC 9110 list) for early error localization (`400`/`401`/`413`/`415`/`422`/`429`/`503`). On turns, explicit `language` (`en`, `hi`, `ta`, or `-IN` suffix) takes precedence over query language and `Accept-Language`.

### 2.3 Readiness and Capabilities

**`GET /health/ready`** (passive, never loads models or blocks on inference locks):
```json
{
  "status": "ready",
  "ready": true,
  "warmup_enabled": true,
  "warmup_status": "ready",
  "detector_loaded": true,
  "detector_warmed": true,
  "ocr_reader_loaded": true,
  "ocr_reader_warmed": true,
  "agent_enabled": true,
  "version": "0.1.0"
}
```
When `MODEL_WARMUP=true` and warm-up is still running (`"warming"`) or failed (`"failed"`), returns HTTP `503` with `"ready": false`.

**`GET /api/v1/agent/capabilities`**:
```json
{
  "enabled": true,
  "languages": ["en", "hi", "ta"],
  "ocr_languages_available": ["en", "hi", "ta"],
  "detection_weights_available": true,
  "ocr_reader_loaded": true,
  "detector_loaded": true,
  "detector_warmed": true,
  "expiry_configured": true,
  "currency": false,
  "cloud_planning": false,
  "max_upload_bytes": 10485760
}
```
* **Capability-based UI gating:** Check `enabled` before starting an agent session (fall back to `/api/v1/analyze` if `false`). Check `currency === false` to keep currency unavailable/disabled in UI guidance. Enforce `max_upload_bytes` (capped at `10 MiB`) and accepted formats (`JPEG`, `PNG`, `WebP`, `<= 4096 px` per side) client-side before upload.

### 2.4 Session Lifecycle, Revisions, and Idempotent Retries

**1. Create Session (`POST /api/v1/agent/sessions`) — HTTP `201`:**
```json
{
  "session_id": "ses_...",
  "token": "<43-char-opaque-token>",
  "revision": 0,
  "idle_seconds": 900,
  "lifetime_seconds": 3600,
  "evidence_seconds": 120,
  "retry_seconds": 30
}
```

**2. Analyze Image (`POST /api/v1/agent/analyze`) — `multipart/form-data`:**
* Required fields: `session_id`, `request_id` (UUID v4), `expected_revision` (integer string, e.g. `"0"`), `query` (`1..2000` chars), `image` (JPEG/PNG/WebP file `<= max_upload_bytes`).
* Optional fields: `mode` (`"auto"`, `"object"`, `"ocr"`, `"expiry"`, default `"auto"`), `language` (`en`/`hi`/`ta`/`-IN`), `ocr_languages` (comma-separated `en,hi,ta`).
* Response (`200`, or `500`/`503`/`504` with full `Result` envelope):
```json
{
  "schema_version": "1",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "session_id": "ses_...",
  "revision": 1,
  "image_revision": 1,
  "status": "completed",
  "language": "en",
  "response_text": "Text detected.\nEXP 31 DECEMBER 2030",
  "speech_segments": [
    {"kind": "observation", "language": "en", "text": "Text detected."},
    {"kind": "source", "language": null, "text": "EXP 31 DECEMBER 2030"}
  ],
  "observations": [
    {"tool": "read_text", "assessment": "observed", "confidence": 0.96, "text": "EXP 31 DECEMBER 2030", "objects": null, "date": null, "precision": null, "date_status": null}
  ],
  "warnings": [],
  "clarification": null,
  "recapture": null,
  "earlier_photo": false,
  "replayed": false,
  "processing_time_ms": 42.1
}
```
*(Note: `speech_segments` uses `kind` in `{"guidance", "observation", "source", "warning"}`. Verbatim OCR segments have `kind: "source"` and `language: null` — pass `segment.text` through Vedant's script-aware `documentSpeech()` without translating or altering characters!)*

**3. Conversational Follow-up (`POST /api/v1/agent/followup`) — `application/json`:**
```json
{
  "session_id": "ses_...",
  "request_id": "661f9511-f30c-52e5-b827-557766551111",
  "expected_revision": 1,
  "query": "When does it expire?"
}
```
* Reuses cached session image/evidence within `evidence_seconds` (`120 s`) without re-uploading or running redundant OCR when evidence is already available.
* After `120 s` (or after `/clear`), follow-ups requiring visual evidence return `200` with `status: "image_required"` and localized capture guidance.

**4. Idempotent Retry & Revision-Conflict Rules:**
* **Retry:** If a network error/abort/timeout leaves a turn result unknown, the user may explicitly retry by resending the **exact same** `request_id`, `expected_revision`, `query`, metadata, and (for `/analyze`) image bytes within `retry_seconds` (`30 s`). The server replays the committed result without incrementing `revision` again. Never auto-retry silently.
* **Revision conflict (`409`):**
  * `code: "stale_revision"` — Response includes `"revision": <current_server_revision>`. Update local revision only after showing context status; never silently re-send an old turn under a new revision.
  * `code: "busy"` — Another turn is currently executing on this session (`revision` may be `null`). Wait for completion before retrying.
  * `code: "request_conflict"` or `"retry_unavailable"` — Do not reuse the old `request_id`; start a fresh user operation or clear/recreate session.

**5. Clear & Delete:**
* `POST /api/v1/agent/sessions/{session_id}/clear` with `Authorization: Bearer <token>` and `X-Expected-Revision: <rev>` -> `200` `{"session_id": "...", "revision": <rev+1>}`.
* `DELETE /api/v1/agent/sessions/{session_id}` with `Authorization: Bearer <token>` and `X-Expected-Revision: <rev>` -> `204 No Content`.

### 2.5 Error Status Codes (`PublicError` vs `Result`)

| HTTP Status | Envelope | Common `code` / `status` | Frontend Handling |
| :---: | --- | --- | --- |
| `400` | `PublicError` | `invalid_request`, `invalid_multipart`, `duplicate_field`, `disconnected` | Announce localized `message`; check upload payload. |
| `401` | `PublicError` | `inaccessible` (`WWW-Authenticate: Bearer`) | Session expired/deleted/invalid; discard token in memory, clear UI context, start a new session. |
| `403` | `PublicError` | `origin_denied` | Check `CORS_ORIGINS` exact origin + port configuration. |
| `409` | `PublicError` | `busy`, `stale_revision`, `request_conflict`, `retry_unavailable` | Reconcile `revision` or wait for active turn; do not silently mutate retries. |
| `413` | `PublicError` | `too_large` | Photo exceeded `max_upload_bytes` (`<= 10 MiB`); compress or retake. |
| `415` | `PublicError` | `unsupported_image`, `media_type` | Ensure JPEG/PNG/WebP image and `multipart/form-data` (for `/analyze`) or `application/json` (for `/followup`). |
| `422` | `PublicError` | `missing_image`, `empty_image`, `invalid_image`, `image_dimensions`, `invalid_request` | Announce localized `message` and prompt retake when image-related. |
| `429` | `PublicError` | `capacity` | Backend ingress or session limit (`32` sessions / `8` ingress) reached; pause and retry later. |
| `500` | `Result` or `PublicError` | `status: "error"` / `service_error` | Advance `revision` if `Result` returned; announce localized message. |
| `501` | `AnalyzeResponse` (legacy) | `not_implemented` (disabled currency) | Keep currency disabled; offer supported tasks. |
| `503` | `Result` or `PublicError` | `agent_disabled`, `unavailable` (`execution_busy`, `ocr_weights_unavailable`) | On `agent_disabled`, offer `/api/v1/analyze` fallback. On `execution_busy`, announce temporary busy message and allow retry. |
| `504` | `Result` or `PublicError` | `status: "timeout"`, `turn_timeout`, `ingress_timeout` | Explain timeout; allow explicit retry with same `request_id` if within `30 s`. |

---

## 3. Recommended Local Configuration & Remaining Frontend Handover Tasks for Vedant

### Recommended Backend Command for Joint Development
```sh
MODEL_WARMUP=true AGENT_ENABLED=true AGENT_PLANNER_PROVIDER=deterministic \
AGENT_CLOUD_ALLOWED=false CURRENCY_ENABLED=false \
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5500,http://localhost:3000 \
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
~/.venvs/visionassistant-agent/bin/python -m uvicorn backend.app.main:app \
  --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```
*(If keeping `DEFAULT_API_BASE_URL = "http://127.0.0.1:8001"` temporarily on the frontend branch, pass `--port 8001` or align `DEFAULT_API_BASE_URL` to `8000`.)*

### Remaining Frontend Work (Vedant-Owned)
1. **Align backend base URL / port** (`8000` recommended; allow runtime configuration via query/env without persisting credentials).
2. **Add `GET /health/ready` & `GET /api/v1/agent/capabilities` startup probe** to detect `warmup_status`, `agent_enabled`, `max_upload_bytes`, and `currency: false` cleanly.
3. **Implement in-memory Agent API client module** (`createAgentClient`) supporting `POST /sessions`, `POST /analyze`, `POST /followup`, `POST /sessions/{id}/clear`, `DELETE /sessions/{id}`, monotonic `revision`, `30 s` explicit idempotent retry closure, `409` conflict reconciliation, `401` session reset, `Accept-Language` header, and graceful fallback to legacy `/api/v1/analyze` when `capabilities.enabled === false`.
4. **Render and speak typed `speech_segments`**: speak `guidance`/`observation`/`warning` with `segment.language` (`en-IN`/`hi-IN`/`ta-IN`) and route `kind: "source"` (`language: null`) through the existing script-aware `documentSpeech()` helper.
5. **Keep PWA service worker (`frontend/sw.js`) strictly network-only** for all `/api/v1/*` routes (no caching of bearer tokens, photos, or session outputs).
6. **Run joint device accessibility & integration tests** (camera permissions, voice start/cancel, screen readers, keyboard focus, retake/recapture flows, overload/timeout recovery) once the frontend agent adapter is ready.
