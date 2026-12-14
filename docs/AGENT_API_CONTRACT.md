# Agent interface and HTTP contract

**Implemented through B6.** The B2 planner and B3 executor are internal interfaces. The existing `POST /api/v1/analyze` remains available. The [B5 session layer](AGENT_SESSION_CONTEXT.md) is process-local. The optional HTTP interface defaults to disabled. Currency recognition remains disabled.

**Planned integration.** Under the [approved roadmap](AGENT_DEVELOPMENT_ROADMAP.md#planned-phases-and-acceptance-criteria), B7 will connect the frontend and B8 will verify release readiness.

## B2 implemented interface

B2 exposes an internal asynchronous planning interface. `plan_request(context, settings, allowed_tools=..., provider=..., deadline=...)` returns a strict `PlanResult`. Provider adapters implement `plan(planner_context, allowed_tools, deadline)`. B3 adds the separate internal execution interface described below.

Supported provider statuses are `ok`, `unavailable`, `timeout`, `invalid_output` and `refused`. Successful results contain a plan, provider/model metadata and optional sanitized fallback provenance. Failures contain a bounded error code and no plan. Plans contain schema version `1`, a bounded goal, an action, at most four steps and an optional clarification code. No tool is executed.

The immutable `PlannerContext` fields are `query`, `mode`, `language`, `image_available`, `ocr_languages` and `approved_cloud_query`. The approved cloud query is excluded from ordinary serialization and supplied explicitly by a trusted caller. Existing language aliases and explicit modes are reused.

A hypothetical reading-plus-expiry proposal has this shape. It is test data, not an observed recognition result.

```json
{
  "schema_version": "1",
  "goal": "read_text_and_check_expiry",
  "action": "execute",
  "steps": [
    {"id": "s1", "tool": "read_text", "arguments": {"image": "current"}, "depends_on": []},
    {"id": "s2", "tool": "check_expiry", "arguments": {"image": "current", "ocr_step_id": "s1"}, "depends_on": ["s1"]}
  ],
  "clarification_code": null
}
```

`recognize_currency` exists in the schema vocabulary for later integration. It is filtered out of available tools and rejected by proposal validation even if a caller supplies it in an allowlist. A currency goal cannot request a photo as a way around this policy.

## Existing HTTP compatibility

`POST /api/v1/analyze` retains its existing contract. Explicit modes, response-language versus OCR-profile behavior, envelopes and HTTP codes are unchanged. B6 leaves the legacy route independent of session credentials. The existing frontend can continue using the Phase 3.8 handover. [Existing API](API_CONTRACT.md) · [Frontend handover](FRONTEND_INTEGRATION.md)

## Internal B4 output and B5 inputs to the API

The [B4 entry point](AGENT_ORCHESTRATION.md) returns an internal typed response with text, speech segments, warnings, evidence and timing. Source segments preserve OCR with unknown language. It handles partial results, unsupported requests, clarification, recapture and cancellation within one turn deadline. Keep English, Hindi and Tamil response preferences separate from the OCR language profile. Preserve source scripts and uncertainty.

B5 binds follow-ups, pending clarification, image versions, evidence and bounded retries to a server-held owner. The internal session identifier alone grants no access. The image revision identifies authorized retained evidence only. Fresh inference needs a new upload. Check revisions and expiry before reuse. Retakes invalidate earlier image references and stale work. The B6 handler verifies the caller's capability before accessing existing session data.

## B6 public agent endpoints

Use the six requested versioned operations under `/api/v1/agent`. Separate multipart analysis from JSON follow-ups so image admission, parsing and size limits apply only where needed. Explicit creation separates token issuance from results. B5 already binds one latest evidence revision to the owner. The previous combined chat proposal and client-selected image references are retired. A bearer header replaces the provisional custom token header.

| Method and relative path | Input | Successful result |
| --- | --- | --- |
| GET `/capabilities` | None | 200 availability snapshot, including when disabled |
| POST `/sessions` | Empty body | 201 identifier, bearer token, revision 0, idle, lifetime, evidence and retry limits in seconds |
| POST `/analyze` | Bearer and multipart turn with one image | 200 turn result |
| POST `/followup` | Bearer and JSON turn without image | 200 turn result |
| POST `/sessions/{session_id}/clear` | Bearer, X-Expected-Revision integer header, empty body | 200 cleared, session ID and incremented revision. Token remains valid |
| DELETE `/sessions/{session_id}` | Same headers, empty body | 204 empty. Token revoked |

Use `Authorization: Bearer <token>` for protected calls. Use a single unsigned decimal X-Expected-Revision header for clear and delete only. Send revisions in the body for turns. Use UTF-8 text fields and one unambiguous form-data disposition per part. No cookies, client owners, provider settings, tool proposals, stored observations, URL parameters or extra fields. Always check the HTTP status and body together. The server accepts explicit origins. Disabled execution returns 503 and hides the agent paths from default OpenAPI. Enable locally and restart for the full schema at `/openapi.json` and interactive documentation at `/docs`. See [mobile integration](AGENT_FRONTEND_INTEGRATION.md) and [HTTP examples](AGENT_API_EXAMPLES.md).

### Turn schema

| Field | Constraint |
| --- | --- |
| session_id | Required 43-character URL-safe session locator bound to this bearer |
| request_id | Required lowercase canonical UUID. Generate with crypto.randomUUID() |
| expected_revision | Required integer from 0 through 2⁵³−1. Use a decimal field in multipart |
| query | Required nonblank text up to 2,000 characters |
| language | Optional en, hi or ta. The normalizer also accepts -IN aliases. Omit to use session preference or infer |
| ocr_languages | Optional comma-separated supported language codes, up to 17 characters. Preserve profile order |
| mode | Optional auto, ocr, object, expiry or currency. Currency always yields unsupported |
| image | Required only on analyze. JPEG, PNG or WebP by contents, up to 10 MiB and 4,096 pixels per side |

Each admitted B5 turn returns the current revision, including recognized failure outcomes. An eligible identical retry uses the original ID, revision and inputs. Only the latest eligible result can replay for up to 30 seconds. Earlier attempts, conflicting inputs or stale revisions can return 409. Replacements invalidate previous evidence. A repeated upload still incurs validation and fingerprinting. See [lost-response recovery](AGENT_FRONTEND_INTEGRATION.md#recovering-a-lost-response) before retrying a turn or control. Session lifetime is at most one hour, idle timeout 15 minutes and evidence lifetime two minutes. Reuse does not extend the image lifetime. See [session limits](AGENT_SESSION_CONTEXT.md).

### Response schema

`Result` has schema_version "1", request_id, session_id, revision, image_revision, status, language, response_text, speech_segments, observations, warnings, clarification, recapture, earlier_photo, replayed and processing_time_ms. Timing covers the B5 call, excluding HTTP parsing, preprocessing and network transit. A replay reports the time to retrieve the result. The earlier_photo flag describes evidence reuse and replayed describes retry handling.

Speech segments carry kind, text and nullable language. Source text preserves the original OCR script. Render as inert text. Each observation has a tool name, assessment and nullable confidence. Optional evidence includes OCR text, objects with label, coarse position and confidence, or date, precision and date_status. Intermediate text is omitted for an expiry-only goal and when interruption leaves the final goal unknown. No internal planner, credentials, provider data, file paths, raw image, bounding boxes or arbitrary native errors are returned. A missing image has recapture code new_image. Other recapture codes include blurry, too_dark, too_bright, unreadable_text and date_label. Use the localized response_text for guidance.

### Status and error handling

| HTTP | Meaning |
| --- | --- |
| 200 | completed, partial, no_result, clarification_required, image_required, recapture_required, unsupported or cancelled. A disconnect can prevent delivery |
| 201 / 204 | Session created / deleted |
| 400 | Malformed input, duplicate fields or headers, forbidden query string, disconnected upload |
| 401 | Missing, invalid, expired, deleted or mismatched capability. No existence distinction via 404 or 410 |
| 403 | Disallowed browser origin |
| 409 | Busy session, stale revision, request conflict or unavailable retry |
| 413 / 415 / 422 | Exceeded byte limit / unsupported media / invalid metadata, image or revision header |
| 429 | Bounded session, request or preparation admission exhausted |
| 500 | Sanitized service failure or turn with status error |
| 503 | Agent disabled, or turn with unavailable service or worker capacity |
| 504 | Body or preparation timeout, expired turn budget or tool timeout without usable result |

Transport errors use `PublicError` with status error, stable code, localized message, language and nullable revision. Early errors use the first Accept-Language prefix when supported, otherwise English. A known 409 revision can help reconcile state. A 500, 503 or 504 may instead contain a complete turn result with request_id and revision. The exact alternatives are published in enabled OpenAPI. Clear and delete are revision-checked controls without turn replay. Unmatched routes and unsupported methods use framework 404 and 405 responses.

### Readiness and budget

`/health` reports the running process. Capabilities reports enabled, languages, ocr_languages_available, detection_weights_available, ocr_reader_loaded, detector_loaded, expiry_configured, currency, cloud_planning and max_upload_bytes. File presence and cache occupancy are advisory. They do not demonstrate usable or fully warmed models. No implicit startup prediction runs.

Allow up to 20 seconds for a turn body, five for empty control bodies and ten for preparation. The sequential budgets total up to 45 seconds for analysis, 35 seconds for a follow-up and five seconds for a control body. Scheduling, serialization, network transit and proxy buffering can add time. These are processing budgets. End-to-end latency can vary. The absolute 15-second turn budget starts at B5 entry following authorization and preparation. It includes retry resolution, graph work and session publication. It cannot extend the six-second OCR, five-second detection or one-second expiry cap. At most four tool operations, two inferences and two shared native slots remain available. The HTTP path always uses the deterministic planner. See [privacy, admission and lifecycle](AGENT_SAFETY_DESIGN.md#b6-http-security-and-lifecycle).

## Implemented B3 internal execution contract

Construct `ExecutionEngine(AgentSettings(enabled=True))` only in a trusted internal caller. Ordinary application defaults remain disabled. Call `await engine.execute(validated_plan, trusted_image_context, deadline=absolute_monotonic_deadline)`. Pass `EXECUTABLE_TOOLS` to the planner to advertise the exact execution allowlist. The B2 vocabulary still contains future quality/currency identifiers, but the B3 registry cannot execute them.

`TrustedImageContext(prepared)` transfers ownership of an existing validated `PreprocessedImage`. `from_upload(source, settings)` performs the existing validation and preprocessing once at trusted synchronous ingress. B6 performs that preparation with bounded admission off the event loop. A context can be claimed once; reusing an active or consumed context fails without closing another call's buffers. There is no image lookup by path, URL, request ID or provider-supplied reference.

| Tool | Input and result | Preconditions and errors | Initial deadline |
| --- | --- | --- | --- |
| detect_objects | Prepared image to DetectionResult, per-object scores | Valid image and local weights, missing model or inference failure | 5 seconds |
| read_text | Prepared image and OCR profile to OCRResult, region/mean scores | Installed language files, empty text remains a domain result | 6 seconds |
| check_expiry | Verified same-image OCR result to ExpiryResult, overall confidence null | OCR dependency, ambiguous/unknown dates preserved | 1 second after OCR |
| assess_image_quality | Not registered; existing ImageQuality accompanies every successful observation | Execution unavailable | None |
| recognize_currency | Not registered | Execution unavailable regardless of currency runtime settings | None |

These deadlines are enforced in B3. `ExecutionLimits` can lower them, with a maximum overall execution budget of 15 seconds and two native inferences. An optional absolute deadline can only shorten that budget. A response timeout does not kill native work or free its worker slot.

`ExecutionResult` contains `status`, ordered `steps`, sanitized `error_code`, optional planning `clarification_code` and total `processing_time_ms`. Each `StepExecution` contains `step_id`, `tool`, `status`, typed `observation` or null, duration, error code and preceding dependency outcomes (`satisfied`/`failed`). Observations contain the original typed service data, available confidence, warnings and image quality. No `spoken_response` or generated assistant prose is exposed. Expiry confidence remains null.

Steps and aggregate results share the statuses `ok`, `no_result`, `clarification_required`, `unavailable`, `timeout`, `cancelled` and `error`. Only a step can report `dependency_failed`. Only an aggregate result can report `partial_success` or `image_required`.

Successful execution cannot establish that an expiry date is readable or a path is safe. Inspect domain results and warnings. Empty OCR is a completed dependency, allowing expiry to return `no_readable_text`. An OCR error or timeout blocks expiry. Successful independent steps survive another tool's failure.

Cancellation while waiting returns a structured terminal result, preserving prior evidence when present; callers must inspect `cancelled`/`partial_success` and `error_code`. It intentionally does not propagate task cancellation after the executor has started handling a step. Unstarted tasks remain the caller's responsibility. B4 maps either cancellation outcome to a terminal cancelled response and retains prior evidence.

The internal result may contain sensitive OCR text and must not be logged, persisted or sent to providers. B6 selects only the fields authorized for the requesting owner. [Execution ownership and evidence](AGENT_TOOL_EXECUTION.md)

## B7 planned frontend integration

Send final transcripts once, bind image references to captured JPEG Blobs, preserve explicit `/analyze` modes, and handle clarification and recapture. Store capabilities in memory, update references after retakes and exclude API data from PWA caches. Speak the returned response once, keep visible results and raw OCR, support typed input and image picking, and provide controls for speech cancellation and repetition. Coordinate live regions with speech to avoid duplicate announcements.

Review the approved frontend tip with Vedant before B6 contract agreement and B7 implementation. Browser permissions, voice availability, secure camera access, keyboard navigation, screen-reader behavior and PWA lifecycle require joint device testing. These checks remain open at B4.

## B8 planned release verification

Repeat backend and client contract checks under load and after restart. Verify HTTPS, authentication, rate limits, secret handling, CORS, cache exclusions, session cleanup, worker recovery, shutdown and rollback. Record accessibility results, performance measurements, limitations and team approval before deployment. [Safety and privacy requirements](AGENT_SAFETY_DESIGN.md)
