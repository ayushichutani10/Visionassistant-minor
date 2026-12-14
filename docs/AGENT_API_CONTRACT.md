# Agent interface and proposed HTTP contract

**Implemented through B5.** The B2 planner and B3 executor are internal interfaces. The existing `POST /api/v1/analyze` remains available. The [B5 session layer](AGENT_SESSION_CONTEXT.md) is process-local. There is no public agent route. Currency recognition remains disabled.

**Planned integration.** Under the [approved roadmap](AGENT_DEVELOPMENT_ROADMAP.md#planned-phases-and-acceptance-criteria), B6 will integrate the public agent API, B7 will connect the frontend and B8 will verify release readiness.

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

`POST /api/v1/analyze` retains its existing contract. Explicit modes, response-language versus OCR-profile behavior, envelopes and HTTP codes are unchanged. No agent route is registered through B5. The existing frontend can continue using the Phase 3.8 handover. [Existing API](API_CONTRACT.md) · [Frontend handover](FRONTEND_INTEGRATION.md)

## Internal B4 output and B5 inputs to the API

The [B4 entry point](AGENT_ORCHESTRATION.md) returns an internal typed response with text, speech segments, warnings, evidence and timing. Source segments preserve OCR with unknown language. It handles partial results, unsupported requests, clarification, recapture and cancellation within one turn deadline. Keep English, Hindi and Tamil response preferences separate from the OCR language profile. Preserve source scripts and uncertainty.

B5 binds follow-ups, pending clarification, image versions, evidence and bounded retries to a server-held owner. The internal session identifier alone grants no access. A B6 image reference can identify retained evidence only. Fresh inference needs a new upload. Check revisions and expiry before reuse. Retakes invalidate earlier image references and stale work. The B6 handler must verify the caller's capability before accessing existing session data.

## B6 proposed chat endpoint

The proposed `POST /api/v1/agent/chat` accepts multipart data with one optional image and at most eight text fields. B6 must register the route, test the new contract and pass existing `/api/v1/analyze` regression tests. Internet exposure depends on the B8 deployment checks.

| Field | Proposed contract |
| --- | --- |
| `query` | Required user request or clarification answer, 1–2,000 characters |
| `image` | Optional JPEG, PNG or WEBP, existing size and dimension limits |
| `image_ref` | Optional opaque reference to an unexpired image owned by the session |
| `session_id` | Optional, omit for a new session |
| `request_id` | Required UUID for deduplication |
| `expected_revision` | Required integer for an existing session |
| `language` | Optional en, hi, ta or supported -IN alias |
| `ocr_languages` | Optional supported document-language list |
| `clarification_id` | Optional reference to the pending question |

Reject simultaneous image and image reference. Reuse recent context only when the target image is clear. Existing sessions require a server-issued capability in a header, provisionally `X-Agent-Session-Token`. A session ID alone grants no access. B6 must define secure capability issuance and CORS exposure. Enforce upload size, field, file and dimension limits before admitting work. Bound concurrent validation and preprocessing off the event loop. Internet deployment additionally requires authentication and rate limiting.

The proposed response includes `schema_version`, `request_id`, `session_id`, `revision`, `status`, `language`, `response_text`, `spoken_response`, `speech_segments`, `image_ref`, `tool_results`, `confidence`, `uncertainty`, `clarification`, `recapture`, `error` and `processing_time_ms`.

| Response field | Meaning |
| --- | --- |
| `status` | completed, partial, clarification_required, image_required, recapture_required, unavailable or error |
| `language` | Requested, detected and resolved language |
| `speech_segments` | Text with known language and segment type |
| `tool_results` | Validated evidence tied to image version and call ID |
| `confidence` | Overall null, with separate per-tool and per-observation scores |
| `clarification` | ID, reason, localized question and optional choices |
| `recapture` | Reasons, localized guidance and image to replace |
| `error` | Stable code, localized message, retryability and action |
| `processing_time_ms` | Total request processing, distinct from tool timing |

Do not combine detection and OCR scores into a fabricated overall probability. Expiry may have a successful calculation with an unknown or ambiguous domain status. Raw OCR retains its source script.

| HTTP code | Proposed behavior |
| --- | --- |
| 200 | Result, partial result, clarification, image/recapture request or expected unavailable capability |
| 400 | Malformed multipart |
| 401 | Missing or invalid capability |
| 404 | Unknown session or inaccessible image reference |
| 409 | Stale revision, busy session or conflicting request ID reuse |
| 410 | Known expired session |
| 413 / 415 / 422 | Upload or schema validation |
| 429 | Admission or rate limit |
| 503 | No usable execution capacity |
| 504 | Deadline exceeded without usable output |
| 500 | Unexpected sanitized failure |

Use no-store responses. Return useful partial results when possible. Identical retries within the bounded idempotency window reuse a completed response. Browser cancellation does not establish that native inference stopped. B6 must test cancellation, busy workers, stale references and responses with no usable evidence. Map the internal outcomes to the public status and error fields without exposing native exceptions or serializing the internal result wholesale.

## Implemented B3 internal execution contract

Construct `ExecutionEngine(AgentSettings(enabled=True))` only in a trusted internal caller. Ordinary application defaults remain disabled. Call `await engine.execute(validated_plan, trusted_image_context, deadline=absolute_monotonic_deadline)`. Pass `EXECUTABLE_TOOLS` to the planner to advertise the exact execution allowlist. The B2 vocabulary still contains future quality/currency identifiers, but the B3 registry cannot execute them.

`TrustedImageContext(prepared)` transfers ownership of an existing validated `PreprocessedImage`. `from_upload(source, settings)` performs the existing validation and preprocessing once at trusted synchronous ingress. Future async routes must perform that preparation with bounded admission off the event loop. A context can be claimed once; reusing an active or consumed context fails without closing another call's buffers. There is no image lookup by path, URL, request ID or provider-supplied reference.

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

The internal result may contain sensitive OCR text and must not be logged, persisted or sent to providers. B6 must select only the fields authorized for the requesting owner. [Execution ownership and evidence](AGENT_TOOL_EXECUTION.md)

## B7 planned frontend integration

Send final transcripts once, bind image references to captured JPEG Blobs, preserve explicit `/analyze` modes, and handle clarification and recapture. Store capabilities in memory, update references after retakes and exclude API data from PWA caches. Speak the returned response once, keep visible results and raw OCR, support typed input and image picking, and provide controls for speech cancellation and repetition. Coordinate live regions with speech to avoid duplicate announcements.

Review the approved frontend tip with Vedant before B6 contract agreement and B7 implementation. Browser permissions, voice availability, secure camera access, keyboard navigation, screen-reader behavior and PWA lifecycle require joint device testing. These checks remain open at B4.

## B8 planned release verification

Repeat backend and client contract checks under load and after restart. Verify HTTPS, authentication, rate limits, secret handling, CORS, cache exclusions, session cleanup, worker recovery, shutdown and rollback. Record accessibility results, performance measurements, limitations and team approval before deployment. [Safety and privacy requirements](AGENT_SAFETY_DESIGN.md)
