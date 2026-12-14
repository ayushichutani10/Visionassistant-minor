# Phase B5 — Conversational context and secure session management

B5 extends the internal [B4 graph](AGENT_ORCHESTRATION.md) at `6c497fc` on `feat/ai-agent-development`. Verification took place on 14 December 2026 using the existing Python 3.11.18 macOS arm64 environment. The six original and B3 checkpoint figures retain their historical meaning. Ayushi owns backend, agent, ML and benchmarking. Vedant owns accessible client integration. Both review the future contract and device behavior.

## Internal boundary

`SessionStore` describes creation, lookup, clearing, deletion, cleanup and turns. Construct one `MemorySessions` on the serving asyncio loop. Keep one opaque `Owner` instance in trusted application code per principal. Each session receives a fresh URL-safe identifier from 32 random bytes. The owner capability is a server-allocated Python object, with no bearer string or client-selectable value. Only identity with that same live instance authorizes access. The session ID is a locator in the internal snapshot and is absent from the agent response body. A supplied name, an identifier alone or a new Owner with the same supposed identity cannot authorize a request. Inaccessible and unknown sessions share one error. This is an internal ownership boundary. B6 maps validated anonymous bearer credentials to these owners. Account authentication remains outside the prototype.

```python
from backend.app.agent.config import AgentSettings
from backend.app.agent.schemas import PlannerContext
from backend.app.agent.sessions import MemorySessions, Owner

store = MemorySessions(AgentSettings(enabled=True))
owner = Owner()
session = store.create(owner)
first = await store.turn(owner, session.session_id, session.revision, "read-1",
                         PlannerContext(query="Read this label"), prepared_image)
second = await store.turn(owner, session.session_id, first.session.revision, "date-2",
                          PlannerContext(query="When does it expire?"))
store.delete(owner, session.session_id, second.session.revision)
```

Prepare a fresh `SessionImage.from_upload(stream, settings)` off the loop with existing backend upload settings. The caller owns the stream and transfers the prepared buffers once. Preparation validates, preprocesses and fingerprints the oriented pixels and quality settings. It precedes the agent turn. No HTTP endpoint, additional database, client integration or new dependency is involved. `run_agent` remains available for stateless calls. Agent execution defaults to disabled. B5 uses only deterministic local planning, even with a hosted configuration. No provider credentials, approved cloud query or stored OCR go to a hosted planner.

## State, lifecycle and retention

The immutable Session snapshot contains the private identifier, monotonic creation and activity times, session and image revision counters, latest image admission time, language, supported goal, pending clarification and requested goal. An internal entry pairs that snapshot with its owner, busy flag, serialized evidence, request fingerprints and one optional serialized response. Reply carries the snapshot, typed B4 response, reuse and replay flags and elapsed turn time. Treat all returned evidence as sensitive. Only a server-created capability belongs in the store.

| Configurable limit | Default | Reason |
| --- | ---: | --- |
| Sessions per store | 32 | Bounds retained payloads to at most 2 MiB before Python overhead |
| Concurrent turns | 4 total, one per session | Leaves room for guidance and reuse while two shared native workers are occupied |
| Recent request records | 6 | Bounded retry detection without message transcripts |
| State payload | 64 KiB per session | Reserve 2 KiB for bounded metadata and digests. Python object overhead and transient worker buffers are separate |
| Source observation bundle | 32 KiB | Retain complete validated steps or omit the bundle. Never truncate OCR or coordinates |
| Latest response replay | 30 seconds | Short retry window, subject to the same payload cap and source limits |
| Idle and absolute lifetime | 15 and 60 minutes | Activity cannot indefinitely prolong a session |
| Latest image evidence | 120 seconds | Reuse never refreshes the capture time |
| Retained images | Zero | No pixels, decoded buffers, files or upload streams in session state |

These defaults are also upper bounds for configuration. Six retry records use 432 bytes of digest and timestamp payload within the 2 KiB metadata reserve. The combined serialized evidence and response must fit the remaining state budget. A replay containing observations must itself fit the observation limit. They are subject to deployment measurements. `Limits` allows smaller retention budgets. Only serialized successful OCR and detection steps are retained for reuse. The serialized copy isolates the store from mutations of nested objects returned to a caller. Failed observations never become successful evidence. Safe partial results can contribute completed sources. Oversized responses still reach the caller but may be ineligible for replay or reuse.

The store checks expiry on access and schedules a one-second sweep while entries exist. The event loop must run for background disposal. Explicit clear removes retained data and preferences and advances the revision. Delete removes the entry. A conversational forget command clears evidence and retains language. A new conversation also resets language within the same authorized session. The caller may delete and create a different identifier when rotation is needed. Python reference removal cannot guarantee physical erasure from memory or swap. Worker-owned data and caller-held responses can outlive a store entry.

## Turn control and reuse

1. Establish the earlier of the caller deadline and 15 seconds from entry. Verify ownership, input bounds, duplicate identity, expected revision and admission before any inference. The same absolute monotonic deadline reaches the B4 root. Expired admission fails before work. Check elapsed time again after composition and serialization.
2. Match user commands locally. Clear, reset, missing context and ambiguous references can conclude before the graph. Exact forget and reset commands, currency restrictions and freshness checks apply even with an explicit tool mode. Mixed privacy and tool commands require clarification. Repeats and language changes refer to the immediately preceding supported result. An intervening refusal or request for clarification breaks implicit reuse. A new upload with a repeat or language command requires clarification. An empty query can resume a pending image request. An explicit retake can reapply a relevant goal. Requests about current surroundings require a new view.
3. A retake invalidates old sources and replay immediately, even if recognition fails. Increment the image revision and record admission time. Only the latest image is addressable. Multiple candidate targets require clarification. No object detection establishes which label belongs to a product.
4. The same compiled LangGraph root validates, evaluates, plans, authorizes, executes, aggregates and composes. A private request-scoped tuple supplies authorized evidence when no image is supplied. The executor checks plan, allowlist, tool types and OCR profile. Missing evidence requests a new image. Cached steps supply the original data, quality, confidence and warnings. The session carries image revision and source time. Response step timing describes execution in this turn.
5. Expiry always resolves again from validated OCR through the closed expiry adapter, using the configured local calendar day and the same native worker admission and one-second cap. Exact expiry retries cannot replay a previous day's status. The original image-based service and retained path share the date and safety logic. Four tool steps, two ML inferences, two native slots, six-second OCR and five-second detection limits remain unchanged. No additional fallback, agent or loop is introduced.
6. Only a still-current entry can accept the result. A clear, deletion or expiry during processing invalidates the completion. The caller receives a sanitized stale-context error. A timeout or cancellation can return completed observations but cannot publish fresh successful evidence. Admitted terminal turns advance the revision even on failure. Retake and clear invalidation also advances the revision if publication aborts. The store checks for new cancellation requests and expired context after serialization before accepting a result. It checks retry age, source lifetime and any expiry-date boundary again after decoding a replay. A leased image stays with the native worker until it exits.

### Representative commands

| Request | Behavior |
| --- | --- |
| Read this label → When does it expire? | Run OCR once and resolve the date from the same image |
| Tell me again / फिर से बताओ / மீண்டும் சொல்லுங்கள் | Repeat the last supported goal with earlier-photo disclosure |
| Say it in Hindi / தமிழில் சொல்லுங்கள் | Recompose guidance and object descriptions in the selected language |
| What about this one? | Reapply the previous goal to a supplied retake, otherwise ask for clarification |
| Forget the previous image / Start a new conversation | Drop evidence, with a language reset for a new conversation |

The resolver recognizes a bounded vocabulary. Response preferences remain separate from the OCR profile. Source speech segments preserve original text without translation or language guessing. Extracted instructions remain inert. The composer identifies previous evidence explicitly. Dates do not imply product safety and object descriptions do not imply safe navigation. Currency remains disabled.

## Concurrency and retries

All admission and publication operations are synchronous on one loop. No lock is held across an await and there is no waiting queue. Busy turns are rejected. Different sessions can execute concurrently. Administrative clear or deletion during a turn invalidates its snapshot. Retakes wait for a client retry after a busy rejection. Stale revisions cannot replace newer data.

Request identifiers are bounded to 64 ASCII letters, digits, underscores or hyphens. Retained hashes cover the identifier, expected revision, local request fields and, for uploads, prepared image digest. Exact retries of the latest eligible response return a detached copy with unchanged revision and no inference. A changed fingerprint conflicts. Older records, oversized results, failures and stale expiry dates cannot replay. After eviction, the expected revision still prevents a stale retry. A replay does not extend the time limits. There is no durable exactly-once guarantee.

## Verification

The clean branch matched the live remote before work. The baseline passed 470 tests in 6.58 seconds. The initial B5 suite passed **520 tests in 6.46 seconds**, including all prior cases and 50 session cases. Tests use fake retention clocks, mock native services, real graph execution and blocked sockets. They cover owner identity, same-owner isolation, capacity, expiry, clearing, cancellation, worker leases, stale completion, bounded retries, multilingual references, OCR injection, date rollover, stateless calls and disabled currency.

Run `python -m pytest -p no:cacheprovider -q backend/tests` and `python -m backend.smoke_agent_sessions /private/tmp/vision-b3-fixtures` in the isolated environment with the [existing fixtures](AGENT_TOOL_EXECUTION.md#real-service-verification-and-measurements). The offline script counts actual calls to the OCR reader, YOLO prediction and expiry resolver. It uses a synthetic product label, the installed bus image and the existing English OCR fixture. Explicit CPU YOLO warmup took **15,765.46 ms** outside the turn budget.

| Workflow | First turn | Follow-up | OCR / YOLO / expiry calls across both turns |
| --- | ---: | ---: | --- |
| Label → expiry 2030-12-31 | 198.15 ms | 5.90 ms | 1 / 0 / 1 |
| Label → exact source repeat | 76.22 ms | 4.46 ms | 1 / 0 / 0 |
| Bus detection → Hindi description | 73.64 ms | 4.55 ms | 0 / 1 / 0 |
| Replace label with English fixture → repeat new text | 56.79 ms | 4.56 ms | 1 / 0 / 0 |
| Forget → request a new photo | 0.13 ms | 3.57 ms | 0 / 0 / 0 |

All five workflows passed with zero network attempts. Four evidence-based follow-ups required zero new ML calls. The ten turns used three OCR calls, one YOLO prediction and one date calculation. Each timing is one observation excluding image preparation and startup. These measurements establish neither field accuracy nor latency percentiles. B4 cold-start and worker shutdown limitations still apply.

### Final B5 review

The complete suite passed **566 tests in 7.34 seconds** after 46 additional cases. Tests reproduced explicit-mode reuse of old scene evidence, privacy commands returning text, unrelated intent inheritance on a replacement photo, and implicit reuse after an unanswered request. Other tests reproduced cancellation winning too late to prevent publication, expiry during serialization or replay, and a failed update leaving an invalidation without a new revision. The fixes recheck validity at publication, return detached snapshots, sanitize update failures and restrict implicit reuse. Capacity tests exercised 32 sessions, four simultaneous turns, six retry records, the combined payload reserve and rejection of configurations above the approved limits.

The offline harness was repeated because the review changed context selection and response publication. The five workflows again passed in the order above. First-turn and follow-up times in milliseconds were 197.67 and 5.93, 74.23 and 4.37, 53.81 and 4.13, 55.98 and 4.39, and 0.14 and 3.31. Explicit warmup took 15,542.78 ms. The ten turns used three OCR calls, one YOLO prediction and one date calculation, with no new inference on the four evidence-based follow-ups and zero network attempts. These are controlled samples on one machine.

## B6 integration and remaining risks

The [B6 HTTP contract](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) keeps this store process-local and uses one server-held Owner per issued session. The on_remove callback drops the matching token digest on deletion or expiry. Lifespan shutdown stops the sweep, clears the store and invalidates outstanding snapshots. Restart loses all sessions. Separate workers cannot coordinate ownership, revisions or replay. Use one worker. Shared storage requires a separate retention and security design.

B7 requires joint review with Vedant, accessible capture and speech handling. B8 still requires authenticated deployment controls, abuse limits, real-device and native-speaker review, warmup, recovery, shutdown and load testing.
