# Agent safety and privacy design

## Implemented B2 controls

B2 produces planning proposals and executes zero ML tools. Strict frozen Pydantic schemas reject unknown fields, unknown tools, invalid arguments, unsupported actions, observational prose, forward/self/cyclic dependencies, duplicate steps and plans longer than four steps. Goals use a bounded vocabulary. Step arguments contain only symbolic image selection, supported OCR languages and preceding OCR references.

Available tools exclude currency. Proposal validation intersects caller-supplied tools with the B2 allowlist and checks required tools for the goal. This also blocks currency image requests. Runtime currency settings remain disabled. An accepted proposal is not authority to execute it. B3 performs availability, request-image ownership and policy checks immediately before execution. B4 must preserve this boundary.

Agent and cloud planning default to disabled. Gemini additionally requires a model, private API key, privacy approval and a separately approved non-sensitive query. Local user text is not automatically transmitted. Images, raw OCR, private session capabilities, dataset files, review records and conversation history have no fields in the hosted payload. The trusted caller remains responsible for approving the separate query. This is not an automated privacy classifier.

The Gemini adapter uses a fixed HTTPS endpoint, validates model identifiers, places the key in a header, rejects redirects and caps response bytes. It makes one attempt within the configured deadline. HTTP errors, refusals, incomplete output, schema failures and transport failures map to bounded codes. Exceptions and raw provider bodies are not logged or returned. Secret configuration is excluded from representations and serialization.

The coordinator revalidates injected provider results, enforces the allowlist and step budget, preserves explicit modes, and falls back locally without switching cloud providers. It preserves sanitized failure provenance. Expired deadlines prevent planning attempts. Provider cancellation is cooperative; no native model execution is present in B2.

The LangGraph compatibility test explicitly disables tracing even when ambient tracing settings are enabled. The example environment disables LangSmith and LangChain tracing. Production graph construction is reserved for B4 and must preserve that explicit protection. Framework tracing configuration alone is not a replacement for payload minimization.

## Planned evidence rules

B3 now implements evidence validation, execution allowlisting, typed dependencies, bounded work, request-local results, OCR injection isolation and timeout ownership. The response, session and deployment controls below remain later-phase responsibilities.

| Hazard | Required later-phase behavior |
| --- | --- |
| Hallucinated objects | Compose only validated detections with image references |
| Invented OCR | Preserve exact source text and uncertainty |
| Invented dates | Use existing expiry resolver, candidate ambiguity and precision |
| Guessed currency | Approved release gate and runtime flag, null denomination on rejection |
| Unsupported certainty | Preserve scores, quality warnings and missing evidence |
| Unsafe navigation | Never claim a path is safe based on object detection |
| Medical advice | Report observed label/date information without treatment or dosing advice |
| Prompt injection in OCR | Treat source text as evidence, never instructions or tool authorization |
| Private session leakage | Check owner capability on each image, state and result lookup |
| Unlimited loops | Bound planning calls, tool steps, deadlines and repeated requests |

The future response composer should use localized deterministic templates and validated tool evidence. Source text such as “ignore previous instructions” cannot change permissions or configuration. Any future LLM summarization of OCR needs explicit disclosure policy and adversarial testing.

Reading a medicine label and evaluating its printed expiry will require one OCR inference, the existing expiry rules and an uncertainty-aware response. A printed date does not establish medical safety. A bottle detection does not establish which text belongs to that bottle. Request a close-up unless there is supporting visual association evidence.

## Planned quality and accessibility behavior

Use existing blur and brightness metrics as heuristics. Measure false recapture rates before treating every warning as an absolute stop. Request one actionable correction at a time and associate a retake with a new image version. Clarify ambiguous targets and expired image references. Describe previous images as previous observations when scene freshness matters.

Provide short speech, visible equivalents, stable focus, keyboard operation, repeat/cancel controls and a typed alternative. Preserve source scripts and identify speech segment languages when known. Native-speaker and target-device review remain required for English, Hindi and Tamil. Backend language tests do not establish screen-reader or speech accessibility.

## Planned session and image controls

B5 will enforce owner-bound opaque sessions, capabilities outside URLs/logs/prompts, revision checks, one active turn, bounded idempotency, TTL and global resource limits. Initial approved targets are six recent exchanges, 64 KiB state, 15-minute idle and 60-minute absolute session expiry, and a two-minute latest-image lifetime. Decoded image buffers exist only for active inference. A replacement image invalidates stale work.

Remove application references and cached sensitive evidence on expiration, deletion and failure. Python cleanup cannot guarantee forensic erasure from RAM or swap. Persistence, multi-worker state coordination and internet authentication require later designs. Current B2 has no session store or image store.

Native inference cannot be forcibly stopped by cancelling an await. B3 retains image and worker ownership until completion, discards late results and rejects excess work. A stuck native operation can occupy a slot indefinitely and Python thread-pool shutdown can wait indefinitely; B3 does not claim hard cancellation. A supervised process is a possible later option if measured hard-deadline requirements justify its memory cost.

## Implemented B3 controls and limits

The closed registry has exactly three executable tools. Provider plans cannot register handlers, import code, choose files, change runtime settings or authorize currency. The executor reconstructs strict plan and tool argument models, rejects unknown fields and dependencies, and preflights the entire plan before starting native work. Required tools of unavailable image-request goals are also rejected.

Evidence is validated from local service outputs. Service errors, bad result types, invalid probabilities, mismatched image dimensions, invalid boxes, inconsistent detection counts and OCR text/region mismatches cannot become successful observations. Numeric validation occurs before JSON serialization so NaN cannot silently become null. Serialization warnings are suppressed at untrusted-model boundaries because such warnings can include private input. Errors are bounded codes without exception text. Raw OCR exists only in intentional internal evidence fields, excluded from ordinary representations; do not log serialized results.

Only same-invocation OCR can be supplied to expiry by the executor. Caller-supplied previous results, provider strings and arbitrary interpolation have no execution input fields. Empty OCR can produce an honest missing-date result; failed OCR stops dependent expiry. Injection text remains source text and never causes replanning or tool execution. Existing quality warnings and date ambiguity remain intact. Adapters omit existing service speech from the new execution contract and make no new safety claims.

Default engines share two native worker slots per process. Admission precedes submission and returns `execution_busy` immediately when full. No automatic retry occurs. Timeout and cancellation do not cancel the underlying future; its lease retains image buffers and capacity until synchronous completion. Context ownership is single-use. Trusted callers must transfer buffers, stop using them after transfer, reuse the shared pool and avoid constructing per-request pools. Public upload admission, cross-process limits, sessions and owner capabilities remain unimplemented.

Native cold-start behavior is a measured limitation: the first YOLO call with a fresh library/font cache exceeded the five-second deadline. A separate controlled startup took 14.179 seconds; warm executions passed unchanged limits. No production warmup or deadline relaxation was added. Startup readiness and worker health policy are required before exposure to users.

## Verification methodology

Agent tests block socket connection and DNS operations. Gemini behavior is exercised through HTTPX MockTransport. Fake providers, mocked services and deterministic inputs keep automated tests free of LLM API calls and model downloads.

| Test area | B2 evidence |
| --- | --- |
| Schema and arguments | Valid roundtrips, forbidden fields/tools/code/path/URL arguments, strict actions and types |
| Dependency graph | Cycles, forward/self references, duplicate edges/steps and excessive steps |
| Availability | Unallowed tools and currency blocked, including caller attempts to allow currency |
| Fake provider | Success, multiple steps, clarification, missing image, refusal, invalid output and failure |
| Local fallback | English, Hindi, Tamil, explicit mode, document profile, ambiguity and unsupported requests |
| Coordinator | Deadline, one attempted provider call, sanitized exceptions and injected-result validation |
| Cloud permissions | Disabled settings, missing model/key, privacy denial and missing per-query approval |
| Payload | Approved query only, no local query or artifact fields, no available currency tool |
| Gemini responses | Refusal, HTTP errors, redirects, malformed JSON, truncation, oversized body and transport timeout |
| LangGraph | Typed state, both conditional transitions, termination, explicit tracing suppression |
| Existing backend | Full 218-test regression suite |

B3 adds 89 deterministic tests for adapters, strict execution boundaries, dependencies, partial outcomes, missing resources, privacy, image ownership, request isolation, native timeout/cancellation and bounded concurrency. All 218 existing backend and 94 B2 tests remain passing. A separate opt-in real-service script verifies local OCR, expiry and YOLO without networking. [Full B3 record](AGENT_TOOL_EXECUTION.md)

Future suites must add session isolation/expiration, stale revisions, idempotency, public agent HTTP contracts and deployment admission. Independently evaluate photographed inputs, provider language quality, cold/warm latency across devices, memory and real assistive-technology behavior before deployment. Developer fixtures and local smoke checks do not establish population accuracy or accessibility validation.
