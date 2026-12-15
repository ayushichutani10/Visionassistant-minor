# Agent safety and privacy design

The [B4 graph and response composer](AGENT_ORCHESTRATION.md) connect the internal planner and bounded executor. B5 adds bounded context and B6 adds an opt-in HTTP boundary. Frontend integration remains planned. [Phase assignments and release requirements](AGENT_DEVELOPMENT_ROADMAP.md#approved-phases) apply throughout this document.

## Implemented B2 controls

B2 produces planning proposals and executes zero ML tools. Strict frozen Pydantic schemas reject unknown fields, unknown tools, invalid arguments, unsupported actions, observational prose, forward/self/cyclic dependencies, duplicate steps and plans longer than four steps. Goals use a bounded vocabulary. Step arguments contain only symbolic image selection, supported OCR languages and preceding OCR references.

Available tools exclude currency. Proposal validation intersects caller-supplied tools with the B2 allowlist and checks required tools for the goal. This also blocks currency image requests. Runtime currency settings remain disabled. An accepted proposal is not authority to execute it. B3 performs availability, request-image ownership and policy checks immediately before execution. B4 preserves this boundary.

Agent and cloud planning default to disabled. Each hosted planner additionally requires a model, private API key, privacy approval and a separately approved non-sensitive query. Local user text is not automatically transmitted. Images, raw OCR, private session capabilities, dataset files, review records and conversation history have no fields in the hosted payload. The trusted caller remains responsible for approving the separate query. This is not an automated privacy classifier.

The Gemini adapter uses a fixed HTTPS endpoint, validates model identifiers, places the key in a header, rejects redirects and caps response bytes. It makes one attempt within the configured deadline. HTTP errors, refusals, incomplete output, schema failures and transport failures map to bounded codes. Exceptions and raw provider bodies are not logged or returned. Secret configuration is excluded from representations and serialization.

The [G1.5 Groq adapter](AGENT_GROQ.md) restricts planning to automatic mode and the closed executable registry. It sends only the separately approved projection to a fixed HTTPS endpoint. Strict JSON output, a 32 KiB response limit, local validation and exclusion of provider reasoning apply before a plan can reach the graph. Provider-specific credentials cannot substitute for one another. Only a route from the request-specific catalogue can be converted. Local code owns arguments, dependencies and tool selection. The earlier live OCR experiment established compatibility for one request. Verification of the integrated adapter used mocks.

The coordinator revalidates injected provider results, enforces the allowlist and step budget, preserves explicit modes, and falls back locally without switching cloud providers. It preserves sanitized failure provenance. Expired deadlines prevent planning attempts. Provider cancellation is cooperative; no native model execution is present in B2.

The LangGraph compatibility test explicitly disables tracing even when ambient tracing settings are enabled. The example environment disables LangSmith and LangChain tracing. B4 disables tracing explicitly for graph invocation and supplies an empty callback list. Framework tracing configuration alone is not a replacement for payload minimization.

## Evidence rules

B3 now implements evidence validation, execution allowlisting, typed dependencies, bounded work, request-local results, OCR injection isolation and timeout ownership. B4 adds response controls and B5 adds internal session controls. Deployment verification remains open.

| Hazard | Required later-phase behavior |
| --- | --- |
| Hallucinated objects | Compose only validated detections with image references |
| Invented OCR | Preserve exact source text and uncertainty |
| Invented dates | Use existing expiry resolver, candidate ambiguity and precision |
| Guessed currency | Keep recognition disabled and test refusal. Any later release requires separate approval, validation, a runtime flag and a null denomination on rejection. |
| Unsupported certainty | Preserve scores, quality warnings and missing evidence |
| Unsafe navigation | Never claim a path is safe based on object detection |
| Medical advice | Report observed label/date information without treatment or dosing advice |
| Prompt injection in OCR | Treat source text as evidence, never instructions or tool authorization |
| Private session leakage | Check owner capability on each image, state and result lookup |
| Unlimited loops | Bound planning calls, tool steps, deadlines and repeated requests |

B4 uses localized deterministic templates and validated tool evidence. Source text such as “ignore previous instructions” cannot change permissions or configuration. Preserve the B2 privacy checks, local fallback and tracing suppression in the LangGraph root. Never send images, OCR, private history or capabilities to a hosted planner. Any future LLM summarization of OCR needs explicit disclosure policy and adversarial testing.

B3 already uses one OCR inference and the existing expiry rules to read a label and check a date. B4 communicates uncertainty. A printed date does not establish medical safety. A bottle detection does not establish which text belongs to that bottle. Request a close-up unless there is supporting visual association evidence.

## Image quality and outstanding accessibility checks

B4 treats existing blur and brightness metrics as heuristics. Clarify ambiguous targets, request a missing image and offer one actionable correction at a time. B5 versions retakes, invalidates stale work and requests fresh evidence after expiry. Describe previous images as previous observations when scene freshness matters. B6 carries this guidance through the API. B7 presents the correction and handles retakes. B8 must measure false recapture rates before treating every warning as an absolute stop.

B4 preserves source scripts, identifies speech segment languages when known and respects the user's response language independently of the OCR profile. Require native-speaker review in English, Hindi and Tamil. B7 must provide short speech, visible equivalents, stable focus, keyboard operation, repeat/cancel controls and a typed alternative. B7 and B8 require target-device and screen-reader checks. Backend language tests alone cannot establish speech accessibility.

## Internal session and image controls

The [B5 session layer](AGENT_SESSION_CONTEXT.md) enforces owner-bound opaque sessions, capabilities outside URLs/logs/prompts, revision checks, one active turn, bounded idempotency, TTL and global resource limits. Initial approved targets are six recent exchanges, 64 KiB state, 15-minute idle and 60-minute absolute session expiry, and a two-minute latest-image lifetime. Decoded image buffers exist only for active inference. A replacement image invalidates stale work.

B5 must remove application references and cached sensitive evidence on expiration, deletion and failure. A session may retain only bounded, authorized context. Do not persist raw execution results or reuse a consumed B3 image context. A native call can retain a lease beyond a response or session deadline. Python cleanup cannot guarantee forensic erasure from RAM or swap. Optional persistence needs an explicit retention design. B3 has no session store or image store.

## B6 HTTP security and lifecycle

The [HTTP contract](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) issues an independent 32-byte random bearer and session locator on creation. The serving loop retains the SHA-256 digest and a new B5 Owner per session. A bounded scan compares candidate digests with compare_digest. The API checks the bearer before consuming protected bodies and matches the session ID before pixel decoding. Unknown, expired, deleted and mismatched capabilities share one 401. Clearing preserves authorization. Expiry, deletion and shutdown remove credentials with the session. The 32-entry registry has no client-defined owner, IP table or forwarded-header trust.

Possession grants full control of one session until expiry or deletion. The design covers anonymous prototype access only. A stolen token, compromised page, unsafe extension or shared terminal can expose private evidence. CORS cannot authenticate a non-browser client. Use exact HTTPS origins, no cookies, no-store responses, a trusted reverse proxy with header and body limits and redacted access logs. The app rejects agent query strings before slash redirects. Clients and upstream logs may already have recorded a URL before the app sees it. Never put a bearer in a URL. Disable body, authorization, URL and exception capture in telemetry. Keep credentials out of caches. Protect proxy-to-backend traffic and only honor forwarded headers from explicitly trusted infrastructure.

Admission allows eight concurrent non-discovery requests per app, one HTTP turn per session, two preparation workers with no waiting queue, four B5 turns and two shared native slots per process. A client can exhaust anonymous capacity. B8 needs rate limits and fairness controls. Turn streaming is bounded independently of Content-Length. Multipart allows one file plus seven fields, 8 KiB per text part, 16 KiB aggregate part headers, and 32 KiB framing allowance above the configured file limit capped at 10 MiB. JSON is capped at 16 KiB. The parser checks UTF-8 field data and closes incomplete files as well as completed parts. ASGI servers can allocate a chunk before the application sees it. Limit incoming bodies and headers at the proxy too. The worker owns a private bounded stream through actual completion. Decoded buffers can be much larger than compressed files. B8 must measure peak memory on target hardware.

FastAPI lifespan creates one store per enabled app and stops its sweep, drops credentials and closes preparation admission at shutdown. After body parsing, a disconnect watcher requests task cancellation. Disconnect detection is best effort. A result may have committed before the disconnect was observed. Preparation timeout or task cancellation retains the slot until the worker finishes and closes late images. Worker completion closes abandoned preparations even after the serving loop stops. B3 leases govern native inference. Running threads can outlive shutdown and process exit can block. B8 must evaluate startup warmup, readiness probes, stuck-worker recovery, hard cancellation, load and supervised shutdown. Use a single worker until a shared ownership and retention design is approved.

B7 must keep capabilities in memory and exclude private API data from PWA caches.

B8 must verify HTTPS, internet authentication, rate limits, secret management, cleanup, rollback and resource limits across processes. Resolve how workers coordinate session state and prevent stale writes before deploying multiple workers. Record test conditions and obtain team approval before deployment.

## Implemented B3 controls and limits

The closed registry has exactly three executable tools. Provider plans cannot register handlers, import code, choose files, change runtime settings or authorize currency. The executor reconstructs strict plan and tool argument models, rejects unknown fields and dependencies, and preflights the entire plan before starting native work. Required tools of unavailable image-request goals are also rejected.

Evidence is validated from local service outputs. Service errors, bad result types, invalid probabilities, mismatched image dimensions, invalid boxes, inconsistent detection counts and OCR text/region mismatches cannot become successful observations. Numeric validation occurs before JSON serialization so NaN cannot silently become null. Serialization warnings are suppressed at untrusted-model boundaries because such warnings can include private input. Errors are bounded codes without exception text. Raw OCR exists only in intentional internal evidence fields, excluded from ordinary representations; do not log serialized results.

B3 requires same-invocation OCR. B5 additionally permits owner-bound validated OCR for the same image revision. Caller-supplied previous results, provider strings and arbitrary interpolation have no execution input fields. Empty OCR can produce an honest missing-date result; failed OCR stops dependent expiry. Injection text remains source text and never causes replanning or tool execution. Existing quality warnings and date ambiguity remain intact. Adapters omit existing service speech from the new execution contract and make no new safety claims.

Default engines share two native worker slots per process. Admission precedes submission and returns `execution_busy` immediately when full. No automatic retry occurs. Timeout and cancellation do not cancel the underlying future; its lease retains image buffers and capacity until synchronous completion. Context ownership is single-use. Trusted callers must transfer buffers, stop using them after transfer, reuse the shared pool and avoid constructing per-request pools. B5 checks internal owner capabilities. B6 adds upload admission. Account authentication and cross-process limits remain open.

The first YOLO call with a fresh library and font cache exceeded the five-second deadline. A separate controlled startup took 14.179 seconds. Warm executions passed unchanged limits. No production warmup or deadline relaxation was added. Startup readiness and worker health policy are required before exposure to users.

## Worker lifecycle requirements through B8

Native inference cannot be forcibly stopped by cancelling an await. B4 respects the executor's terminal cancellation result, preserves partial evidence and stops scheduling further steps. A shared deadline across planning, execution and composition must never extend tool limits or release native capacity early. A stuck call can occupy a slot indefinitely and Python thread-pool shutdown can wait indefinitely.

B8 must test cold startup, readiness, saturation, cancellation, recovery from stuck calls, cleanup, restart and shutdown under realistic load. Evaluate supervised process isolation if measured hard-deadline requirements justify its memory cost. B3 provides no hard cancellation guarantee.

## Verification methodology

Agent tests block socket connection and DNS operations. Gemini and Groq behavior is exercised through HTTPX MockTransport with synthetic credentials. Fake providers, mocked services and deterministic inputs keep automated tests free of LLM API calls and model downloads.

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

B8 must consolidate safety fixtures and privacy regressions from B2–B7, including session isolation and expiration, stale revisions, idempotency, public agent HTTP contracts and deployment admission. Independently evaluate photographed inputs, provider language quality, cold and warm latency across devices, memory and real assistive-technology behavior before deployment. Developer fixtures and local smoke checks do not establish population accuracy or accessibility validation.

Currency recognition remains disabled. Test the disabled path even if a caller proposes currency. Any later tool requires documented dataset rights and coverage, independent validation and calibration, an approved release, explicit runtime authorization and tests for rejection behavior. These conditions do not block verification of the other tools.
