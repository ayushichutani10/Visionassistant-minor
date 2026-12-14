# Phase B4 — Single-turn orchestration and multilingual responses

On 14 December 2026 the internal agent was verified on macOS arm64, Python 3.11.18 and LangGraph 1.3.3. Work began on clean `feat/ai-agent-development` at `ba4ef89`, synchronized with origin. B2 planning (`a159380`) and B3 execution (`5e4aa91`) remain the foundations. Both sets of [historical figures](AGENT_ARCHITECTURE.md#architecture-figures) retain their original checkpoint labels.

## Calling the agent

Trusted backend code prepares one fresh B3 `TrustedImageContext` using the existing upload validation and preprocessing factory. An absent image is allowed for guidance. The caller must transfer ownership only once.

```python
from backend.app.agent.config import AgentSettings
from backend.app.agent.graph import run_agent
from backend.app.agent.schemas import PlannerContext

result = await run_agent(
    PlannerContext(query="Read this label and check the expiry date",
                   language="hi", ocr_languages=("en",)),
    image,
    settings=AgentSettings(enabled=True),
)
```

This requests Hindi guidance with English OCR. The default agent and hosted planning remain off. B4 added no route or session. The optional [B5 session layer](AGENT_SESSION_CONTEXT.md) now invokes this same root. The existing analyze endpoint retains its original router and contract.

## One compiled graph

`backend/app/agent/graph.py` compiles one StateGraph at module load. Each invocation revalidates request and settings, derives image availability from the claimed context, and selects the explicit response language or the router's inference. The private `Turn` runtime carries the request, image, settings, optional trusted provider, deadline, route and a fresh list of completed steps for interruption recovery. The typed `State` holds language, quality flags, strategy, proposal, authorized plan, goal, execution result, evidence, status, clarification, error and response as they become available. No checkpointer, persistent history or cross-turn image reference exists. Tracing is disabled around invocation and callbacks are empty.

```mermaid
flowchart TD
    START --> validate
    validate -->|enabled| evaluate
    validate -->|disabled| compose
    evaluate -->|candidate| strategy
    evaluate -->|unsupported, currency or missing query| compose
    strategy --> plan_request --> authorize
    authorize -->|validated execution| execute --> aggregate --> compose
    authorize -->|failure, clarification, missing image or clipped frame| compose
    compose --> END
```

The graph is acyclic with a recursion limit of 12. Invalid ingress, expired budgets, cancellation and unexpected exceptions can return a sanitized terminal response directly from the wrapper. No node schedules a second plan after execution.

## Policy and tool execution

- Explicit modes stay local. Automatic mode uses the B2 coordinator. The local planner can combine two explicit additive clauses for OCR with detection or expiry. It uses the existing intent router on each clause. Alternatives still need clarification. Standalone B2 planning retains the previous default.
- Gemini and the later [Groq adapter](AGENT_GROQ.md) each require trusted configuration, model, key, cloud permission, privacy approval and a separately approved query. The local query is never copied automatically. No image, OCR evidence or history enters the hosted payload. The coordinator permits one bounded attempt and at most one deterministic fallback on refusal, unavailable service, invalid output or timeout within the remaining budget. B4 and the G1.3 regression suite exercised only fake and mocked providers.
- Authorization checks the typed proposal again against the executable registry. B3 rechecks policy, arguments, dependencies and inference cost. Currency remains disabled and absent from the registry. No arbitrary functions or provider-defined tools can run.
- The executor accepts the already claimed image through a private handoff. Direct B3 callers still use `execute`. An expiry-only request reads once and passes that evidence to the date resolver. The combined request also speaks the original text. Independent detection can succeed after an OCR error. A dependent date step is skipped when OCR fails.

## Evidence and speech

`responses.py` retains each typed step with tool, ID, dependencies, status, timing, confidence where available, warnings and source observation. Assessments distinguish observed, uncertain, empty, failed and skipped steps. An observation reports what the service returned. It cannot establish ground truth. The response includes language, terminal status, response text, ordered speech segments, observations, warning codes, optional clarification and recapture instructions, sanitized error, planner and fallback information when available, and elapsed milliseconds. Treat serialized responses as sensitive.

The local composer uses English, Hindi and Tamil templates. OCR is untrusted verbatim data in its own source segment with unknown language. It cannot change the plan or configure a provider. There is no translation. Object counts and positions come from detections, with uncertainty warnings for low confidence. No distance, link between a label and an object, or safe path is inferred. Date output uses the existing expiry resolver and localized speech. A manufacturing date alone cannot establish expiry. An ambiguous date prompts a clearer view of the entire date. Even a future date cannot establish product safety.

Missing images prompt a photo request. Ambiguous intent prompts a choice of supported tasks. Brightness and blur warnings are advisory except for featureless frames clipped to black or white. Useful results survive warnings. Empty results can prompt better light, a steadier camera or a closer view of the text. A clear scene with no detections can return `no_result`. Partial results retain independent evidence and identify incomplete work.

## Deadlines and worker ownership

The absolute monotonic deadline is the earlier of entry plus 15 seconds and any trusted caller deadline. Preparation precedes entry. Planning, fallback, graph overhead, execution and composition spend the same budget. The wrapper bounds the await and checks time again after composition. Each tool gets at most the remaining time and its own limit of six seconds for OCR, five for detection and one for expiry. Four steps, two ML inferences and two shared native workers per process remain the maxima.

Cancellation ends the turn even after partial success. Recorded evidence remains available without replaying a step. A native call can outlive the response. Its worker slot and image lease remain held until the underlying future finishes. Late results are discarded. The deadline is cooperative and cannot forcibly interrupt synchronous code. The passive `loaded_models()` snapshot only reports OCR reader and YOLO cache presence. It cannot establish worker health or model readiness.

## Verification evidence

The isolated agent environment ran `python -m pytest -p no:cacheprovider -q backend/tests`. The preflight passed 401 tests in 5.24 seconds. The initial B4 run passed **466 tests in 5.39 seconds** including 218 original backend, 94 B2, 89 B3 and 65 B4 cases. The new suite exercises branches, provider gates, evidence, language, image quality, injection, deadlines, concurrent ownership and native leases. A cancellation test initially exposed a partial status after OCR succeeded. The graph now reports cancellation and retains the completed observation. Both environments passed `pip check`. The original environment freeze and 14,534 model and dataset inventory records matched the B3 snapshots.

The final review passed **470 tests in 6.00 seconds** including 69 B4 cases. Three added regressions cover concurrent cancellation and completion of the provider, the only tool or the first of two tools. Python 3.11 can return an already completed result from `asyncio.wait_for` during cancellation. The planner and executor now check for new cancellation requests before continuing. Completed tool evidence is retained. A fourth regression uses HTTPX MockTransport to verify that injecting a separately configured Gemini adapter cannot override a turn configured for the fake provider. The turn falls back locally without sending a request. These changes affect cancellation and provider mismatch paths. The two existing offline runs below predate those fixes.

Run `python -m backend.smoke_agent_graph /private/tmp/vision-b3-fixtures` with the [B3 fixture preparation](AGENT_TOOL_EXECUTION.md#real-service-verification-and-measurements). The offline harness uses local Tesseract, the installed Ultralytics bus example, local CPU YOLO11n and synthetic date labels. It blocks network connections and DNS and uses temporary library caches. Both runs passed all nine cases with zero network attempts. Each cell is one internal turn in milliseconds, excluding upload preparation and startup.

| Case | Verified result | Run 1 | Run 2 |
| --- | --- | ---: | ---: |
| English OCR | Expected visible source text | 166.73 | 172.49 |
| Hindi OCR | Expected visible source text | 72.75 | 72.60 |
| Tamil OCR | Expected visible source text | 60.98 | 59.70 |
| Detection with Hindi response | Bus in evidence and response | 71.80 | 56.37 |
| Tamil expiry | 2030-12-31 | 47.40 | 46.79 |
| English reading and expiry | Source segment and 2030-12-31 from one OCR pass | 145.33 | 146.08 |
| USE BY 03/04/2030 | Clarification and date recapture | 56.78 | 54.20 |
| Currency in Hindi | Unsupported, zero tools | 2.58 | 2.38 |
| Ambiguous request in Tamil | Clarification, zero tools | 3.52 | 3.14 |

Explicit YOLO warmup took **16,276.99 ms** and **15,177.30 ms** outside the turn clocks. B3 previously measured a cold detection timeout at 5,001.87 ms, standalone startup at 14,179.24 ms and 20 successful warm checks. The five-second detection cap remains unchanged. These controlled fixtures do not establish field accuracy, latency percentiles or cold-start readiness.

## Remaining work

Native speakers still need to review English, Hindi and Tamil wording and speech segments. Ayushi owns backend, ML integration, benchmarks and deployment. Vedant owns the accessible camera, voice and PWA client. Both review the contract and end-to-end behavior.

- B5 implemented bounded conversational context, owner and revision checks, retake invalidation, session expiry and cleanup.
- B6 provides the [B6 public API](AGENT_API_CONTRACT.md#b6-public-agent-endpoints), bounded preparation, admission and passive capability checks. Joint client agreement and production readiness remain open.
- B7 covers client integration, speech playback, accessible alternatives, focus and device testing.
- B8 must verify startup warmup, readiness under load, concurrency and memory limits, stuck-worker recovery, native shutdown, hard-cancellation options, privacy, accessibility, benchmark distributions and rollback. See the [full roadmap](AGENT_DEVELOPMENT_ROADMAP.md).
