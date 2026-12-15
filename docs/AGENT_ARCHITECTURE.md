# Agent architecture through Phase B6

## Scope and ownership

B1 completed architecture planning and the repository audit. B2 delivered safe planning at `a159380` with strict schemas, a provider protocol, deterministic and fake planners, an optional Gemini REST adapter and a LangGraph compatibility test. B3 delivered typed ML tool adapters and bounded execution at `5e4aa91`. These components are internal. The agent and cloud planning default to off. Currency recognition is disabled.

The [approved roadmap](AGENT_DEVELOPMENT_ROADMAP.md#approved-phases) places LangGraph orchestration and deterministic multilingual response composition in B4, conversational context and session management in B5, the public agent API in B6, frontend integration in B7 and final testing, reliability and deployment readiness in B8. The [B4 root graph](AGENT_ORCHESTRATION.md) is implemented internally. The [B5 session layer](AGENT_SESSION_CONTEXT.md) adds optional internal context. The opt-in [B6 public API](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) is implemented. B7 and B8 remain planned.

Ayushi owns backend architecture, ML adapters, providers, tests, benchmarking and deployment. Vedant owns camera capture, voice interaction, accessible presentation, PWA behavior and frontend integration. Both owners review the API and end-to-end accessibility results.

## Architecture figures

| Reference | Files | Interpretation |
| --- | --- | --- |
| **B3 checkpoint** | [PDF](figures/VisionAssistant-agent-architecture-B3-checkpoint.pdf) · [High-resolution PNG](figures/VisionAssistant-agent-architecture-B3-checkpoint.png) · [Editable SVG](figures/VisionAssistant-agent-architecture-B3-checkpoint.svg) | Use this set for the report’s B3 snapshot. Solid boxes show implemented components. Dashed boxes show planned components. Currency recognition is disabled. |
| Historical design preserved at `a01bdb5` | [Original PDF](figures/VisionAssistant-architecture.pdf) · [Original PNG](figures/VisionAssistant-architecture.png) · [Original SVG](figures/VisionAssistant-architecture.svg) | The original “Grounded response · B6” label follows the former roadmap. The revised plan assigns that work to B4. |

Read the arrows in request order. The B6 API passes a request to the B4 root agent, which can use B5 context for follow-ups. B2 selects and validates a plan. B3 runs the selected tools and returns evidence. B4 composes a response in English, Hindi or Tamil. B7 covers the client and B8 covers release verification beyond the diagram.

## Branch decision

The agent branch starts at the approved core backend commit `f7aa3619cd3b17f72508db0124e1bb62f9740a8f`, the Phase 3.8 handover. At the B1 audit, its backend, frontend and example configuration matched the currency branch. Currency development remains on `feat/currency-recognition` at `a05c6ce7a81bbb97e4315014381ae521bff43c6f`.

The B1 frontend remote-tracking snapshot was `37abd08`, while the live remote advertised `977df8d85d551b577c20f460864b0b85788c3602`. The newer object was unavailable locally and its read-only GitHub API request returned 404. Reinspect Vedant's approved tip when agreeing on the B6 API contract and before B7 client integration. Use a separate reviewed integration branch for that work. Backend changes shared with future currency work require a configuration, schema and dispatcher review.

## Existing components

| Component | Reuse |
| --- | --- |
| FastAPI and `/api/v1/analyze` | Existing endpoint and regression contract |
| `validate_image` | Upload size, format, decoded dimensions and corruption checks |
| `preprocess_image`, `PreprocessedImage` | EXIF orientation, RGB conversion, resize and quality |
| `plan_route` | Multilingual intent interpretation and explicit-mode precedence |
| `SERVICE_REGISTRY`, `execute_route` | Shared service implementations, availability and sanitized failures |
| `ServiceResult` and specific result schemas | Canonical evidence and typed adapter validation |
| YOLO detection | Supported labels, boxes and coarse horizontal positions |
| Tesseract OCR | Source text, ordered regions, language profiles and scores |
| `resolve_expiry`, expiry rendering | Existing date rules and uncertainty |
| Language normalization and localization | English, Hindi and Tamil prompts |

The B2 fallback imports the existing intent router and reuses its dictionaries. It loads no model. Independent OCR and expiry intentions remain a clarification case under the existing router. A single expiry goal proposes an OCR dependency followed by expiry calculation, without executing either.

B3 shares one owned `PreprocessedImage` across tools. Validation still decodes before preprocessing decodes again, preserving the existing ingress behavior. There are no internal HTTP calls. The new `expiry.analyze_recognized` entry point and the original image-based entry point share `_analyze_recognized`, including existing settings, date resolution, warnings and formatting. Five equivalence cases protect the original semantics. An expiry-only user goal executes reading followed by date resolution, with exactly one OCR inference.

## Framework decision

| Option | Benefits | Costs and decision |
| --- | --- | --- |
| Custom Python | Small initial dependency surface, transparent state transitions | Application must maintain workflow transitions, resumption and state lifecycle. Retained as a conceptual fallback |
| LangGraph | Explicit typed state and conditional control flow, persistence facilities available later | Additional dependencies and state discipline. Approved framework |
| LangChain | Higher-level agent harness and provider integrations | Unneeded higher-level API for this fixed workflow. Full package is absent |
| OpenAI Agents SDK | Tools, sessions, guardrails and provider adapters | Alternative runtime and tracing configuration. Evaluated in B1 and not selected |

One root orchestrator with deterministic tools is the approved architecture. No measurable need for independent sub-agents has been demonstrated. The B2 graph test executes typed deterministic nodes, takes both conditional branches and terminates. It uses no model, checkpointer, ML tool or session store. Tracing is explicitly disabled around graph invocation, including when ambient tracing flags are enabled. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

## Implemented package

```text
backend/app/agent/
    __init__.py
    config.py
    schemas.py
    planner.py
    execution_models.py
    executor.py
    graph.py
    api.py
    api_models.py
    http_runtime.py
    uploads.py
    sessions.py
    images.py
    followups.py
    responses.py
    image_context.py
    workers.py
    tools/
        __init__.py
        registry.py
        vision.py
    providers/
        __init__.py
        base.py
        fallback.py
        fake.py
        gemini.py
        groq.py
        groq_routes.py
backend/tests/agent/
    conftest.py
    test_schemas.py
    test_planners.py
    test_gemini.py
    test_groq.py
    test_groq_routes.py
    test_langgraph.py
    test_execution.py
    test_graph.py
    test_api.py
    test_sessions.py
```

`PlannerContext` accepts a bounded local query, existing explicit mode, response-language preference, image-availability flag, optional OCR profile and a separate approved cloud query. It cannot carry images, OCR output, capabilities, datasets or conversation history. Language aliases use the existing normalizer. Document languages remain separate from response language.

`AgentPlan` is immutable and rejects unknown fields. Goals use bounded task identifiers so provider output cannot introduce observational claims in free-form goal prose. Actions are `execute`, `clarify`, `request_image` and `unsupported`. Steps use IDs `s1` through `s4`, preceding dependencies and typed arguments. The only image argument is the symbolic value `current`. OCR profile arguments belong to reading, and expiry requires a reference to a preceding reading step. Goal/tool mismatches, duplicate tools, forward/self/cyclic dependencies and more than four steps are rejected.

The B2 goal vocabulary covers scene description, reading, expiry, reading with expiry, quality assessment, currency, clarification and unsupported requests. B3 adds the bounded `read_text_and_describe_scene` goal for the explicitly requested OCR-plus-detection workflow. B4 opts into two explicit additive clauses for reading with expiry or detection. The standalone planner still clarifies conflicting intents. Fake-provider tests demonstrate the new combination. No free-form executable strings, URLs, filesystem paths, configuration changes or visual-result fields exist in plans.

`PlannerProvider.plan(context, allowed_tools, deadline)` is asynchronous. The deadline is an absolute `time.monotonic()` value. `PlanResult` normalizes `ok`, `unavailable`, `timeout`, `invalid_output` and `refused`, with provider/model metadata and bounded error codes. A non-success result contains no plan. Fallback metadata records the original failure category without its response content.

`plan_request` respects the disabled setting, preserves explicit-mode routing, filters allowed tools, makes at most one optional provider call and falls back to the existing local router. Injected providers are revalidated. The fallback is checked against the same allowlist and configured step limit. Schema validity is a prerequisite for later authorization. B2 never executes the proposed plan.

The fake provider supports single and multi-step proposals, clarification, image requests, unavailable, timeout, malformed output, refusal, an unallowed tool and currency. A caller can supply a raw JSON response for adversarial fixtures. It has no network implementation.

## Optional Gemini adapter

Official documentation checked on 13 December 2026 lists `gemini-3.5-flash-lite` as a stable model supporting structured output and function calling. The example configuration names it only in a comment. The configured model defaults to unset. The B2 check covered documentation only. See the later G1 outcome below. [Model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)

The adapter uses the existing HTTPX package with the documented `v1beta/models/{model}:generateContent` REST endpoint, JSON response MIME type and `responseJsonSchema`. It sends no native tools. It validates returned JSON locally and rejects blocked, incomplete, malformed or oversized responses. Response content is capped at 32 KiB. Redirects, automatic retries and environment proxy inheritance are disabled. The API key is sent in a header and excluded from model representations and dumps. [REST reference](https://ai.google.dev/api/generate-content), [Structured output](https://ai.google.dev/gemini-api/docs/structured-output)

Hosted planning requires all of agent enabled, Gemini selected, model and key configured, cloud permission, privacy approval and an explicitly reviewed `approved_cloud_query`. The local query is never copied into that field automatically. Only that approved query, language, explicit mode, image-presence flag, document profile and available tool identifiers are serialized. This boundary depends on a trusted caller providing non-sensitive text. Automated PII removal and a user consent interface are not implemented in B2.

The documented free tier is limited and uses submitted content for product improvement. Unpaid-service terms prohibit submitting sensitive, confidential or personal information and describe possible human review. Paid-service terms describe different data use and limited retention. Account access requires a valid project-associated API key and compliance with applicable eligibility and regional terms. B2 performed no live provider calls or account verification. [Pricing](https://ai.google.dev/gemini-api/docs/pricing), [Terms](https://ai.google.dev/gemini-api/terms), [API keys](https://ai.google.dev/gemini-api/docs/api-key)

B1 also considered OpenAI-compatible APIs, Groq and Ollama. Hosted providers require independent account, privacy and model verification. Ollama requires local memory and multilingual latency measurements. The automatic fallback is deterministic local routing. No automatic cloud-provider switch exists. English, Hindi and Tamil provider quality remains unmeasured. ChatGPT or Codex access establishes no application API budget.

## G1 hosted planning evaluation

The later controlled Gemini attempt returned HTTP 403. The project owner subsequently reported that the Google project was suspended. The sanitized provider response alone did not identify the cause. The Gemini adapter remains available for separately authorized evaluation.

G1.2 adds [Groq planning](AGENT_GROQ.md) to the same coordinator and stateless graph. G1.3 verifies it with mocked HTTP only. The full hosted plan failed live validation. G1.4.3 Experiment B succeeded for one synthetic OCR request. G1.5 implements the strict single-route format in the Groq adapter. The server filters reviewed workflows by permissions, image availability and step budget, checks the route against both queries and reconstructs the complete typed plan locally. The coordinator, LangGraph authorization stage and executor retain their independent checks. B5 sessions and B6 HTTP operations remain local-only. G1.5 verification was offline.

## Configuration

| Setting | Default and bound |
| --- | --- |
| `AGENT_ENABLED` | false |
| `AGENT_PLANNER_PROVIDER` | deterministic, with fake, gemini and groq alternatives |
| `AGENT_MODEL` | unset, restricted Gemini identifier |
| `GEMINI_API_KEY` | unset, optional Gemini secret |
| `GROQ_MODEL` | unset, only `openai/gpt-oss-120b` is approved for this adapter |
| `GROQ_API_KEY` | unset, optional Groq secret |
| `AGENT_PROVIDER_TIMEOUT` | 5 seconds, positive and at most 5 |
| `AGENT_MAX_PLAN_STEPS` | 4, from 1 to 4 |
| `AGENT_MAX_PLANNING_CALLS` | exactly 1 |
| `AGENT_CLOUD_ALLOWED` | false |
| `AGENT_PRIVACY_APPROVED` | false |
| `AGENT_TRACING_DISABLED` | true, enabling tracing is rejected |
| `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2` | false in the example environment |

B6 reads opt-in settings at application creation and loads the session runtime only during enabled lifespan. Both hosted adapters check permission independently of the coordinator. Provider exceptions become bounded codes without raw exception details. The default planning deadline reserves one second after the provider budget for local fallback. Callers can supply an earlier absolute deadline. B3 separately enforces tool and execution limits. B4 shares one absolute deadline across planning and execution.

## Implemented B3 execution

`ExecutionEngine.execute(plan, context, deadline=...)` revalidates the full plan, checks the closed registry, validates tool-specific arguments and budgets, then executes preceding dependencies in order. Unknown, disabled and unregistered tools fail preflight. The registry exposes only `read_text`, `detect_objects` and `check_expiry`. Quality metadata is attached to observations; a separate quality tool remains unregistered. Currency has no execution handler.

Adapters call the existing OCR and YOLO services, or the shared expiry helper using same-invocation typed OCR. No provider receives execution output. Successful service evidence is independently validated, including image dimensions, boxes, detection counts and OCR text/region correspondence. Error outcomes carry no observations. Partial results retain successful independent evidence and identify failed dependencies.

`TrustedImageContext` transfers ownership of prepared image buffers to one execution. A worker lease retains buffers through actual native completion, even after timeout or cancellation. The default process-wide pool permits two native calls and admits no excess queued work. Steps are sequential within one plan. Default limits are four steps, two ML inferences, 15 seconds overall, and OCR/detection/expiry deadlines of 6/5/1 seconds. Native operations cannot be forcibly interrupted; late results are abandoned and their slots remain occupied until completion.

B3 had no application route. B6 retains the disabled default. Original API behavior and dependency pins are unchanged. [B3 execution contract, evidence and limitations](AGENT_TOOL_EXECUTION.md)

## Dependency evidence

Compatibility was tested in a fresh temporary virtual environment on Python 3.11.18, macOS arm64. Resolution constrained all previously installed packages to their verified versions. No shared package required a version change. The original project `.venv` was preserved.

`backend/requirements-agent.txt` includes the existing requirements, explicitly pins shared boundaries and pins the additional LangGraph dependency closure. Direct choices are LangGraph 1.3.3 and the already-installed Pydantic 2.14.4. Gemini reuses HTTPX 0.29.0. Full `langchain`, `google-genai` and `openai-agents` are absent.

Verified shared boundaries include FastAPI 0.166.0, Pydantic 2.14.4, HTTPX 0.29.0, AnyIO 4.16.0, Starlette 1.10.0, Torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.109 and tesserocr 2.13.0. The optional dependency file pins the new packages including langchain-core, langgraph-checkpoint, langgraph-prebuilt, langgraph-sdk and langsmith. Langsmith is a transitive framework dependency with tracing disabled. HTTPX2 is another transitive addition and coexists with the existing HTTPX package.

After approval, an isolated environment can be reproduced using Python 3.11 and `python -m pip install -r backend/requirements-agent.txt`. Run `python -m pytest -p no:cacheprovider -q backend/tests` and `python -m pip check` there. This establishes dependency consistency and tested imports. B4 records [controlled graph timings](AGENT_ORCHESTRATION.md#verification-evidence). Live provider quality and deployment load remain unmeasured.

## Internal orchestration and planned integration

B4 connects the existing planner and executor through one compiled LangGraph root. It passes the executable allowlist to planning, validates the proposal again at execution, suppresses tracing explicitly and enforces a shared turn deadline. A request for clarification or a new image skips inference. B6 uses a deterministic local planner exclusively. The optional Gemini path remains available to separately authorized internal callers only. The diagram shows the public path.

```mermaid
flowchart TD
    A[B6 verify bearer] --> V[Bound body, validate fields and match session]
    V -->|Image| P[Bounded off-loop preparation]
    P --> B[B5 check ownership, revision and context]
    V -->|Follow-up| B
    B -->|Eligible retry or local guidance| L
    B --> C[B4 validate input and choose planning strategy]
    C --> D[B2 local planner]
    D --> F[Validate plan and authorize tools]
    F -->|Clarify, request image or report unavailable| J[B4 compose localized guidance or response]
    F -->|Execute| G[Select validated evidence or prepared image]
    G --> H[B3 bounded local tools]
    H --> I[Check observations, uncertainty and partial results]
    I --> J
    J --> K[B5 update bounded state and clean up]
    K --> L[B6 return response]
```

B4 uses deterministic templates and existing language normalization to compose text and speech segments from validated evidence. Respect explicit response-language preferences independently of OCR profiles. Preserve source scripts, confidence limits, date ambiguity and image warnings. Handle missing or poor images with a specific correction. An executor cancellation ends the turn even when earlier results are available. Do not schedule more tools after cancellation.

B5 tracks a private owner capability, session and image revisions, response language, supported goal, pending clarification, bounded retry records and validated observations. Pixels are never retained between turns. Approved starting targets are six recent exchanges, a 64 KiB state cap, 15-minute idle expiration, 60-minute absolute expiration and a two-minute latest-image lifetime. Use one active turn and one latest image per session, plus global memory and worker limits. Optional persistence requires an explicit retention design.

A follow-up about a bottle must not attach arbitrary OCR text to a detected bottle. Request a close-up unless visual association evidence exists. New images invalidate previous image-specific work. B5 recalculates expiry from OCR and refuses dated retries across midnight. B6 binds each protected request to its anonymous server-held session owner.

B3 enforces up to four tool operations, two ML inferences and 15 seconds of execution. B4 shares one absolute deadline across planning, execution and response composition. The execution limit alone does not bound upload processing or native worker lifetime. B3 tests cover native ownership, discarding late results and admission.

B6 exposes the [B6 public API](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) with bounded upload handling, capability checks and contract tests. B7 will connect camera, text, voice and accessible presentation to that interface. B8 will verify safety, privacy, device usability, worker lifecycle, benchmarks and deployment readiness. The first YOLO run with an empty cache exceeded its five-second deadline. [B3 measurements](AGENT_TOOL_EXECUTION.md#real-service-verification-and-measurements) separate startup from warm execution. Startup readiness, worker health, recovery from stuck calls and any need for process isolation remain open.
