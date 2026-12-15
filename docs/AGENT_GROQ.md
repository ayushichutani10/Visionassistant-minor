# G1.5 — Optional Groq workflow planning

**G1.5 verification was offline.** A temporary harness previously validated one live English OCR route in G1.4.3 Experiment B. The integrated adapter has no live reliability measurement. Groq is an internal stateless planning option. The B5 session store and all B6 public agent operations still use deterministic local planning. Capability discovery continues to return `cloud_planning=false`.

## Provider selection and permissions

The [coordinator](../backend/app/agent/planner.py) accepts one server-selected provider. The default is `deterministic`. Use `fake` for synthetic tests, `gemini` for the existing Gemini adapter or `groq` for [GroqProvider](../backend/app/agent/providers/groq.py). No automatic switch between hosted services is allowed. Explicit analysis modes stay local.

| Setting | Operation |
| --- | --- |
| `AGENT_ENABLED` | Defaults to false. Required for planning. |
| `AGENT_PLANNER_PROVIDER` | Defaults to deterministic. Select groq only for an approved internal run. |
| `GROQ_MODEL` | Must be `openai/gpt-oss-120b`. No implicit model. |
| `GROQ_API_KEY` | Secret for Groq only. Gemini uses its own `GEMINI_API_KEY` and `AGENT_MODEL`. |
| `AGENT_CLOUD_ALLOWED`, `AGENT_PRIVACY_APPROVED` | Both default to false. Both must be true for a hosted attempt. |
| `AGENT_PROVIDER_TIMEOUT` | Positive, up to five seconds within the remaining monotonic deadline. |
| `AGENT_MAX_PLAN_STEPS`, `AGENT_MAX_PLANNING_CALLS` | One to four steps and one hosted attempt. |
| `AGENT_TRACING_DISABLED` | Must remain true. Leave LangSmith and LangChain tracing off. |

A trusted caller must separately review and set `PlannerContext.approved_cloud_query` for each automatic turn. The local query is never copied into that field automatically. The adapter sends only the approved text, mode, response language, image availability, OCR language profile and allowed tool names alongside static instructions, schema and inference settings. No photos, observations, session identifiers, history, credentials in prompts, datasets or weights are sent. Approval requires human judgment about the text. The code cannot detect all personal information.

## Protocol and failure handling

The [Chat Completions request](https://console.groq.com/docs/api-reference) uses a fixed HTTPS endpoint and a provider-specific bearer credential. It sends the model, two messages, a 2,048 completion-token ceiling and a strict JSON schema named `agent_plan`. Temperature, reasoning parameters and the streaming flag are omitted. No hosted tools are registered. The [provider](../backend/app/agent/providers/groq.py) uses a five-second maximum within the original monotonic deadline. Only one completed assistant choice is accepted. It rejects duplicate keys in either JSON layer, malformed output, unexpected calls, a mismatched model and responses over 32 KiB. Provider reasoning is ignored.

### G1.5 route contract

The entire hosted decision for OCR is `{"route":"read_text"}`. The schema requires one string field with a per-request enum and forbids other properties. The [workflow catalogue](../backend/app/agent/providers/groq_routes.py) intersects caller permissions with available registered tools, then excludes workflows above the step limit. No tools available means no hosted call. With no image the eligible workflows become `request_image_<goal>` choices with code `missing_image` and no steps. Both OCR/detection orders share the same image request goal. Guidance choices remain available.

| Route with an image | Internal goal | Steps and dependencies |
| --- | --- | --- |
| `read_text` | `read_text` | OCR |
| `describe_scene` | `describe_scene` | Object detection |
| `check_expiry` | `check_expiry` | OCR then expiry using that OCR evidence |
| `read_text_and_check_expiry` | Same as route | OCR then expiry, retaining both intents |
| `read_text_and_describe_scene` | Same as route | OCR and detection, independent |
| `describe_scene_and_read_text` | `read_text_and_describe_scene` | Detection and OCR, independent |
| `read_text_then_describe_scene` | `read_text_and_describe_scene` | Detection depends on successful OCR |
| `describe_scene_then_read_text` | `read_text_and_describe_scene` | OCR depends on successful detection |

The five `clarify_` routes encode ambiguous query, conflicting intents, help, missing query or unavailable tool. They yield `clarify_request` with the corresponding code. The two `unsupported_` routes yield `unsupported_request` with code `unsupported_request` or `tool_unavailable`. Neither action has steps. Blank local requests and locally identified unsupported or currency requests are blocked before transmission. The graph retains its own earlier checks.

For execution and image requests, both the private query and the separately approved text must match the proposed goal under the local intent rules. Two-clause requests use explicit additive connectors. For OCR and detection, `and`, `और` and `மற்றும்` preserve the requested order without adding a dependency. The sequences `and then`, `और फिर` and `மற்றும் பிறகு` require the second step to depend on the first, including when multiple spaces separate the connector words. Alternatives and incompatible execution orders are rejected. Expiry always needs preceding OCR. An explicit request to run expiry first and then read cannot be executed as requested.

The Groq coordinator intersects tool grants with availability before planning, after the hosted attempt and before fallback. A tool removed from the grant cannot reappear later in the same request. The adapter also rechecks route availability before accepting a response, including an image request. With paired requests enabled, the Groq fallback keeps the independent or dependent order and OCR profile from the local request. It clarifies incompatible sequences. The deterministic-only session and public paths retain their existing behavior.

Local code builds schema version 1, the goal, action, sequential step IDs, current-image arguments and clarification code. A dependent second step references `s1`. Only expiry sets `ocr_step_id`. The trusted OCR profile takes precedence. Without it, the local router can supply a Tamil preference from the OCR clause. A preference inferred solely from private text stays local. The response language remains separate from OCR languages. The model cannot supply arguments, IDs, dependencies or observation text.

The converter validates registry-specific arguments, `PlanStep` and `AgentPlan`. Common proposal validation then enforces goal, permissions, image, profile and step limits. Coordinator and graph checks still apply before the executor can run. The final deadline and cancellation checks cover conversion and precede diagnostic publication.

**Limits.** The catalogue covers the current executable goals with one or two steps. It cannot express arbitrary graphs, model-selected language profiles, extra quality checks, currency or new tool combinations. Neither quality assessment nor currency is a registered executable agent tool. Larger step budgets do not add workflows. New capabilities require reviewed mappings. Unrecognized phrasing, paraphrases that change the local intent, and unsupported conjunctions can reject a hosted choice. The coordinator can still use local fallback. Evaluate Hindi, Tamil, mixed-language queries, ordered pairs, ambiguity, clarification quality and fallback rates before making reliability claims.

The existing HTTPX transport disables redirects and environment proxies. The adapter makes no retries. A timeout or expired deadline returns `provider_timeout`. Non-200 responses including 401, 403, 429 and 500 map to `provider_unavailable`. Groq [documents HTTP failures](https://console.groq.com/docs/errors) and [rate-limit headers](https://console.groq.com/docs/rate-limits) including Retry-After on 429. Do not retry automatically. The coordinator permits one local fallback within the original deadline and records a sanitized failure category. Cancellation propagates. A fallback success cannot establish hosted connectivity.

### G2 evaluation questions

The catalogue and authorization gates bound what can run. The additional intent agreement check also limits what the model can recognize. For example, the current local rules leave “What does the placard say?” unclassified. Even a hosted `read_text` choice then falls back to clarification. This differs from an actual alternative such as “Read this sign or describe the scene”, where executing both tools would guess the user's intent. Standalone sequence words outside the reviewed two-clause patterns may also require clarification. Evaluate valid paraphrases separately from alternatives, negations and conflicting requests across languages. Measure false rejections and wrong tool selections while retaining the grant, dependency and argument checks.

## Account and privacy limits

The [published Free Plan limits](https://console.groq.com/docs/rate-limits) consulted for this model were 10 requests per minute, 100 requests per day, 8,000 tokens per minute and 200,000 tokens per day. These are shared organization limits subject to change. Check the actual [organization limits](https://console.groq.com/settings/organization/limits), project permissions, available quota and billing before testing. The project owner confirmed Free plan access, model listing, ZDR and revocation of exposed keys for G1.4. These controls were not independently inspected.

Groq's [data handling policy](https://console.groq.com/docs/your-data) describes transient inference processing and possible reliability or abuse logs for up to 30 days, with exceptions for legal obligations. Confirm organization data controls and retention before authorizing any query. Keep real keys in the ignored owner-only environment or a secret manager. Never paste a key into a prompt, report, test fixture or shell command.

## Offline evidence

With automatic dotenv loading disabled and network connections and DNS denied, the initial suite passed 642 tests in 9.38 seconds. The initial implementation suite passed **704 tests in 9.45 seconds**, including 62 new Groq cases and all 21 existing Gemini cases. No outbound attempts were recorded. The [tests](../backend/tests/agent/test_groq.py) use synthetic credentials and HTTPX MockTransport. The cases cover permissions, request minimization, strict schemas, malformed output, privacy, refusals, deadlines, cancellation, transport failures, fallback and isolation from Gemini and public sessions. No live model quality, throughput, latency, billing or retention outcome follows from these results.

The final pre-commit review reproduced the 704-test baseline in 9.83 seconds. With 19 new regression cases the full suite passed **723 tests in 9.55 seconds**, including 81 Groq cases and all 21 Gemini cases. Outbound attempts remained zero. The review checked the structure of all 28 combinations of nonempty tool allowlists and step limits. This checkpoint preceded live evaluation.

The original adapter compared full hosted plans with their validated forms. G1.5 rejects full hosted plans and accepts only the named route. Copied settings are revalidated and nonstandard JSON constants are rejected. The coordinator restricts injected Groq adapters to the same executable registry and checks returned provider and model metadata against configuration. Completion checks enforce cancellation and the original deadline even when a transport returns late or local fallback consumes the remaining time.

To repeat the focused checks from the repository root with the isolated agent environment activated, run the following command.

```sh
env -u GROQ_API_KEY -u GEMINI_API_KEY PYTHON_DOTENV_DISABLED=1 \
  python -B -m pytest -p no:cacheprovider -q backend/tests/agent/test_groq.py backend/tests/agent/test_groq_routes.py backend/tests/agent/test_gemini.py
```

## G1.4 evidence and G1.4.1 offline investigation

At `823d160`, one authorized request took 1,595.03 ms and received HTTP 400. The adapter returned `provider_unavailable` with no plan. The original body of the error was discarded. The precise cause of that rejection remains unresolved. Later tests verified authentication and model access. The previous approval was consumed.

An HTTPX mock captured the reconstructed 2,260-byte JSON request (SHA-256 `b4f9988fbe5a228d04a27abfc3df92a13002ae37986d4fa06a8e8664f0453368`, excluding headers). This fingerprint describes the offline reconstruction only. At that checkpoint the system message used the adapter's `INSTRUCTIONS` followed by ` Use at most 1 unique steps.`. The user message is the following JSON **string**.

```json
{"query": "Read this sign", "mode": "auto", "language": "en", "image_available": true, "ocr_languages": null, "allowed_tools": ["read_text"]}
```

The [Chat API](https://console.groq.com/docs/api-reference), [reasoning guide](https://console.groq.com/docs/reasoning) and [strict schema requirements](https://console.groq.com/docs/structured-outputs) establish no definite conflict. The original request omitted `reasoning_format`, streaming was false and no hosted tool definitions were sent. The format was `json_schema`, named `agent_plan`, with strict mode enabled. The original schema was generated by `_schema(("read_text",), 1)`. All three objects are closed and require every field. Nullable OCR languages, OCR step reference and clarification code use nested anyOf unions with null. The API documents these building blocks without guaranteeing this specific combination. G1.5 replaces this hosted representation and retains local validation.

Only direct callers opting in with a fresh per-call list receive internal diagnostics. Normal planning skips error bodies. HTTP 400 and 422 bodies are read within the same 32 KiB limit and deadline. Fixed error codes, types and narrow message templates can identify schema or parameter errors. Unknown content is discarded. A generic category may be all that survives. A diagnostic reports a provider claim, never proof of causality. HTTP 200 alone does not establish a valid plan. No diagnostic is added to public responses, fallback metadata or sessions.

The G1.4.1 pre-commit review reproduced 745 passing tests and added five cases. All **750 tests passed** with outbound connections and DNS blocked. The transport strips server-supplied reason phrases and protocol labels before HTTPX logs its summary. The provider publishes diagnostics only after checking cancellation and the deadline. Concurrent calls with separate lists retained isolated results. Mock transports captured byte-identical request bodies for the committed G1.4 procedure and the proposed retest. G1.4.1 made no live provider calls.

## Live evidence before G1.5

| Phase | Request | HTTP and outcome | Latency (ms) | Total tokens |
| --- | --- | --- | ---: | ---: |
| G1.4 | Original full plan | 400, error body discarded | 1,595.03 | Unknown |
| G1.4.2A | Basic generation | 200, exact READY | 407.76 | 130 |
| G1.4.2B | Minimal strict schema | 200, validated `{"status":"READY"}` | 464.78 | 247 |
| G1.4.2C | Full plan with diagnostics | 400, `json_validate_failed`, no parameter | Unknown | Unknown |
| G1.4.3 A | Full plan, optional inference settings omitted, 2,048-token ceiling retained | 400, `json_validate_failed`, no parameter | 2,014.15 | Unknown |
| G1.4.3 B | Simplified strict workflow decision | 200, `read_text`, locally validated | 2,239.52 | 416 |

Experiment B used one synthetic English request, “Read this sign”, simulated image availability, one permitted OCR step and no tool execution. The temporary harness converted the route to an executable OCR proposal. Usage was 293 prompt and 123 completion tokens. The body fell from 2,178 bytes in A to 964 bytes in B, approximately 55.7%. B changed both schema and instructions. The evidence does not isolate a failing field or prove that every request will succeed. No unreported G1.4.2C measurements are inferred.

## G1.5 offline verification

The production adapter directly implements the recovered Experiment B mapping. The OCR fixture matches the experiment body byte for byte (SHA-256 `c659b588c41de64937bc35e253710cf39914245a21542637b62436470bc30303`, excluding headers). The 77 temporary checks informed permanent coverage across the existing provider tests and [workflow tests](../backend/tests/agent/test_groq_routes.py). All 750 baseline cases and 148 additional cases passed, **898 total**, with DNS and outbound connections blocked. A separate replay of all 77 experimental checks through the production provider passed with 28 accepted proposals, 39 rejected responses, 8 requests blocked before transport, one timeout and one cancellation. These checks are not added to the permanent test count.

The mock reply and private-query fixtures now model an approved route with compatible local intent. Payload and fingerprint tests assert the route contract and omitted inference settings. Expiry tests compare reconstructed dependencies and enforce the original step limit. Unauthorized choices, profile injection and image requests now use route-shaped responses. Legacy full-plan injections remain rejection cases. All 56 combinations of nonempty tool subsets, step budgets and image flags are covered. No live Groq or Gemini request was made during G1.5.

### G1.5 pre-commit review

The review reproduced the 898-test baseline. All **920 automated tests passed** after 22 additional cases, with outbound connections and DNS blocked. These cases cover multilingual pair order and profiles, expiry-before-OCR conflicts, disagreement between private and approved text, unfamiliar phrasing and changes to tool availability before or during a request. The separate 77-case replay and the 964-byte fingerprint matched again. Both environments passed `pip check`. The protected inventory of 14,534 files, six architecture figures and 90 tracked ML report files remained unchanged. The review used synthetic credentials and made zero hosted requests.

## Historical G1.4.2 controlled procedure

The original procedure below documents the earlier checkpoint at `0e6dafa`. Running the current adapter would send the new route schema. Previous approvals are exhausted. Any future live test needs fresh approval.

1. Confirm the VisionAssistant project has free access and available quota for this model. Reconfirm Inference APIs ZDR and revocation of previously exposed credentials. Obtain fresh explicit approval for one generation with the synthetic query “Read this sign”. Stop if any condition is uncertain.
2. Use the existing Python 3.11 agent environment and repository root. Keep the permanent planner deterministic and cloud permissions off. Verify the ignored, owner-only `.env` has the two Groq settings. The command below disables dotenv discovery and reads only the explicit repository file during the future authorized run. The settings exist only inside that process. The image flag simulates availability. No image is loaded or sent.
3. Only after approval, run the following block **once**. It calls the adapter directly, bypasses fallback and never dispatches a tool.

```sh
(
cd ~/Desktop/ayushicodes/Visionassistant-minor || exit 1
env -u GROQ_API_KEY -u GEMINI_API_KEY PYTHON_DOTENV_DISABLED=1 \
  LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false CURRENCY_ENABLED=false \
  /private/tmp/vision-b2-env/bin/python -B - <<'PY'
import asyncio
import logging
import os
import stat
from pathlib import Path
from time import monotonic

from dotenv import dotenv_values
from pydantic import SecretStr
from backend.app.agent.config import AgentSettings, GROQ_MODEL
from backend.app.agent.providers.groq import GroqProvider
from backend.app.agent.schemas import PlannerContext

logging.disable(logging.CRITICAL)

def approved_settings():
    path = Path(".env")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid != os.getuid()):
        raise SystemExit("Check the local environment file and its permissions.")
    values = dotenv_values(path, interpolate=False)
    key = (values.get("GROQ_API_KEY") or "").strip()
    if not key or values.get("GROQ_MODEL") != GROQ_MODEL:
        raise SystemExit("Missing credential or unexpected model.")
    return AgentSettings(enabled=True, provider="groq", model=GROQ_MODEL,
                         api_key=SecretStr(key), cloud_allowed=True, privacy_approved=True,
                         provider_timeout=5.0, max_plan_steps=1, max_planning_calls=1)


async def main():
    text = "Read this sign"
    context = PlannerContext(query=text, approved_cloud_query=text, language="en",
                             mode="auto", image_available=True)
    provider = GroqProvider(approved_settings())
    if error := provider.permission_error(context):
        raise SystemExit(error)
    start = monotonic()
    diagnostics = []
    result = await provider.plan(context, ("read_text",), start + 5, diagnostics=diagnostics)
    elapsed_ms = round((monotonic() - start) * 1000, 2)
    plan = result.plan
    tools = [step.tool for step in plan.steps] if plan else []
    valid = bool(result.status == "ok" and plan and plan.goal == "read_text"
                 and plan.action == "execute" and tools == ["read_text"])
    print("HTTP diagnostic", diagnostics[0] if diagnostics else None)
    print(result.provider, provider.settings.model, result.status, result.error_code, elapsed_ms)
    print(plan.goal if plan else None, plan.action if plan else None, tools, valid)

asyncio.run(main())
PY
)
```

4. Record only the sanitized HTTP diagnostic, model, normalized status, sanitized code, elapsed time, goal, action, tool names and validation verdict. Success requires one locally validated read-text step. A refusal, invalid response, timeout or transport failure ends the test. Do not repeat it, change providers or send private data. If no diagnostic is available, report the HTTP outcome as unknown. Stop even if only a generic category is available. Verify a clean working tree, unchanged HEAD and permanent local settings after the attempt.
