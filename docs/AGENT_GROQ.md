# G1.2 and G1.3 — Optional Groq planning

**Implemented and verified offline on 14 December 2026. Live Groq behavior is unverified.** The starting point was B6 commit `2f64d67`. G1.4 requires separate approval. Groq is an internal stateless planning option. The B5 session store and all B6 public agent operations still use deterministic local planning. Capability discovery continues to return `cloud_planning=false`.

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

The [Groq Chat Completions API](https://console.groq.com/docs/api-reference) accepts a POST to `https://api.groq.com/openai/v1/chat/completions` with a bearer credential. HTTPX sends a system message and one JSON-encoded user message. The request sets temperature zero, a 2,048 completion-token ceiling, low reasoning effort and non-streaming output. The [GPT-OSS reasoning settings](https://console.groq.com/docs/reasoning) support `include_reasoning=false`. The adapter ignores any reasoning returned separately.

[GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b) supports [strict structured outputs](https://console.groq.com/docs/structured-outputs). The adapter derives a closed, fully required JSON schema from `AgentPlan`, inlines nested types and uses null for unused nullable arguments. No provider tools are registered. Proposed IDs are intersected with the executable registry. The adapter accepts one completed assistant choice with JSON text in `choices[0].message.content`. It rejects unexpected tool calls, duplicate keys, malformed plans and responses over 32 KiB. Local validation checks goal, arguments, dependencies, limits, image availability and tool authorization. Currency remains disabled.

The existing HTTPX transport disables redirects and environment proxies. The adapter makes no retries. A timeout or expired deadline returns `provider_timeout`. Non-200 responses including 401, 403, 429 and 500 map to `provider_unavailable`. Groq [documents HTTP failures](https://console.groq.com/docs/errors) and [rate-limit headers](https://console.groq.com/docs/rate-limits) including Retry-After on 429. Do not retry automatically. The coordinator permits one local fallback within the original deadline and records a sanitized failure category. Cancellation propagates. A fallback success cannot establish hosted connectivity.

## Account and privacy limits

The [published Free Plan limits](https://console.groq.com/docs/rate-limits) consulted for this model were 10 requests per minute, 100 requests per day, 8,000 tokens per minute and 200,000 tokens per day. These are shared organization limits subject to change. Check the actual [organization limits](https://console.groq.com/settings/organization/limits), project permissions, available quota and billing before testing. The VisionAssistant project's eligibility and settings were not accessed.

Groq's [data handling policy](https://console.groq.com/docs/your-data) describes transient inference processing and possible reliability or abuse logs for up to 30 days, with exceptions for legal obligations. Confirm organization data controls and retention before authorizing any query. Keep real keys in the ignored owner-only environment or a secret manager. Never paste a key into a prompt, report, test fixture or shell command.

## Offline evidence

With automatic dotenv loading disabled and network connections and DNS denied, the initial suite passed 642 tests in 9.38 seconds. The initial implementation suite passed **704 tests in 9.45 seconds**, including 62 new Groq cases and all 21 existing Gemini cases. No outbound attempts were recorded. The [tests](../backend/tests/agent/test_groq.py) use synthetic credentials and HTTPX MockTransport. The cases cover permissions, request minimization, strict schemas, malformed output, privacy, refusals, deadlines, cancellation, transport failures, fallback and isolation from Gemini and public sessions. No live model quality, throughput, latency, billing or retention outcome follows from these results.

The final pre-commit review reproduced the 704-test baseline in 9.83 seconds. With 19 new regression cases the full suite passed **723 tests in 9.55 seconds**, including 81 Groq cases and all 21 Gemini cases. Outbound attempts remained zero. The review checked the structure of all 28 combinations of nonempty tool allowlists and step limits. The live service has yet to accept the schema.

The adapter revalidates copied settings and compares returned JSON with the full validated plan. This prevents missing properties from being silently restored by local defaults. It enforces the advertised step IDs and rejects nonstandard numeric constants. The coordinator restricts injected Groq adapters to the same executable registry and checks returned provider and model metadata against configuration. Completion checks enforce cancellation and the original deadline even when a transport returns late or local fallback consumes the remaining time.

To repeat the focused checks from the repository root with the isolated agent environment activated, run the following command.

```sh
env -u GROQ_API_KEY -u GEMINI_API_KEY PYTHON_DOTENV_DISABLED=1 \
  python -B -m pytest -p no:cacheprovider -q backend/tests/agent/test_groq.py backend/tests/agent/test_gemini.py
```

## G1.4 controlled live check — future approval required

1. Confirm the VisionAssistant project has free access and available quota for this model. Confirm the data controls and obtain explicit approval for one generation with the synthetic query “Read this sign”. Stop if any condition is uncertain.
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
    result = await provider.plan(context, ("read_text",), start + 5)
    elapsed_ms = round((monotonic() - start) * 1000, 2)
    plan = result.plan
    tools = [step.tool for step in plan.steps] if plan else []
    valid = bool(result.status == "ok" and plan and plan.goal == "read_text"
                 and plan.action == "execute" and tools == ["read_text"])
    print(result.provider, provider.settings.model, result.status, result.error_code, elapsed_ms)
    print(plan.goal if plan else None, plan.action if plan else None, tools, valid)

asyncio.run(main())
PY
)
```

4. Record only the model, normalized status, sanitized code, elapsed time, goal, action, tool names and validation verdict. Success requires one locally validated read-text step. A refusal, invalid response, timeout or transport failure ends the test. Do not repeat it, change providers or send private data. Check the permanent settings remain unchanged.
