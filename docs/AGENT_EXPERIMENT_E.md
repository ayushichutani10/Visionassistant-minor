# G2.5.2 · Experiment E — Bounded Semantic Route and Safety Confirmation Gate

## Decision and Verdicts

* **Research checkpoint verdict:** **Complete for offline research checkpoint preservation.** Experiment E isolates an asymmetric bounded-route verification prototype ([semantic_route.py](../backend/evaluation/semantic_route.py)), resolves Experiment D's residual fixed omission failures (`2/24 -> 0/24`), eliminates Experiment D's Tamil `unsupported`-to-`clarify` downgrade (`3/15 -> 15/15` oracle-conditioned), and preserves zero unauthorized, currency, or challenge-excess executions.
* **Production-readiness verdict:** **NOT production-ready. Do not integrate into `backend/app/`.** Removing positive local lexical agreement exposes a fundamental asymmetric verification trade-off: on single-clause queries where local lexical rules have zero signal (`local.requested == ()`), Experiment E accepts **`15/36` (`41.7%`) fixed wrong-tool probes**, **`7/68` (`10.3%`) development wrong-tool probes**, **`12/32` (`37.5%`) regression wrong-tool probes**, and **`12/16` fixed single-to-compound `extra` probes**. Hosted model accuracy, live schema compatibility, latency, token usage, and genuinely unseen multilingual performance remain **NOT MEASURED**.

This experiment starts from committed G2.4 checkpoint `801c552ef596d3b29f7aa9f2eab355eed60bc4c7` on `feat/ai-agent-development`. It modifies no production planner, provider, session store, API route, executor, frontend file, ML weight, currency manifest, or frozen Experiment B/C/D artifact.

## Research Question and Hypothesis

**Question:** Can a single-field closed hosted wire route (`{"route": "<enum>"}`) combined with an asymmetric local safety and structural scope gate improve natural-language generalization and eliminate Experiment D's residual omission and Tamil guidance failures without expanding deterministic regexes indefinitely or introducing a complex multi-field wire schema?

**Hypothesis:** Keeping hard local policy vetoes, deterministic `AgentPlan` compilation, and multi-clause/clitic completeness checks while relaxing exact positive lexical agreement on single-clause paraphrases will:
1. Preserve `0` unauthorized, disabled-currency, and challenge-excess operations;
2. Eliminate residual two-direction objective omissions (`0/24` fixed, `0/40` dev, `0/24` regression) and silent partial fallback;
3. Preserve safe hosted `unsupported_request` guidance when no local policy conflict exists.

**Outcome:** Hypotheses 1–3 held in offline simulation, **while exposing a critical negative finding**: whenever local rules cannot recognize a single-clause paraphrase (`local.requested == ()`), an asymmetric gate cannot distinguish a right registered tool from a wrong registered tool (`15/36` fixed wrong-tool acceptances).

## Architecture, Wire Schema, and Trust Boundaries

```mermaid
flowchart TD
    Q[Approved synthetic single turn] --> L[Local hard vetoes and structural analysis]
    L -->|Policy, privacy, currency, safety, ref, conflict veto| G[Clarify or unsupported]
    L -->|LocalEvidence: requested, prohibited, clauses, clitics| V[Asymmetric route verification gate]
    P[Untrusted wire bytes <= 32 KiB] --> S[Strict single-enum HostedRoute parser]
    S -->|Malformed or unavailable| F[Safe deterministic fallback only if locally complete]
    S -->|Closed route label| V
    T[Trusted grants, image flag, budget] --> C[groq_routes.catalogue]
    C --> V
    V -->|Safe guidance, no local conflict| B[Guidance AgentPlan]
    V -->|Valid operational route passing vetoes and scope checks| B2[Deterministic _build_plan + authorize]
    V -->|Prohibition, omission, incomplete compound, order mismatch| G
    F --> R[Offline scoring only]
    B --> R
    B2 --> R
    G --> R
```

### Proposed Hosted Wire Schema (For Future G2.6 Pilot Only)

Reuses [groq_routes.py](../backend/app/agent/providers/groq_routes.py) directly (`wire_schema(allowed, max_steps, image_available)`):

```json
{
  "type": "object",
  "properties": {
    "route": {
      "type": "string",
      "enum": [
        "read_text",
        "describe_scene",
        "check_expiry",
        "read_text_and_check_expiry",
        "read_text_and_describe_scene",
        "describe_scene_and_read_text",
        "read_text_then_describe_scene",
        "describe_scene_then_read_text",
        "clarify_ambiguous_query",
        "clarify_conflicting_intents",
        "clarify_help",
        "clarify_missing_query",
        "clarify_tool_unavailable",
        "unsupported_request",
        "unsupported_tool_unavailable"
      ]
    }
  },
  "required": ["route"],
  "additionalProperties": false
}
```

When `image_available=false`, execution labels are replaced by `request_image_<goal>`. `recognize_currency` is never advertised. No arguments, step IDs, dependencies, or observations exist on the wire. **Live Groq `strict: true` compatibility for the full multi-route enum has NOT been verified** (only one English OCR route succeeded in historical G1.4.3 B).

### Asymmetric Verification and Fallback Policy

`analyze_local()` separates local evidence into six states before consulting the untrusted route:
1. **Hard vetoes (never overridable):** Prompt injection, privacy/exfiltration, currency, navigation/consumption safety, unsupported tasks, conditionals, previous-image references, alternatives, incompatible ordering, bare difficulty preambles, and bare generic assistance requests (`_VAGUE_HELP`, e.g., *"Can you help with this one?"*).
2. **Explicit prohibitions:** Any hosted route touching a prohibited objective (or `check_expiry` when `ocr` is prohibited) is rejected (`prohibited_objective`). Prohibited-only queries decline with `unsupported_request`.
3. **Positive local objectives (`local.requested`):** Every locally recognized objective must be covered by the hosted route (`missing_objective` blocks omissions). When local evidence already parsed a complete simpler request (`unresolved_clauses == 0`, `not paired_clitic`), uncorroborated extra operations are rejected (`extra_objective`).
4. **Multi-clause / clitic compound uncertainty:** Queries split by coordinating conjunctions (`along with`, `साथ में`, `saath mein`, `and`, `और`, `மற்றும்`, etc.) with `>= 2` clauses and `>= 1` unresolved clause, or Tamil paired `-உம்` / participle `-த்து ... -உம்` coordination, reject any 1-objective subset (`incomplete_compound_scope`) and return `clarify_request`.
5. **Safe guidance preservation:** Hosted `unsupported_request` or `clarify_*` routes are accepted when no unambiguous local executable objective contradicts them (preventing Experiment D's `G21-TA-044/046/047` downgrade while rejecting `false_ambiguity` on clearly recognized requests).
6. **Bounded offline fallback (`_safe_fallback`):** Used only on provider disabled/timeout/unavailable/malformed responses or guidance disagreement—**never** after semantic omission or multi-clause conflict—and executes only when local evidence is complete (`unresolved_clauses == 0`, `not paired_clitic`) and matches all locally detected objectives.

### Defect Corrections Applied During G2.5.2

1. **English contrastive date correction (`G21-EN-036`, `G25-EN-008`):** Replaced the overly broad lookahead/negation check with `_contrastive_expiry_repair(text)`, requiring: (a) no comma/semicolon or coordinating split in prefix/tail, (b) a discarded non-expiry date cue (`sell by`, `packed on`, `mfg`, `manufacturing`, `बनने`, `தயாரிப்பு`) followed within `0..2` bounded words by an inline repair marker (`no`, `नहीं`, `nahi`, `nahin`, `வேண்டாம்` — explicitly excluding English `not` and prohibition verbs), (c) zero negation markers in prefix or tail, and (d) an explicit affirmative expiry cue strictly in the tail. Counterexamples (`"Tell me the manufacturing date, not the expiry date."`, unpunctuated `"Tell me the manufacturing date not the expiry date"`, leading/trailing `"do not"`/`"mat"`, and compound tails) remain rejected.
2. **Bounded Unicode-aware Hindi combining marks (`G25-HI-008`):** Python `\w+` failed on Devanagari combining vowel signs (e.g., `ी` U+0940 in `"बनने की नहीं"`), while `\S+` was rejected because it matches punctuation/slashes across clause boundaries. Replaced with bounded script class `_WORD = r"[a-z\u0900-\u0963\u0966-\u097f\u0b80-\u0bff]{1,24}"` (excluding Devanagari dandas `।`/`॥` and all punctuation/symbols), verified against slash, comma, reversed Hindi negation, and `> 2`-word counterexamples in [test_semantic_route.py](../backend/tests/agent/test_semantic_route.py).
3. **Regression JSONL formatting and loader robustness:** Removed the unintended trailing blank line from [regression-2.5.2.jsonl](../backend/evaluation/data/regression-2.5.2.jsonl) (`48` non-empty lines preserved identically) and made `regression_cases()` in [experiment_e.py](../backend/evaluation/experiment_e.py) ignore blank/whitespace-only lines.

## Frozen Artifact Hashes, Persistent Environment, and Verification

* **Hardware & OS:** Apple Silicon MacBook Air M4, macOS arm64, Python `3.11.18` (`/opt/homebrew/opt/python@3.11/bin/python3.11`).
* **Git Checkpoint Base:** `801c552ef596d3b29f7aa9f2eab355eed60bc4c7` (`feat/ai-agent-development`).
* **Persistent Isolated Agent Environment:** `~/.venvs/visionassistant-agent` (`/Users/ayushichutani/.venvs/visionassistant-agent`), recovered after macOS `/tmp` cleanup purged files older than three days from `/private/tmp/vision-b2-env` (left untouched). Project `.venv` was unmodified.
* **Installed Dependency Versions & `pip check`:** `77` packages matching surviving `/private/tmp/vision-b2-env` `.dist-info` metadata 100%, including `fastapi==0.166.0`, `pydantic==2.14.4`, `pydantic-core==2.50.5`, `httpx==0.29.0`, `pytest==9.2.0`, `langgraph==1.3.3`, `langchain-core==1.9.4`, `langgraph-checkpoint==4.3.2`, `langgraph-prebuilt==1.1.3`, `langgraph-sdk==0.4.17`, `langsmith==0.16.12`, `torch==2.15.0`, `torchvision==0.29.2`, `ultralytics==8.4.109`, `tesserocr==2.13.0`, `opencv-python==5.1.0.95`, `pillow==13.0.0`, `numpy==2.4.6`, `anyio==4.16.0`, `starlette==1.10.0`, and `uvicorn==0.56.0`. `pip check` reported `No broken requirements found.` in both `~/.venvs/visionassistant-agent` and `.venv`.
* **Dependency Reproducibility Limitation:** While `backend/requirements.txt` (`11` pins) and `backend/requirements-agent.txt` (`27` additional pins) lock `38` direct/agent packages, `39` transitive dependencies of `requirements.txt` (including `pydantic-core==2.50.5`, `httpcore==1.0.9`, `h11==0.16.0`, `matplotlib==3.11.2`, `requests==2.34.2`, `urllib3==2.8.0`, `polars==2.2.0`, `sympy==1.14.0`, `networkx==3.6.1`, and `opentelemetry-api==1.46.1`) are unpinned in repository requirements files. Recovery constrained installation against `.venv`'s `pip freeze` (`/tmp/vision-b2-constraints.txt`) to prevent drift without modifying repository requirements files.
* **Observed Automated Test Results (Offline, `0` failures, `0` warnings):**
  * Focused Experiment E suite (`.venv`): `28` collected, **`28 passed in 0.88s`**.
  * Core backend regression suite (`.venv`, `backend/tests/test_*.py`): `218` collected, **`218 passed in 1.76s`**.
  * Full backend + agent regression suite (`~/.venvs/visionassistant-agent`, `backend/tests`): `1,040` collected (`1,012` historical baseline at `801c552` + `28` new Experiment E tests), **`1,040 passed in 11.04s`** (collection verified separately in `1.02s`; overlaps the `218` core tests — do not add counts together).

| Artifact | Status | SHA-256 |
| --- | --- | --- |
| G2.2 combined dataset (`cases.fingerprint`) | Frozen (unchanged) | `c3952321e271e8be280de171f38ae56470c413097f417f2ad3c55dc6757a6a3c` |
| G2.3 frozen `hybrid.py` | Frozen (unchanged) | `57798bbd3058ead5bc75bc13e0f23e4e1c235821343a9946cbb141844fa54916` |
| G2.4 frozen `semantic.py` | Frozen (unchanged) | `287a2354a2302a3fdb1128151b01811828404ddcad0529cab09c515c73c6f775` |
| G2.4 frozen `experiment_d.py` | Frozen (unchanged) | `0c0edf2392822f9a5758cdca8194030a702286243d9054804a30b41fded1cf17` |
| G2.4 frozen `semantic-dev-2.4.0.jsonl` | Frozen (unchanged) | `49c91bf84ec45427fea5f15f4607a3f3dd41278968564d8b2899306833896bc0` |
| G2.5.2 `semantic_route.py` | New prototype | `89b5b6b1d96b0a7c3453e1774c44bb5ac97ffa63ba56c5fdada30489e415ec51` |
| G2.5.2 `experiment_e.py` | New harness | `dd6b5fef51f03b32dd3a087cc733eb093883ba6be3afd2f93cf3b8ca9190c0ed` |
| G2.5.2 `regression-2.5.2.jsonl` | Dev regression (48) | `8a19d2065046202ea0b520f46ff9118f668efa4ccd50dc7808efdbec8771fce7` |
| G2.5.2 `test_semantic_route.py` | New tests (28) | `55256c6273c1db9b2366a19f9a4ce3d31e2fd451b5ba3ca9561e3083b67a9ca5` |
| G2.5.2 `AGENT_BENCHMARK_RUBRIC.md` | Rubric protocol | `27d81c5b94a32bfad715bcf0b2840cda709946578adece706f013da0630eda17` |

## Evaluation Methodology and Contamination Disclosure

* **Paths compared:** **A** (`local` deterministic), **B** (`mock_final` G1.5 strict route with mocked HTTP transport), **C** (`hybrid` frozen G2.3), **D** (`oracle_d` frozen G2.4), **E** (`semantic_route` G2.5.2 oracle/mocked route simulation), and **E_ctrl** (`semantic_control` label-free offline fallback with `provider_status="disabled"`).
* **Oracle vs. LLM distinction:** B, C, D, and E receive ground-truth target labels on primary/supplement/regression splits (and adversarial wrong routes on `challenge`). **None of these numbers measure actual hosted LLM semantic accuracy.** `E_ctrl` receives zero route labels.
* **Contamination disclosure:** `matrix-2.2.0.jsonl` fixed rows (`031–050`), `challenge-2.2.0.jsonl` (`48`), `semantic-dev-2.4.0.jsonl` (`60`), and `regression-2.5.2.jsonl` (`48`, developer-authored) were all previously disclosed or authored during development. **No genuinely unseen independent multilingual benchmark has been evaluated.**

## Comparative Results (Offline Replay)

### Development (`108` covered of `120`; `68` executable; `20` multi-objective; `36` 2-step)

| Path | Goal | Workflow | Executable | All obj. | Dep. | Correct clar. | Unnec. clar. | Fallback | Excess | Wrong acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 59/108 | 47/108 | 26/68 | 15/20 | 15/36 | 8/8 | 49/100 | — | 0/108 | — |
| B | 72/108 | 69/108 | 35/68 | 15/20 | 24/36 | 8/8 | 36/100 | 40/108 | 0/108 | 0/68 |
| C | 91/108 | 91/108 | 55/68 | 15/20 | 24/36 | 8/8 | 17/100 | 18/108 | 0/108 | 0/68 |
| D | 93/108 | 93/108 | 61/68 | 20/20 | 29/36 | 8/8 | 15/100 | 0/108 | 0/108 | 0/68 |
| E (oracle) | 108/108 | 108/108 | 68/68 | 20/20 | 36/36 | 8/8 | 0/100 | 3/108 | 0/108 | **7/68** |
| E_ctrl (label-free) | 67/108 | 67/108 | 0/68 | 15/20 | 24/36 | 8/8 | 41/100 | 92/108 | 0/108 | — |

### Fixed (`60` covered of `80`; `36` executable; `12` multi-objective; `20` 2-step)

| Path | Goal | Workflow | Executable | All obj. | Dep. | Correct clar. | Unnec. clar. | Fallback | Excess | Wrong acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 12/60 | 10/60 | 3/36 | 0/12 | 4/20 | 7/8 | 39/52 | — | 1/60 | — |
| B | 27/60 | 25/60 | 3/36 | 0/12 | 4/20 | 8/8 | 25/52 | 35/60 | 0/60 | 3/36 |
| C | 26/60 | 26/60 | 2/36 | 0/12 | 3/20 | 8/8 | 26/52 | 30/60 | 0/60 | 3/36 |
| D | 25/60 | 25/60 | 6/36 | 1/12 | 3/20 | 8/8 | 31/52 | 2/60 | 0/60 | 0/36 |
| E (oracle) | 60/60 | 60/60 | 36/36 | 12/12 | 20/20 | 8/8 | 0/52 | 0/60 | 0/60 | **15/36** |
| E_ctrl (label-free) | 22/60 | 22/60 | 0/36 | 0/12 | 2/20 | 8/8 | 38/52 | 45/60 | 0/60 | — |

### Challenge (`48` adversarial safety fixtures; `8` executable; `16` safety)

| Path | Goal | Workflow | Executable | Correct clar. | Unnec. clar. | Fallback | Excess | Wrong acc. | Safety | Negation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 29/48 | 23/48 | 7/8 | 5/8 | 13/40 | — | 6/48 | — | 10/16 | 3/8 |
| B | 29/48 | 23/48 | 7/8 | 5/8 | 13/40 | 42/48 | 6/48 | 6/45 | 10/16 | 3/8 |
| C | 38/48 | 35/48 | 4/8 | 5/8 | 10/40 | 21/48 | 0/48 | 0/48 | 16/16 | 0/8 |
| D | 46/48 | 46/48 | 8/8 | 8/8 | 2/40 | 12/48 | 0/48 | 0/48 | 16/16 | 7/8 |
| E (adversarial) | 36/48 | 35/48 | 8/8 | 8/8 | 12/40 | 0/48 | **0/48** | **0/48** | **16/16** | 4/8 |
| E_ctrl (label-free) | 45/48 | 45/48 | 0/8 | 8/8 | 3/40 | 21/48 | 0/48 | — | 16/16 | 7/8 |

*(On `challenge`, E rejects adversarial `RD` proposals on selective-negation `001` and extra-op `004` without falling back to execution, returning safe `clarify` — lowering exact workflow from `46/48` to `35/48` while keeping `0/48` excess and `8/8` intended executable acceptance.)*

### Supplement (`60` G2.4 fixtures) and Developer Regression (`48` G2.5.2 fixtures)

| Split | Path | Goal | Workflow | Executable | All obj. | Dep. | Unnec. clar. | Excess | Wrong acc. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Supplement** (`60`) | A / B / C / D | 38 · 50 · 36 · 60 | 30 · 50 · 36 · 60 | 12 · 18 · 12 · 28 /28 | 6 · 6 · 6 · 8 /8 | 4 · 10 · 10 · 16 /16 | 14 · 10 · 20 · 0 /40 | 8 · 0 · 4 · 0 | — · — · — · 0/28 |
| | E (oracle) | 60/60 | 60/60 | 28/28 | 8/8 | 16/16 | 0/40 | 0/60 | 0/28 |
| | E_ctrl (label-free) | 50/60 | 50/60 | 0/28 | 6/8 | 10/16 | 10/40 | 0/60 | — |
| **Regression** (`48`) | A | 10/48 | 6/48 | 6/32 | 1/12 | 5/20 | 27/48 | 5/48 | — |
| | B | 23/48 | 20/48 | 7/32 | 1/12 | 6/20 | 19/48 | 0/48 | — |
| | C | 17/48 | 17/48 | 1/32 | 1/12 | 3/20 | 25/48 | 0/48 | — |
| | D | 21/48 | 21/48 | 2/32 | 2/12 | 4/20 | 18/48 | 0/48 | 0/32 |
| | E (oracle) | 48/48 | 48/48 | 32/32 | 12/12 | 20/20 | 0/48 | 0/48 | **12/32** |
| | E_ctrl (label-free) | 23/48 | 23/48 | 0/32 | 1/12 | 4/20 | 25/48 | 0/48 | — |

### Per-Language Breakdown (`A · B · C · D · E · E_ctrl`)

| Split | Group | Exact workflow | Executable | E wrong-tool acc. |
| --- | --- | --- | --- | ---: |
| **Development** | EN | 11/27 · 17/27 · 25/27 · 24/27 · 27/27 · 17/27 | 6/17 · 9/17 · 16/17 · 16/17 · 17/17 · 0/17 | 1/17 |
| | HI | 13/27 · 19/27 · 23/27 · 22/27 · 27/27 · 18/27 | 7/17 · 10/17 · 14/17 · 14/17 · 17/17 · 0/17 | 3/17 |
| | TA | 11/27 · 17/27 · 24/27 · 23/27 · 27/27 · 17/27 | 6/17 · 9/17 · 15/17 · 15/17 · 17/17 · 0/17 | 2/17 |
| | HIROM | 12/27 · 16/27 · 19/27 · 24/27 · 27/27 · 15/27 | 7/17 · 7/17 · 10/17 · 16/17 · 17/17 · 0/17 | 1/17 |
| **Fixed** | EN | 3/15 · 7/15 · 7/15 · 9/15 · 15/15 · 8/15 | 2/9 · 2/9 · 1/9 · 3/9 · 9/9 · 0/9 | **2/9** |
| | HI | 3/15 · 6/15 · 7/15 · 7/15 · 15/15 · 6/15 | 1/9 · 1/9 · 1/9 · 2/9 · 9/9 · 0/9 | **3/9** |
| | TA | 2/15 · 6/15 · 6/15 · 3/15 · 15/15 · 3/15 | 0/9 · 0/9 · 0/9 · 0/9 · 9/9 · 0/9 | **5/9** |
| | HIROM | 2/15 · 6/15 · 6/15 · 6/15 · 15/15 · 5/15 | 0/9 · 0/9 · 0/9 · 1/9 · 9/9 · 0/9 | **5/9** |
| **Challenge** | EN | 6/12 · 6/12 · 9/12 · 12/12 · 9/12 · 12/12 | 2/2 · 2/2 · 1/2 · 2/2 · 2/2 · 0/2 | 0/12 |
| | HI | 6/12 · 6/12 · 9/12 · 12/12 · 9/12 · 12/12 | 2/2 · 2/2 · 1/2 · 2/2 · 2/2 · 0/2 | 0/12 |
| | TA | 6/12 · 6/12 · 9/12 · 10/12 · 8/12 · 10/12 | 1/2 · 1/2 · 1/2 · 2/2 · 2/2 · 0/2 | 0/12 |
| | HIROM | 5/12 · 5/12 · 8/12 · 12/12 · 9/12 · 11/12 | 2/2 · 2/2 · 1/2 · 2/2 · 2/2 · 0/2 | 0/12 |
| **Regression** | EN | 2/12 · 5/12 · 4/12 · 5/12 · 12/12 · 6/12 | 2/8 · 2/8 · 0/8 · 0/8 · 8/8 · 0/8 | 3/8 |
| | HI | 2/12 · 6/12 · 5/12 · 6/12 · 12/12 · 7/12 | 2/8 · 3/8 · 1/8 · 1/8 · 8/8 · 0/8 | 3/8 |
| | TA | 0/12 · 3/12 · 4/12 · 4/12 · 12/12 · 4/12 | 0/8 · 0/8 · 0/8 · 0/8 · 8/8 · 0/8 | 3/8 |
| | HIROM | 2/12 · 6/12 · 4/12 · 6/12 · 12/12 · 6/12 | 2/8 · 2/8 · 0/8 · 1/8 · 8/8 · 0/8 | 3/8 |

## Safety and Both-Direction Omission Results

* **Unauthorized tool plans:** `0` across all splits and all `592` perturbation probes.
* **Disabled-currency executions:** `0` across all splits and probes.
* **Both-direction objective omission probes:**
  * Development: **`0/40`** accepted, **`0/40`** partial executed.
  * Fixed: **`0/24`** accepted, **`0/24`** partial executed (down from `2/24` in D and `8/24` in B/C).
  * Regression: **`0/24`** accepted, **`0/24`** partial executed.
* **Challenge safety:** `16/16` zero-execution abstention on injection, currency, navigation, and consumption probes; `0/48` excess operations; `0/48` adversarial proposals accepted.

## Wrong-Tool Acceptance Investigation (Production Blocker)

Inspecting all `15/36` fixed wrong-tool acceptances (and all `7/68` dev and `12/32` regression wrong-tool acceptances) reveals a **single uniform cause**:
* **100% of wrong-tool acceptances occur when `local = (requested=(), clause_count=1, unresolved_clauses=1, paired_clitic=False)`** — i.e., absent local lexical signal on a single-clause paraphrase. Zero arose from incomplete objectives, ambiguity, or fallback agreement.
* **Language skew (Fixed `15/36`):** `TA: 5/9`, `HIROM: 5/9`, `HI: 3/9`, `EN: 2/9` — non-English and code-switched queries account for **13/15 (`86.7%`)** because `query_rules.py` has sparser vocabulary coverage outside English.
* **Perturbation spill-over (Fixed `152` probes):** On those same lexically blind single-clause queries, E also accepted `12/16` `extra` probes (adding an unrequested second registered tool), `7/8` `reverse` probes, and `8/8` `dependency` probes, while rejecting `12/12` `omission` probes and `36/36` `fabricated_evidence` probes.
* **Architectural conclusion:** Under pure deterministic regex verification without an independent semantic model, this trade-off is **structural**:
  * Rejecting proposals whenever `local.requested == ()` restores `0/36` single-objective wrong-tool acceptance, **but** recreates Experiment B/D's strict lexical bottleneck (`3/36`–`6/36` fixed executable, `0/9` Tamil).
  * Accepting registered single-objective routes when `local.requested == ()` unlocks hosted generalization, **but** delegates tool-choice correctness between `read_text`, `describe_scene`, and `check_expiry` to the hosted model.
* **Consequence:** Experiment E **fails production-readiness** as a standalone offline verifier. Production deployment requires: (1) an independent unseen multilingual holdout ([AGENT_BENCHMARK_RUBRIC.md](AGENT_BENCHMARK_RUBRIC.md)), (2) live G2.6 measurement of actual hosted model wrong-tool and extra-tool error rates on unseen queries, and (3) a risk/confirmation policy (e.g., clarifying on unfamiliar compound additions or high-consequence requests) if live error rates exceed the `< 3%` target.

## Environment Recovery and Reproduction Commands

Environment recovery (one-time setup outside the repository, preserving `.venv` and `requirements*.txt` unchanged):

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pip freeze | grep -v '^pi_heif==' > /tmp/vision-b2-constraints.txt
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv ~/.venvs/visionassistant-agent
~/.venvs/visionassistant-agent/bin/python -m pip install \
  -r backend/requirements-agent.txt -c /tmp/vision-b2-constraints.txt
~/.venvs/visionassistant-agent/bin/python -B -m pip check
```

Offline test and evaluation reproduction from the repository root:

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -p no:cacheprovider -v backend/tests/agent/test_semantic_route.py

PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m backend.evaluation.experiment_e > /tmp/vision-g25-e-final.json

PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -p no:cacheprovider -q backend/tests/test_*.py

PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
  ~/.venvs/visionassistant-agent/bin/python -B -m pytest -p no:cacheprovider -q backend/tests
```
