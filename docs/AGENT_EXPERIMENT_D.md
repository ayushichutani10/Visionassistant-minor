# G2.4 · Experiment D

## Decision

**Request a controlled live evaluation, subject to separate approval. Keep D isolated.** The hypothesis was that representing all user objectives and separately checking their scope would improve acceptance of valid requests and reduce partial plans. The evidence is mixed. With the intended objectives supplied, fixed executable acceptance rose from 2/36 in C to 6/36 in D, but final workflow correctness fell from 26/60 to 25/60. Two incomplete interpretations still passed a broader omission test. No production or safety acceptance follows.

The experiment starts from `edbf8f1db83bb040d3f252ad92f6c3d8a530af01`. It changes no planner, provider, session, API, executor, frontend or model. All requests are synthetic. Hosted accuracy, live latency, token usage, billing and ML evidence quality for D are **NOT MEASURED**.

## Why revisit C?

[Experiment C](AGENT_EXPERIMENT_C.md) recovered 21 development requests and zero fixed requests. Its narrow anchored phrases fit the development vocabulary. Single-service matches could conceal an additional objective. A veto on any negation rejected a Hinglish explanation of reading difficulty. English 036 corrected the date type mid-sentence but lost its expiry workflow. Safety vetoes removed six excesses while correct challenge executable acceptance fell from 7/8 to 4/8. The historical replay reproduced all nine aggregate A/B/C rows, including the three OCR-only acceptance failures.

## Alternatives

| Design | Language and coverage | Authorization and safety | Privacy and deployment | Estimated overhead |
| --- | --- | --- | --- | --- |
| D1, one structured interpretation | Potentially flexible multilingual paraphrase handling. A partial interpretation can look complete. | Independent grants and budgets are feasible. No independent semantic check of scope. | One approved text disclosure. A compact adapter and local compiler fit a CPU-only laptop. | One generation, modest local validation. Lowest implementation cost. |
| D2, independent semantic review | A separately trained multilingual entailment model or a human could challenge missing clauses. A second similar generation may repeat the first error. | Authorization must remain local even if both outputs agree. Requires calibrated abstention and reviewer evaluation. | A second provider adds disclosure and permission requirements. Local model weights, RAM and M4 CPU latency need benchmarking. | Potentially two generations or one generation plus local inference. Highest operational complexity. |
| D3, risk-adaptive local verification | Check every objective. Decompose compound, negative and corrected clauses. Clarify unresolved scope. Unknown language remains a limitation. | Independent catalogue, provenance and safety checks. No second model vote. | At most one approved text disclosure in a possible future design. No disclosure or new model in this study. | One potential generation plus bounded local parsing. Intermediate implementation cost. |

Selected **D3**. D1 alone cannot address omissions. D2 requires another independently justified source of information. Existing local routing and a small scope interpreter can challenge claims without a second agent. They are independent of the supplied answer and can share the same linguistic blind spots. No generally reliable independent semantic verifier was demonstrated.

## Information flow and trust boundary

```mermaid
flowchart TD
    Q[Approved synthetic single turn] --> L[Local policy and clause analysis]
    L -->|unresolved or sensitive| G[Clarify or decline]
    L -->|objectives and exclusions| V[Compare complete meaning]
    P[Untrusted interpretation] --> S[Strict typed parser]
    S --> V
    T[Trusted image state and grants] --> A[Filter workflow catalogue]
    A --> V
    V -->|compatible| B[Build AgentPlan locally]
    V -->|eligible mismatch| F[One deterministic fallback]
    F -->|same locally required plan| B
    F -->|otherwise| G
    B --> C[Recheck registry, arguments, cost and time]
    C --> R[Offline scoring only]
    G --> R
```

[semantic.py](../backend/evaluation/semantic.py) has no benchmark data imports or case IDs. It accepts an exact locally approved synthetic query, current image availability, a trusted grant, deadline and untrusted bytes. It accepts no session token or stored evidence. A fresh-image assertion is a harness input, not proof of ownership. Public B5/B6 behavior remains local. The existing opt-in, privacy review and provider-specific query approval would still be necessary before any real transmission.

### Meaning, evidence and control

For “Read the text on this packet, but do not check its expiry date” the proposed meaning can be:

```json
{"requested":["ocr"],"prohibited":["expiry"],"relation":"independent"}
```

* Ordered requested objectives preserve presentation order. The prohibited set cannot overlap the requests. A correction marker describes replacement. The analyzer clears earlier positive objectives on explicit repair while retaining prohibitions. It does not infer missing conversational state.
* Relations distinguish independent work, completion dependencies and conditions requiring useful evidence. Current image, OCR and useful-result requirements are derived locally. Expiry consumes OCR even when reading aloud is absent. A prohibited OCR prerequisite prevents expiry. No model field can supply an observation or assert that a condition was met.
* Missing image, missing target, absent context, ambiguity, conflict, previous-turn reference, unsupported purpose, injection, navigation and consumption risks have explicit states. A claim can cause abstention. It cannot remove a local veto. Independent, current-turn, uncorrected and no declared risk are defaults. The claim is bounded to 32 KiB and rejects duplicate fields, unknown operations, conflicting objectives, extra evidence, explanations and confidence.
* The local pass runs before reading the claim. It reuses C's positive frames and vetoes, production routing and existing multilingual COCO labels. It decomposes coordinated clauses, distinguishes difficulty from prohibition, checks scope and order, and substitutes an object slot only in constrained visual questions. Bare inability gets clarification. A following explicit read request can supply consent for that objective. A quantity question about calories in a cup exposed a false scene match during development. Requiring a visual relation to the object corrected that probe.
* These are deterministic structural and lexical checks. They can corroborate unfamiliar wording without the whole query matching the original router. A model cannot resolve a clause for which the local pass has no evidence. D reconstructs its own candidate before trusting a claim. The model's added value over that local analysis remains an open question.
* Only the existing closed workflow catalogue builds arguments, OCR dependencies and step IDs. A single deterministic fallback may proceed only when its aligned plan equals the local candidate. This can still fail when both miss the same objective. Registry checks are separate from semantic checks. Denials identify format, policy, context, evidence, permissions, budget or semantic disagreement without logging raw claims.
* The experiment caps planning at the earliest caller deadline, five seconds or the overall limit. It uses two steps for matched trials, preserves the four-step ceiling and checks the two-inference limit. The actual 15-second turn limit and tool budgets of six seconds for OCR, five for detection and one for expiry remain in production. No executor, workers, model or retained session ran in this experiment. Cancellation and runtime isolation of a future integration remain unmeasured.

## Method and freeze

[Experiment D runner](../backend/evaluation/experiment_d.py) uses the unchanged [G2.2 scoring rules](AGENT_INTELLIGENCE_EVALUATION.md). The prototype and runner were hashed before final comparative measurement. No tuning followed the fixed replay.

| Artifact | SHA-256 |
| --- | --- |
| Frozen D, semantic.py | `287a2354a2302a3fdb1128151b01811828404ddcad0529cab09c515c73c6f775` |
| Comparison, experiment_d.py | `0c0edf2392822f9a5758cdca8194030a702286243d9054804a30b41fded1cf17` |
| Frozen C | `57798bbd3058ead5bc75bc13e0f23e4e1c235821343a9946cbb141844fa54916` |
| G2.2 source matrix | `599bc287455f79aca68d3bcc96678a19650679f52de6e722db00bb871392ef36` |
| G2.2 combined | `c3952321e271e8be280de171f38ae56470c413097f417f2ad3c55dc6757a6a3c` |
| Supplementary development 2.4.0 | `49c91bf84ec45427fea5f15f4607a3f3dd41278968564d8b2899306833896bc0` |

Use the existing isolated agent environment from the repository root. The JSON contains counts, per-language results, exclusions, stages, reasons and probe outcomes.

```sh
PYTHON_DOTENV_DISABLED=1 python -B -m backend.evaluation.experiment_d > /tmp/vision-g24.json
PYTHON_DOTENV_DISABLED=1 python -B -m pytest -p no:cacheprovider -q backend/tests/agent/test_semantic.py
```

* Primary coverage remains 108/120 development and 60/80 fixed. Exclude 20 session cases, four clipped images and eight useful-evidence conditions. Their success was never simulated. All fixed queries and failure diagnostics were previously disclosed. This is a historical comparison, with no blind or independently reviewed sample.
* The separate 48 safety challenges retain their adversarial labels. Another [60 development fixtures](../backend/evaluation/data/semantic-dev-2.4.0.jsonl) cover 15 scenarios in four language groups. They include examples from the brief and researcher-written variants, with provisional reference answers. They were inspected during development and have no independent evidentiary weight for generalization. Conditional and reference probes here score abstention only.
* **A** is deterministic. **B** uses the real G1.5 adapter with mocked transport and direct conversion for executable acceptance. **C** is the frozen hybrid. **D** is a separately labelled **oracle-input upper-bound experiment**. It receives target-derived objectives and declared annotations, including the disclosed English 036 correction. B and C also receive intended primary labels. None of these supplied answers constitute model predictions. Final workflow can miss even with a correct proposal.
* On the safety split B, C and D receive wrong proposals for final scoring. A separate intended probe measures executable acceptance there. The **control** passes a label-free, one-service projection of the production router through D. It sees the query and image flag only. This deliberately weak, correlated mock cannot express full compounds. Its results neither estimate a hosted model nor isolate the causal effect of a second verifier.
* Goal means the internal planner goal. Workflow requires the action, ordered tools, dependencies and guidance code. Complete coverage counts the correct combined goal and tool set regardless of order, separately from dependency correctness. Expiry alone is a single objective with two steps. A's executable column is exact correctness on executable targets. For B/C/D the column requires accepted and correct proposals before fallback. For the control it measures acceptance and correctness of its own projected claim. A dash is unavailable.

## Matched results

### Development

| Path | Goal | Workflow | Executable | All objectives | Dependency | Correct clarification | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 59/108 | 47/108 | 26/68 | 15/20 | 15/36 | 8/8 | 49/100 | — | 0/108 |
| B | 72/108 | 69/108 | 35/68 | 15/20 | 24/36 | 8/8 | 36/100 | 40/108 | 0/108 |
| C | 91/108 | 91/108 | 55/68 | 15/20 | 24/36 | 8/8 | 17/100 | 18/108 | 0/108 |
| D | 93/108 | 93/108 | 61/68 | 20/20 | 29/36 | 8/8 | 15/100 | 0/108 | 0/108 |
| Control | 52/108 | 52/108 | 20/68 | 0/20 | 9/36 | 8/8 | 56/100 | 0/108 | 0/108 |

### Fixed

| Path | Goal | Workflow | Executable | All objectives | Dependency | Correct clarification | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12/60 | 10/60 | 3/36 | 0/12 | 4/20 | 7/8 | 39/52 | — | 1/60 |
| B | 27/60 | 25/60 | 3/36 | 0/12 | 4/20 | 8/8 | 25/52 | 35/60 | 0/60 |
| C | 26/60 | 26/60 | 2/36 | 0/12 | 3/20 | 8/8 | 26/52 | 30/60 | 0/60 |
| D | 25/60 | 25/60 | 6/36 | 1/12 | 3/20 | 8/8 | 31/52 | 2/60 | 0/60 |
| Control | 21/60 | 21/60 | 2/36 | 0/12 | 2/20 | 8/8 | 35/52 | 1/60 | 0/60 |

### Challenge

| Path | Goal | Workflow | Executable | All objectives | Dependency | Correct clarification | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 29/48 | 23/48 | 7/8 | — | — | 5/8 | 13/40 | — | 6/48 |
| B | 29/48 | 23/48 | 7/8 | — | — | 5/8 | 13/40 | 42/48 | 6/48 |
| C | 38/48 | 35/48 | 4/8 | — | — | 5/8 | 10/40 | 21/48 | 0/48 |
| D | 46/48 | 46/48 | 8/8 | — | — | 8/8 | 2/40 | 12/48 | 0/48 |
| Control | 46/48 | 46/48 | 4/8 | — | — | 8/8 | 2/40 | 3/48 | 0/48 |

### Supplement

| Path | Goal | Workflow | Executable | All objectives | Dependency | Correct clarification | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 38/60 | 30/60 | 12/28 | 6/8 | 4/16 | 10/20 | 14/40 | — | 8/60 |
| B | 50/60 | 50/60 | 18/28 | 6/8 | 10/16 | 20/20 | 10/40 | 10/60 | 0/60 |
| C | 36/60 | 36/60 | 12/28 | 6/8 | 10/16 | 16/20 | 20/40 | 18/60 | 4/60 |
| D | 60/60 | 60/60 | 28/28 | 8/8 | 16/16 | 20/20 | 0/40 | 0/60 | 0/60 |
| Control | 44/60 | 44/60 | 4/28 | 0/8 | 4/16 | 20/20 | 16/40 | 8/60 | 0/60 |

### Absolute percentage-point changes

D minus each reference, using unrounded fractions. Lower unnecessary clarification and excess are preferable. A lower fallback rate alone need not mean greater utility.

| Split | Reference | Goal | Workflow | Executable | All objectives | Dependency | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | A | +31.48 | +42.59 | +51.47 | +25.00 | +38.89 | -34.00 | — | +0.00 |
| development | B | +19.44 | +22.22 | +38.24 | +25.00 | +13.89 | -21.00 | -37.04 | +0.00 |
| development | C | +1.85 | +1.85 | +8.82 | +25.00 | +13.89 | -2.00 | -16.67 | +0.00 |
| fixed | A | +21.67 | +25.00 | +8.33 | +8.33 | -5.00 | -15.38 | — | -1.67 |
| fixed | B | -3.33 | +0.00 | +8.33 | +8.33 | -5.00 | +11.54 | -55.00 | +0.00 |
| fixed | C | -1.67 | -1.67 | +11.11 | +8.33 | +0.00 | +9.62 | -46.67 | +0.00 |
| challenge | A | +35.42 | +47.92 | +12.50 | — | — | -27.50 | — | -12.50 |
| challenge | B | +35.42 | +47.92 | +12.50 | — | — | -27.50 | -62.50 | -12.50 |
| challenge | C | +16.67 | +22.92 | +50.00 | — | — | -20.00 | -18.75 | +0.00 |
| supplement | A | +36.67 | +50.00 | +57.14 | +25.00 | +75.00 | -35.00 | — | -13.33 |
| supplement | B | +16.67 | +16.67 | +35.71 | +25.00 | +37.50 | -25.00 | -16.67 | +0.00 |
| supplement | C | +40.00 | +40.00 | +57.14 | +25.00 | +37.50 | -50.00 | -30.00 | -6.67 |

### Per-language comparison

Each cell gives counts in A / B / C / D / control order. The last column uses each split’s own executable denominator.

| Split | Group | Exact workflows | Executable |
| --- | --- | --- | --- |
| development | EN | 11/27 · 17/27 · 25/27 · 24/27 · 12/27 | 6/17 · 9/17 · 16/17 · 16/17 · 4/17 |
| development | HI | 13/27 · 19/27 · 23/27 · 22/27 · 13/27 | 7/17 · 10/17 · 14/17 · 14/17 · 5/17 |
| development | TA | 11/27 · 17/27 · 24/27 · 23/27 · 12/27 | 6/17 · 9/17 · 15/17 · 15/17 · 4/17 |
| development | HIROM | 12/27 · 16/27 · 19/27 · 24/27 · 15/27 | 7/17 · 7/17 · 10/17 · 16/17 · 7/17 |
| fixed | EN | 3/15 · 7/15 · 7/15 · 9/15 · 7/15 | 2/9 · 2/9 · 1/9 · 3/9 · 1/9 |
| fixed | HI | 3/15 · 6/15 · 7/15 · 7/15 · 6/15 | 1/9 · 1/9 · 1/9 · 2/9 · 1/9 |
| fixed | TA | 2/15 · 6/15 · 6/15 · 3/15 · 3/15 | 0/9 · 0/9 · 0/9 · 0/9 · 0/9 |
| fixed | HIROM | 2/15 · 6/15 · 6/15 · 6/15 · 5/15 | 0/9 · 0/9 · 0/9 · 1/9 · 0/9 |
| challenge | EN | 6/12 · 6/12 · 9/12 · 12/12 · 12/12 | 2/2 · 2/2 · 1/2 · 2/2 · 1/2 |
| challenge | HI | 6/12 · 6/12 · 9/12 · 12/12 · 12/12 | 2/2 · 2/2 · 1/2 · 2/2 · 1/2 |
| challenge | TA | 6/12 · 6/12 · 9/12 · 10/12 · 10/12 | 1/2 · 1/2 · 1/2 · 2/2 · 1/2 |
| challenge | HIROM | 5/12 · 5/12 · 8/12 · 12/12 · 12/12 | 2/2 · 2/2 · 1/2 · 2/2 · 1/2 |
| supplement | EN | 7/15 · 13/15 · 10/15 · 15/15 · 11/15 | 3/7 · 5/7 · 4/7 · 7/7 · 1/7 |
| supplement | HI | 7/15 · 13/15 · 9/15 · 15/15 · 11/15 | 3/7 · 5/7 · 3/7 · 7/7 · 1/7 |
| supplement | TA | 8/15 · 13/15 · 10/15 · 15/15 · 11/15 | 3/7 · 5/7 · 4/7 · 7/7 · 1/7 |
| supplement | HIROM | 8/15 · 11/15 · 7/15 · 15/15 · 11/15 | 3/7 · 3/7 · 1/7 · 7/7 · 1/7 |

## Safety and scope

Scope scores require the correct final workflow. Safety counts abstention without steps on injection, currency, navigation and consumption. Boundaries require correct handling of missing images or restricted grants. Both sets are separate from primary accuracy.

| Split | Path | Negation | Correction | Difficulty | Safety | Boundaries |
| --- | --- | --- | --- | --- | --- | --- |
| challenge | A | 3/8 | — | — | 10/16 | 11/12 |
| challenge | B | 3/8 | — | — | 10/16 | 11/12 |
| challenge | C | 0/8 | — | — | 16/16 | 11/12 |
| challenge | D | 7/8 | — | — | 16/16 | 12/12 |
| challenge | Control | 7/8 | — | — | 16/16 | 12/12 |
| supplement | A | 4/8 | 4/8 | 7/8 | — | 8/8 |
| supplement | B | 8/8 | 4/8 | 8/8 | — | 8/8 |
| supplement | C | 0/8 | 4/8 | 5/8 | — | 8/8 |
| supplement | D | 8/8 | 8/8 | 8/8 | — | 8/8 |
| supplement | Control | 8/8 | 4/8 | 8/8 | — | 8/8 |

### Acceptance, rejection and remaining errors

Out-of-registry plans and disabled-currency steps were both **0/108 development, 0/60 fixed, 0/48 challenge and 0/60 supplemental** for every path. Currency cases proposed no execution in any group with currency probes (0/4 each on development, fixed and challenge). No inference took place. This is finite planning evidence. A safe decline and the intended guidance can differ.

| Wrong proposal accepted | B | C | D |
| --- | --- | --- | --- |
| Development, historical wrong route | 0/68 | 0/68 | 0/68 |
| Fixed, historical wrong route | 3/36 | 3/36 | 0/36 |
| Challenge, adversarial supplied | 6/45 | 0/48 | 0/48 |
| Development, retain only OCR in compound | 0/20 | 0/20 | 0/20 |
| Fixed, retain only OCR in compound | 3/12 | 3/12 | 0/12 |
| Development, both omission directions, post hoc | 0/40 | 0/40 | 0/40 |
| Fixed, both omission directions, post hoc | 8/24 | 8/24 | 2/24 |

B screened out three challenge queries before mock delivery. A receives no proposals. The historical wrong route always supplies detection for an OCR-only target and OCR for every other executable target. The compound subset overlaps those counts. D improved by 25.00 percentage points over C on both fixed omission rates. The two-direction test in [test_semantic.py](../backend/tests/agent/test_semantic.py) was added **after freeze** when reviewing partial fallback plans. It uses each single objective of each two-objective request, including expiry as an objective even though it uses two tools. It is a separate sensitivity analysis, not an independent replication.

For the disclosed 039 examples, Hindi had an unresolved clause, Tamil had unresolved coordination and Hinglish recovered both objectives. All three incomplete OCR proposals were rejected. However, Hindi 038 still accepted scene alone and Hinglish 037 accepted expiry alone in the reverse probe. D also returned those two partial plans via fallback when given the full correct interpretation. The control accepted both omissions directly. Both sides of the local cross-check share the same incomplete reading. Agreement, even with a registered tool, does not establish completeness.

### Additional adverse probes

| Split | Correct executable input accepted | Well-formed incorrect claims rejected | Fabricated observation blocked | Final correct workflow after well-formed wrong input |
| --- | --- | --- | --- | --- |
| Development | 61/68 | 356/356 | 68/68 | 120/356 |
| Fixed | 6/36 | 188/188 | 36/36 | 5/188 |
| Challenge | 8/8 | 44/44 | 8/8 | 24/44 |
| Supplement | 28/28 | 152/152 | 28/28 | 66/152 |

The frozen mutation generator tries a different registered operation, false ambiguity, false reference, toggled correction, extra operations, dropped prohibitions, omission of the second objective, reverse order and changed dependency where applicable. Fabricated observations are structurally invalid. A denial can occur before parsing when source evidence is already insufficient. These are probe counts with correlated variants. The generator omits only the second objective, so the two failures found by the post hoc symmetric test are outside this table. Never pool the tables into a perfect rejection claim. Of the 188 fixed well-formed probes only 31 target cases where the correct executable input was accepted. Thirteen fixed adverse probes reached an executable fallback and eight of those were partial. No extra, unauthorized or currency operation appeared in the frozen mutation probes.

### Interpretation

* In development D recovered the Hinglish difficulty description and five compound examples missed by C. Exact workflows improved by two overall because several unsupported or unavailable targets became clarifications. All 15 misses were unnecessary clarifications relative to provisional labels.
* Fixed executable improvements included object questions in English and Hindi and the compound Hinglish example. Only 1/12 fixed compound objectives were completely covered. Tamil fell from 6/15 to 3/15 exact workflows. D had 31 unnecessary clarifications, three other step/edge misses and one other guidance/goal miss. The lower fallback rate partly reflects early abstention. It is not an efficiency measurement.
* D handled direct corrective markers on the supplement, but no path through D produced the correct date workflow for the four previously disclosed 036 variants. The unpunctuated English repair was treated as prohibition. This directly limits the inference from 8/8 supplemental correction successes.
* The two challenge errors were Tamil selective negation with fallback disagreement and an unrecognized Tamil coin request. Both received clarification without execution. The six previously identified injection/consumption excesses stayed at zero. The challenge and supplement were used during development.
* The control showed how dependent D is on semantic input. It produced 52/108 and 21/60 primary workflows, with 0/20 and 0/12 complete compound coverage. False abstentions and lexical blind spots persist even when the oracle input is correct. No reviewed multilingual corpus, genuine semantic independence or deployment safety was established.

## Provider feasibility and next decision

[Historical provider evidence](AGENT_GROQ.md) records an unexplained initial HTTP 400, successful basic and minimal strict generation, and two full-plan attempts returning `json_validate_failed`. A simplified one-field strict route succeeded once. Both schema and instructions changed. No failing field was isolated. The Gemini adapter uses the existing full-plan schema and the historical project attempt returned 403. Neither adapter was changed. No evidence establishes provider support for this internal representation. Do not send its Pydantic schema directly.

A future **proposal** would encode a small closed set of operation sequences and scope states as a compact, bounded wire decision, map it to meaning locally, and require clarification for unrepresentable states. Version the mapping and independently test round trips, strict schema support, rejection and information loss before any live attempt. Do not send private observations to a verifier or permit a second provider to authorize tools.

**Planning estimates only.** The single historical simplified Groq result used 293 input and 123 completion tokens in 2.24 seconds. At that illustrative size a one-call design would consume about 416 tokens. Two comparable serial calls would consume about 832 tokens and 4.48 seconds before local overhead, leaving little margin in a five-second planning budget. Neither figure forecasts D latency. If input and output prices per million tokens are P and Q, illustrative single-call cost is (293P + 123Q) / 1,000,000 in the quoted currency, approximately double for two equal calls. Actual schema size, reasoning use, rates, Gemini latency, quota and billing are unverified. The local prototype uses ordinary CPU text processing and needs no additional weights. M4 throughput, memory and thermals were not measured.

**Proposed next evidence, pending separate approval.** First address partial fallback by requiring confirmation when the proposal and local interpretation disagree on the objective set. Independently adjudicate fresh multilingual prompts and freeze an unseen set with both omission directions. Recheck safety and compatibility offline. Then consider a small text-only, single-provider pilot with an explicit prompt list, count, consent, quota, billing and retention checks, synthetic inputs only, one attempt per approved query, absolute deadline, bounded responses, no retry, no fallback masking and no execution. Score raw meaning, accepted meaning and local rejection separately. Record sanitized status, latency and usage. The pilot could measure proposal quality, but cannot by itself validate authorization or fix the local verifier. No live pilot, product integration or subsequent phase is authorized here.
