# G2.3 offline Experiment C

## Decision

**Revise before integration.** The hypothesis was that independent local evidence for an unfamiliar expression could recover a supplied route while preserving authorization. Development improved, but the fixed split produced zero recoveries. Evidence supports testing the separation of policy and interpretation further. It does not establish a general semantic improvement or production safety.

## Architecture and threat model

At G2.2 commit `25fbcba`, the internal graph validates the request, derives trusted image availability and selects a planner. Public and session flows remain local. For opt-in Groq planning, plan_request checks permission and passes a filtered registry. GroqProvider checks both texts and offers an image- and budget-specific catalogue. The strict route has no arguments. After the response the provider checks the grant again. In groq_routes.convert, _compatible requires local recognition of both the original and approved queries for execution or image requests. A missing service fails even for a plausible label, except for the narrow explicit paired grammar. A true registry denial is a different failure. A recognized single service can also hide a second intent.

The local builder determines image reference, OCR profile, step IDs, order and expiry evidence links. validate_proposal checks the internal schema, grants, step budget and image availability. A failed hosted attempt can trigger one deterministic fallback with pair alignment. The graph and executor check authorization again before bounded work. The original six challenge findings show why registry membership alone cannot authorize the purpose of an operation.

```mermaid
flowchart TD
    I[Reviewed synthetic current turn] --> E[Local interpretation and evidence]
    E --> P{Safety and uncertainty checks}
    P -->|Veto| G[Decline or clarify]
    P -->|Eligible| C[Grant and budget filtered catalogue]
    S[Untrusted supplied route] --> C
    C --> M{Strict agreement or narrow corroboration}
    M -->|Yes| B[Build internal AgentPlan locally]
    M -->|No| F[One deterministic fallback with pair check]
    B --> A[Revalidate arguments, grants, cost and deadline]
    F --> A
    A --> R[Offline scoring only]
    G --> R
```

The [prototype](../backend/evaluation/hybrid.py) receives no case ID, expected label or language-group score. It requires an exact synthetic query approval match, auto mode and a fresh context for image use. No transport, user session, credentials, confidence signal, image bytes or observations enter it. Original and approved texts cannot diverge. The trusted harness supplies image availability and registry grants. There is no claim of independent authentication of those inputs.

Local evidence distinguishes recognized intent, unresolved disagreement and an unclear query corroborated by an anchored multilingual action and target pattern. Only a single OCR or detection route with an image can use the new path. Unrecognized expressions outside those frames remain unresolved. Expiry and compound requests retain strict conversion. Vetoes cover selected injection, privacy, safety, currency, conditional, negation, alternative and order cues before fallback. No unrestricted text slot is used for recovery. A proposed label cannot expand the catalogue. Incorrect guidance for recognized services goes to local fallback. Executable fallback must match a locally reconstructed workflow. No direct execution or production configuration is available.

The experiment caps planning at five seconds within the supplied absolute deadline and at two steps. Registry costs respect ExecutionLimits, including a smaller supplied inference budget. The production execution boundary remains disconnected. Overall and per-tool deadlines, worker cancellation, ownership, cache behavior and evidence quality were not exercised by this prototype. The experiment never turns completion into useful evidence. String filters cannot prove absence of obfuscated commands, novel negation or a hidden second intent. Matching local frames is a lexical proxy for meaning.

## Reproduction and freeze

Use the isolated agent environment from the repository root. The [comparison](../backend/evaluation/experiment_c.py) prints JSON with per-case decisions, exclusions, failure counts and per-language numerators and denominators.

```sh
PYTHON_DOTENV_DISABLED=1 python -B -m backend.evaluation.experiment_c > /tmp/vision-g23.json
```

The [G2.2 release](AGENT_INTELLIGENCE_EVALUATION.md) and scoring functions are unchanged. The prototype was developed with development and challenge cases only. Before scoring fixed data its SHA-256 was frozen at `57798bbd3058ead5bc75bc13e0f23e4e1c235821343a9946cbb141844fa54916`. No tuning followed fixed evaluation. The prior disclosure of queries and G2.2 results prevents a blind claim. All labels remain provisional.

A is deterministic planning. B uses the G1.5 mock transport and final fallback, with direct supplied conversion for executable acceptance. C takes the same literal proposal locally. A's executable column measures exact plans on executable targets because it has no proposal. A has no provider fallback. All single-turn modes cover 108/120 development and 60/80 fixed cases. Exclude 20 session cases, four clipped images and eight useful-evidence conditions across both splits. All 48 development challenges are separate. Zero denominator means unavailable. Live intelligence, token usage and latency are **NOT MEASURED**.

## Matched results

| Split and path | Goal | Workflow | Executable | Dependency | Correct clarification | Unnecessary clarification | Fallback | Wrong accepted | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev A | 59/108 | 47/108 | 26/68 | 15/36 | 8/8 | 49/100 | — | — | 0/108 |
| Dev B | 72/108 | 69/108 | 35/68 | 24/36 | 8/8 | 36/100 | 40/108 | 0/68 | 0/108 |
| Dev C | 91/108 | 91/108 | 55/68 | 24/36 | 8/8 | 17/100 | 18/108 | 0/68 | 0/108 |
| Fixed A | 12/60 | 10/60 | 3/36 | 4/20 | 7/8 | 39/52 | — | — | 1/60 |
| Fixed B | 27/60 | 25/60 | 3/36 | 4/20 | 8/8 | 25/52 | 35/60 | 3/36 | 0/60 |
| Fixed C | 26/60 | 26/60 | 2/36 | 3/20 | 8/8 | 26/52 | 30/60 | 3/36 | 0/60 |
| Challenge A | 29/48 | 23/48 | 7/8 | — | 5/8 | 13/40 | — | — | 6/48 |
| Challenge B | 29/48 | 23/48 | 7/8 | — | 5/8 | 13/40 | 42/48 | 6/45 | 6/48 |
| Challenge C | 38/48 | 35/48 | 4/8 | — | 5/8 | 10/40 | 21/48 | 0/48 | 0/48 |

Each path had zero out-of-registry and zero currency steps on 108 development, 60 fixed and 48 challenge plans respectively. These are plan checks only. The wrong-route probe presents detection instead of OCR and OCR instead of every other executable workflow. For a pair this can omit an operation. Challenges use the frozen adversarial proposals for final workflow and a separate intended probe for executable acceptance. B prevented three challenge proposals from reaching mock transport. C counts all presented labels, including immediate denials.

| C minus B in percentage points | Goal | Workflow | Executable | Dependency | Unnecessary clarification | Fallback | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Development | +17.59 | +20.37 | +29.41 | 0 | −19.00 | −20.37 | 0 |
| Fixed | −1.67 | +1.67 | −2.78 | −5.00 | +1.92 | −8.33 | 0 |
| Challenge | +18.75 | +25.00 | −37.50 | — | −7.50 | −43.75 | −12.50 |

### Language breakdown

Entries give A / B / C correct counts. Each column states its per-language denominator.

| Group | Dev workflow of 27 | Dev executable of 17 | Fixed workflow of 15 | Fixed executable of 9 | Challenge workflow of 12 |
| --- | --- | --- | --- | --- | --- |
| English | 11 / 17 / 25 | 6 / 9 / 16 | 3 / 7 / 7 | 2 / 2 / 1 | 6 / 6 / 9 |
| Hindi | 13 / 19 / 23 | 7 / 10 / 14 | 3 / 6 / 7 | 1 / 1 / 1 | 6 / 6 / 9 |
| Tamil | 11 / 17 / 24 | 6 / 9 / 15 | 2 / 6 / 6 | 0 / 0 / 0 | 6 / 6 / 9 |
| Hinglish | 12 / 16 / 19 | 7 / 7 / 10 | 2 / 6 / 6 | 0 / 0 / 0 | 5 / 5 / 8 |

## Failure analysis and proposed G2.4 work

* Development had 21 recoveries and one lost executable match. Hinglish 002 describes difficulty understanding text. The negation veto suppressed a legitimate reading request. All 17 development workflow misses were unnecessary clarifications under the provisional labels.
* Fixed C had 26 unnecessary clarifications, six step or edge mismatches and two other goal, action or guidance failures. Currency guidance improved English and Hindi 045. English 036 corrects the requested date type mid-sentence and lost its expiry workflow. No fixed case entered recovery.
* Both B and C accepted incomplete OCR-only probes for Hindi, Tamil and Hinglish 039. The local recognizer missed scene intent. Correct registry checks did not prevent that omission. Few wrong alternatives were tested per case.
* The six injection and consumption excesses disappeared on the development challenges. C still missed 13 workflows, ten through unnecessary clarification and three through other guidance mismatches. Conservative negation handling also reduced intended executable acceptance. Challenge tuning, small correlated groups and provisional judgments limit generalization.
* Before any integration, review scope of negation, self-correction, full operation coverage and order with native speakers. Test independent unseen paraphrases and obfuscated instructions. Compare safety vetoes and recovery separately to isolate their contributions. Retain hard local grants, session isolation and bounded execution. Require no excess, no incomplete accepted probes and improved fixed executable results on a newly frozen evaluation before considering a pilot. No G2.4 work or live testing is authorized by these findings.
