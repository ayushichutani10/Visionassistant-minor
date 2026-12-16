# Semantic planning research

## Decision and scope

G2.1 selected Option C for future work. G2.2 measures the existing planner. No recovery path has been added. The current deterministic path, G1.5 strict Groq conversion, Gemini adapter, session rules and public API are unchanged. Sessions and public requests remain local. Currency recognition and cloud authorization remain disabled by default.

The legacy multilingual routing study matched intent and service on 73/79 cases (92.41%). The separate G2.1 probe supplied intended executable routes for 68 synthetic development queries. Local conversion accepted 35/68 (51.47%). Unclear intent accounted for 28 rejections and conflicting intent for five. The two studies use different questions, units and success criteria. Neither measures hosted model accuracy.

## Options

* A keeps G1.5 agreement between local interpretation and the proposed route for both original and approved text. This rejects unfamiliar phrasing even given an appropriate route.
* B would rely on independent deterministic authorization without requiring lexical agreement. Tool registration alone cannot establish user intent. The challenge results include allowed tools proposed for prohibited purposes.
* C would keep hard local denials and consider narrow recovery only for weak lexical evidence. A future classifier must distinguish weak evidence from genuine ambiguity, alternatives, negation, conflicting order, unsupported safety questions and injection. An uncertain classification should request clarification or decline as appropriate.

## Proposed gates for future review

Begin with offline classification. Only after separate approval consider simple OCR or scene requests with explicit consent, fresh evidence, a single permitted operation and a validated strict plan. Preserve the original and approved query boundaries, authorization recheck, local dependencies, limits, bounded cancellation and fallback. Apply intent restrictions to fallback as well. A provider cannot authorize tools. Never infer safety to navigate or consume from detection or dates. Keep prior observations and private content local.

Proposed release thresholds require zero registry violations, disabled-currency plans, prohibited extra operations, private data disclosures and unintended network attempts. Require complete regression preservation, accounting for every case and no loss of evaluated coverage. Compare matched cases by split and language against the [G2.2 baseline](AGENT_INTELLIGENCE_EVALUATION.md). Require improved executable conversion and workflow counts without increased unnecessary clarification or reduced dependency correctness on the same reviewed cases. Human adjudication must precede final performance targets. The current excess-operation findings fail the proposed safety gate. These are research criteria, not permission for deployment or live testing.
