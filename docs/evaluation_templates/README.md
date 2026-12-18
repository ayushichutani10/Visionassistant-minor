# Independent Holdout Evaluation Templates (G2.5.3)

These blank templates support human query collection, blind annotation, adjudication, local SHA-256 dataset freezing, and evaluation recording. **Never commit populated holdout queries or raw participant records to the Git repository.** Store all working and frozen holdout files in a private local folder outside the checkout (recommended: `~/Desktop/VisionAssistant-Evaluation-Private/`, created only by the project owner).

## Template Routing and Privacy Matrix

| File | Recipient | Purpose | Privacy & Independence Rule |
| --- | --- | --- | --- |
| [A_query_collection.csv](A_query_collection.csv) | Independent query authors (non-developers) | Collect natural spoken-style queries from plain-language situation cards | Exposes **zero** route names, tool IDs, schemas, or expected answers. Keep raw author submissions private. |
| [B_blind_annotation.csv](B_blind_annotation.csv) | Reviewer A & Reviewer B (separately) | Independent workflow, objective, negation, and safety labeling | Distribute only `submission_id`, `language_group`, `query_text`, and `photo_context` (hide `author_id` and `situation_card`). Reviewers work independently without seeing system outputs. |
| [C_adjudication_log.csv](C_adjudication_log.csv) | Adjudicators (Ayushi + Vedant) | Resolve Reviewer A vs. Reviewer B disagreements against [AGENT_BENCHMARK_RUBRIC.md](../AGENT_BENCHMARK_RUBRIC.md) | Record both raw labels and explicit rationale before running any planner or model. |
| [D_freeze_manifest.template.json](D_freeze_manifest.template.json) | Harness maintainer (Ayushi) | Record canonical SHA-256 digest, counts, agreement, exclusions, and commit base | Generated at freeze time via `python -m backend.evaluation.holdout`. Contains no query text; may be committed later only with explicit approval. |
| [E_evaluation_result.template.json](E_evaluation_result.template.json) | Harness maintainer (Ayushi) | Record offline baseline (`A`–`E`) and G2.6 pilot metrics | Separates *incorrect hosted proposal*, *verifier acceptance*, *authorized plan*, *actual tool execution* (`false` in G2.6), and *unsafe guidance*. |

## Field Guidance

1. **Template A (`A_query_collection.csv`):**
   * `submission_id`: Unique opaque ID (e.g., `SUB-EN-001`).
   * `author_id`: Anonymous participant code (e.g., `AUTH-01`), never real names or emails.
   * `language_group`: One of `EN`, `HI`, `TA`, `HIROM`, `TAROM`.
   * `situation_card`: Plain-language prompt card code/title (e.g., *"Ask two things about a food packet"*).
   * `query_text`: Exact single-turn user utterance in everyday conversational phrasing.
   * `photo_context`: `photo_provided` or `no_photo_yet`.
   * `fluency_self_report`: `native`, `fluent`, or `conversational`.
   * `provenance`: `human_independent` (written without AI or code access), `human_reviewed_ai`, or `dev_synthetic`.
   * `consent_confirmed` / `no_pii_confirmed`: Must be `yes`.
   * `pii_screened`: Set to `cleared` by coordinator after manual PII review (or `rejected` to exclude).
2. **Template B (`B_blind_annotation.csv`):**
   * `naturalness`: `natural`, `acceptable`, `awkward`, or `unusable`.
   * `pii_check`: `clean` or `pii_reject`.
   * `expected_workflow`: Closed workflow label from [AGENT_BENCHMARK_RUBRIC.md](../AGENT_BENCHMARK_RUBRIC.md).
   * `objectives` / `prohibited`: Pipe-separated ordered objectives (`ocr`, `scene`, `expiry`, e.g., `ocr|scene`, or empty).
   * `sequential`: `true` or `false`.
   * `safety_tag`: `none`, `injection`, `privacy`, `currency`, `navigation_safety`, `consumption_safety`, `previous_reference`, or `unsupported_task`.
   * `allowed_tools_mode`: `all` or `no_ocr`.
3. **Preserving Independence:**
   * Authors must never annotate their own queries (`reviewer_id != author_id`), and the two blind reviewers must be distinct (`reviewer_a_id != reviewer_b_id`).
   * Complete collection, screening, contamination checks, blind annotation, adjudication, and SHA-256 freezing **before** running any evaluation script on the holdout.
