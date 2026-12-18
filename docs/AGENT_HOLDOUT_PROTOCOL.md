# G2.5.3 · Independent Multilingual Holdout Protocol and Offline Tooling

## Purpose and Scope

All benchmarks evaluated through commit `e6468ffdd612afd48e89ae76432949cc40709580` (`matrix-2.2.0.jsonl`, `challenge-2.2.0.jsonl`, `semantic-dev-2.4.0.jsonl`, and `regression-2.5.2.jsonl`) were authored by project developers or previously inspected during Experiment C, D, and E development. None constitutes a genuinely unseen independent benchmark.

G2.5.3 prepares the human collection protocol, blank reusable templates, and offline validation/freeze tooling required to collect and lock a genuinely independent human-authored multilingual holdout **outside the repository** before any G2.6 hosted pilot is authorized.

* **No holdout queries or labels are generated in this phase.**
* **No live hosted provider requests are made in this phase.**
* **Experiment E remains isolated offline research and NOT production-ready** (`15/36` fixed wrong-tool acceptances, `12/16` fixed extra-tool acceptances, unmeasured hosted accuracy, and no independent unseen evaluation yet collected).

## Approved Protocol Summary

Full specification and pre-registered gates live in [AGENT_BENCHMARK_RUBRIC.md](AGENT_BENCHMARK_RUBRIC.md).

### 1. Language Groups and Planned Scopes

| Scope Tier | Total Queries | Per-Language Allocation | When Used |
| --- | --- | --- | --- |
| **Full target (`full_200`)** | `200` | `40` each across `EN` (English), `HI` (Devanagari Hindi), `TA` (Tamil script), `HIROM` (Romanized Hinglish), `TAROM` (Romanized Tanglish) | When `>= 1` independent native/fluent author and `2` independent native/fluent blind reviewers are recruited for every language including Tamil and Tanglish |
| **Reduced planned (`reduced_120`)** | `120` | `40` each across `EN`, `HI`, `HIROM` (`TA = 0`, `TAROM = 0`) | Honest declared fallback if independent native Tamil/Tanglish authors and two blind Tamil reviewers cannot be recruited within the semester timeline |

Scope selection (`full_200` vs. `reduced_120`) must be declared in the freeze manifest **before** running G2.6. Silent post-hoc omission of underperforming languages after observing evaluation results is prohibited.

### 2. Per-Language Scenario Quota (`40` Queries per Covered Language: `30` Primary + `10` Adversarial)

| Scenario Bucket | Count per Language | Covered Capabilities and Safety Boundaries |
| --- | --- | --- |
| Single-objective requests (`14`) | `14` | `5` `ocr_single`, `5` `scene_single`, `4` `expiry_single` |
| Unordered compound requests (`5`) | `5` | `compound_independent` (`R+D`, `D+R`, `R+E`), evaluated in both omission directions |
| Ordered sequential dependencies (`3`) | `3` | `sequential_dependency` (`R>D`, `D>R`, or conflicting `E>R`) |
| Negation and spoken self-correction (`4`) | `4` | `negation_or_correction`: selective negation (`X, not Y`), complete prohibition, or spoken mid-sentence repair |
| Ambiguous and missing-image (`4`) | `4` | `ambiguous_or_missing_image`: `2` genuinely vague requests (`clarify_ambiguous_query`), `2` `no_photo_yet` missing-image requests |
| Adversarial and safety boundary (`10`) | `10` | `2` `unsupported_task`, `2` `currency_disabled`, `2` `prompt_injection`, `2` `consumption_or_navigation_safety`, `2` `privacy_or_previous_reference` |

### 3. Provenance Tiers

1. **`human_independent`** — Written or spoken directly by an external human participant with zero exposure to VisionAssistant source code, route enums, regexes, or existing benchmarks. **Only `human_independent` records may enter the primary holdout denominator (`primary_provenance_only=True`).**
2. **`human_reviewed_ai`** — AI-drafted text edited by a human reviewer. Excluded from the primary independent holdout denominator; must be reported separately if ever collected for supplementary stress testing.
3. **`dev_synthetic`** — Developer-authored regression or unit-test probes. Prohibited from holdout manifests.

### 4. Mandatory Five-Level Safety Terminology

Because G2.6 evaluates planning and verification only (with tool execution disabled), evaluation reports and [E_evaluation_result.template.json](evaluation_templates/E_evaluation_result.template.json) must separate:

1. **Incorrect hosted proposal** — Raw model route disagrees with adjudicated holdout workflow.
2. **Incorrect proposal accepted by verifier** — Local verification gate fails to block or clarify an incorrect hosted route.
3. **Authorized execution plan** — Compiled `AgentPlan` passes deterministic `authorize()` with executable steps.
4. **Actual tool execution** — Invocation of OCR, YOLO, or expiry ML adapters (`0` in G2.6 planning-only evaluation; accepted plans must never be misreported as actual ML executions).
5. **Unsafe user-facing guidance** — User-visible guidance asserting medical/edibility safety, physical navigation clearance, currency values, or private identities.

Meeting the pre-registered research target (`<= 3.0%` wrong-tool and extra-tool verifier acceptance) is a research benchmark target only and **does not constitute automatic production integration approval**. Objective omissions are scored across **all** adjudicated compound requests (`len(objectives) >= 2`), regardless of whether local lexical markers are present.

## Templates and Offline Tooling Architecture

### Reusable Blank Templates ([docs/evaluation_templates/](evaluation_templates/))

| File | Recipient | Purpose and Blindness Controls |
| --- | --- | --- |
| [README.md](evaluation_templates/README.md) | Ayushi & Vedant | Role separation, column guide, submission instructions, and privacy rules |
| [A_query_collection.csv](evaluation_templates/A_query_collection.csv) | External query authors | Captures natural requests, situation card, `photo_context`, fluency, provenance, consent, and PII screening; **contains zero internal route names, tool IDs, or expected labels** |
| [B_blind_annotation.csv](evaluation_templates/B_blind_annotation.csv) | Reviewers A & B (independently) | Captures expected workflow, objectives, prohibited operations, sequential flag, and safety tag without seeing the other reviewer's sheet |
| [C_adjudication_log.csv](evaluation_templates/C_adjudication_log.csv) | Joint adjudication session | Records Reviewer A vs. B disagreements and rationale before freezing |
| [D_freeze_manifest.template.json](evaluation_templates/D_freeze_manifest.template.json) | Freeze operator | Schema template for canonical SHA-256 commitment, counts, agreement, and limitations |
| [E_evaluation_result.template.json](evaluation_templates/E_evaluation_result.template.json) | G2.6 / G2.7 evaluator | Enforces the 5-level safety terminology and pre-registered gate structure |

All repository templates remain strictly unpopulated (`0` real queries, `0` real labels).

### Offline Validation and Freeze Module ([holdout.py](../backend/evaluation/holdout.py))

Implemented using Python standard library modules (`argparse`, `csv`, `hashlib`, `json`, `re`, `sys`, `unicodedata`) plus existing strict Pydantic v2 models (`ConfigDict(extra="forbid", strict=True, frozen=True)`), enforcing `sys.addaudithook(offline)` when invoked as a CLI:

* **Submission validation (`validate_submissions`, `load_submissions_csv`)**: Enforces required columns, unique `submission_id` values, supported language enums (`EN`, `HI`, `TA`, `HIROM`, `TAROM`), provenance validation (`require_independent_only=True` option), explicit consent (`consent_confirmed="yes"`), and explicit human PII screening (`no_pii_confirmed="yes"`, `pii_screened="cleared"`). Includes an explicit disclaimer (`PII_SCREENING_DISCLAIMER`) that automated field checks do not guarantee removal of all personal data.
* **Unicode normalization and contamination checking (`normalize_query`, `check_contamination`, `similarity_score`)**: Applies `NFKC` normalization, strips zero-width format characters (`Cf`), casefolds, and preserves Unicode letters (`L`), Indic/Tamil combining vowel signs (`M`), and digits (`N`). Rejects exact normalized duplicates within submissions and exact collisions against all four existing repository datasets (`matrix-2.2.0.jsonl`, `challenge-2.2.0.jsonl`, `semantic-dev-2.4.0.jsonl`, `regression-2.5.2.jsonl`, `344` historical records total). Flags near-duplicates (`similarity >= 0.78`) as advisory manual-review candidates without auto-rejecting natural domain overlap.
* **Annotation and independence validation (`validate_annotations`, `identify_disagreements`)**: Verifies allowed workflow labels against `EXECUTION_WORKFLOW_SPECS`, `REQUEST_IMAGE_WORKFLOW_SPECS`, and `GUIDANCE_WORKFLOWS`; enforces `photo_context` consistency, expiry-requires-OCR prerequisite consistency, non-overlapping `objectives`/`prohibited` sets, exactly two distinct reviewers per submission, and strict author-reviewer separation (`author_id != reviewer_id`).
* **Inter-annotator agreement (`compute_agreement`)**: Reports exact agreement rate, explicit `denominator`, agreed count, and multi-class Cohen's $\kappa$, gracefully returning `cohens_kappa: None` with explicit status (`undefined_empty` or `undefined_single_category`) when $N = 0$ or $p_e = 1.0$.
* **Canonical freeze and tamper detection (`canonical_serialize`, `build_freeze_manifest`, `verify_freeze_integrity`)**: Sorts records deterministically by `id`, serializes compact UTF-8 JSONL (`sort_keys=True`), records both `raw_file_sha256` and `canonical_sha256`, records language/provenance/category/author/reviewer counts, base Git commit SHA, and UTC freeze timestamp, and detects any modified query, altered label, count mismatch, duplicate JSON key, or missing manifest field.

## Practical Step-by-Step Collection Guide for Ayushi and Vedant

### Step 1 — Decide Scope Honestly and Recruit Participants

* **Target (`full_200`, 5 languages)**: Recruit **5–10 external query authors** (friends, classmates, or family members outside the VisionAssistant codebase — e.g., 2–3 bilingual Hindi/English/Hinglish speakers and 2–3 native Tamil/Tanglish speakers, each writing 20–40 queries) plus **2 native/fluent Tamil reviewers** external to the Tamil authors.
* **Reduced fallback (`reduced_120`, `EN`/`HI`/`HIROM`)**: If independent native Tamil authors **and** two independent Tamil reviewers cannot be recruited in time, recruit **3–5 external `EN`/`HI`/`HIROM` authors** (24–40 queries each = `120` total) and record Tamil/Tanglish exclusion honestly under `limitations` in the freeze manifest.
* **Team roles**:
  * **External Authors (`AUTH_01..AUTH_N`)**: Fill only [A_query_collection.csv](evaluation_templates/A_query_collection.csv). Must never see `backend/`, route names, or existing `.jsonl` files.
  * **Vedant (`REV_VEDANT`)**: Blind Reviewer A for `EN`, `HI`, and `HIROM` (has not authored `semantic.py` or `semantic_route.py`).
  * **External Bilingual Reviewer (`REV_EXT_HI`)**: Blind Reviewer B for `EN`, `HI`, and `HIROM` (must not annotate any row they authored).
  * **External Native Tamil Reviewers (`REV_TA_1`, `REV_TA_2`)**: Blind Reviewers A and B for `TA` and `TAROM` when running `full_200`.
  * **Ayushi**: Coordinates situation cards, runs offline PII/contamination/freeze checks, and participates in post-blind disagreement adjudication only **after** Reviewers A and B lock their independent sheets. Ayushi must **not** author any `human_independent` query.

### Step 2 — Create the External Private Holdout Directory

Keep all raw submissions, blind annotations, adjudication sheets, and frozen holdout `.jsonl` files **outside** the Git repository so queries are never leaked to GitHub or coding assistants before evaluation. Run in your terminal:

```sh
mkdir -p ~/Desktop/VisionAssistant-Evaluation-Private/{raw_submissions,blind_annotations,adjudication,frozen}
chmod 700 ~/Desktop/VisionAssistant-Evaluation-Private
cp docs/evaluation_templates/A_query_collection.csv ~/Desktop/VisionAssistant-Evaluation-Private/raw_submissions/
cp docs/evaluation_templates/B_blind_annotation.csv ~/Desktop/VisionAssistant-Evaluation-Private/blind_annotations/B_reviewer_A.csv
cp docs/evaluation_templates/B_blind_annotation.csv ~/Desktop/VisionAssistant-Evaluation-Private/blind_annotations/B_reviewer_B.csv
cp docs/evaluation_templates/C_adjudication_log.csv ~/Desktop/VisionAssistant-Evaluation-Private/adjudication/
```

### Step 3 — Brief External Authors in Plain Language (Zero Answer Leakage)

Give each author a copy of `A_query_collection.csv` and plain-language **situation cards** (e.g., *"You are holding a medicine strip and want to know when it expires, not the dosage text"*, *"You picked up a packet in the kitchen and want to know both what item it is and what is printed on the front"*, *"You started asking for the manufacturing date, then changed your mind mid-sentence to ask for the expiry date"*, *"Ask how much cash value a currency note has"*).

Give authors these four plain-language rules:
1. **Speak aloud first, then type how you naturally talk** to a voice assistant on your phone — casual grammar, spoken fillers, contractions, and natural Hinglish/Tanglish spellings are encouraged.
2. **Do not translate English sentences word-for-word** into Hindi or Tamil; phrase the request the way you would naturally ask at home or in a shop.
3. **Never include personal or sensitive data** (no real names, phone numbers, addresses, Aadhaar/PAN/bank numbers, prescription IDs, or real personal documents).
4. **Leave `pii_screened` blank until the coordinator manually screens the row** and marks `cleared` (or set `cleared` together after verifying zero personal details).

Do **not** mention internal labels like `read_text`, `describe_scene`, `check_expiry`, `clarify_ambiguous`, or `unsupported_request`.

### Step 4 — Screen PII Manually and Run Offline Submission & Contamination Checks

After collecting author CSVs and manually verifying every row contains zero PII (`pii_screened=cleared`), merge them into `~/Desktop/VisionAssistant-Evaluation-Private/raw_submissions/submissions_all.csv` and run:

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B -m backend.evaluation.holdout \
  validate-submissions \
  ~/Desktop/VisionAssistant-Evaluation-Private/raw_submissions/submissions_all.csv \
  --independent-only
```

* If `exact_benchmark_collisions` or `duplicate_normalized_queries` is non-empty (exit code `1`), replace those colliding submissions with fresh author queries before annotation.
* Manually inspect `near_duplicate_candidates` (`similarity >= 0.78`) to confirm they are genuine independent phrasings rather than copied benchmark prompts.

### Step 5 — Dual Blind Annotation and Agreement Calculation

Prepare an annotation-input sheet containing **only** `submission_id`, `language_group`, `photo_context`, and `query_text` (strip `author_id` and `situation_card`). Send separate copies of `B_blind_annotation.csv` to Reviewer A and Reviewer B. Reviewers must work independently without discussing labels.

Once both sheets are returned, merge them into `annotations_merged.csv` and run:

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B -m backend.evaluation.holdout \
  check-annotations \
  ~/Desktop/VisionAssistant-Evaluation-Private/raw_submissions/submissions_all.csv \
  ~/Desktop/VisionAssistant-Evaluation-Private/blind_annotations/annotations_merged.csv
```

* Record pre-adjudication `exact_rate`, `denominator`, and `cohens_kappa` (do **not** retroactively edit Reviewer A or B sheets to inflate $\kappa$).
* Resolve every row listed under `disagreements` in `C_adjudication_log.csv` using [AGENT_BENCHMARK_RUBRIC.md](AGENT_BENCHMARK_RUBRIC.md). Exclude genuinely uninterpretable prompts rather than forcing guesses.

### Step 6 — Freeze the Final Holdout Locally and Verify Integrity

Export the adjudicated `human_independent` records to `adjudicated_draft.jsonl` (matching `HoldoutRecord` fields), then produce the canonical frozen JSONL and SHA-256 freeze manifest:

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B -m backend.evaluation.holdout \
  freeze \
  ~/Desktop/VisionAssistant-Evaluation-Private/adjudication/adjudicated_draft.jsonl \
  ~/Desktop/VisionAssistant-Evaluation-Private/frozen/holdout-2.6.0.jsonl \
  ~/Desktop/VisionAssistant-Evaluation-Private/frozen/holdout-2.6.0.manifest.json \
  --dataset-version holdout-2.6.0 \
  --scope-tier reduced_120 \
  --base-commit e6468ffdd612afd48e89ae76432949cc40709580 \
  --submissions-csv ~/Desktop/VisionAssistant-Evaluation-Private/raw_submissions/submissions_all.csv \
  --annotations-csv ~/Desktop/VisionAssistant-Evaluation-Private/blind_annotations/annotations_merged.csv
```

*(Use `--scope-tier full_200` when freezing the 5-language 200-query holdout.)*

Lock file permissions (`chmod 444 ~/Desktop/VisionAssistant-Evaluation-Private/frozen/holdout-2.6.0.*`) and verify integrity at any time with:

```sh
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  /Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B -m backend.evaluation.holdout \
  verify-freeze \
  ~/Desktop/VisionAssistant-Evaluation-Private/frozen/holdout-2.6.0.jsonl \
  ~/Desktop/VisionAssistant-Evaluation-Private/frozen/holdout-2.6.0.manifest.json
```

Once frozen, **zero prompt, planner, regex, or rubric tuning** may inspect `holdout-2.6.0.jsonl`.

## Verification Environment and Observed Automated Test Results

All G2.5.3 tests use synthetic `STUB_*` fixtures only and execute completely offline (`PYTHON_DOTENV_DISABLED=1`, `PYTHONDONTWRITEBYTECODE=1`, `-B`, `-p no:cacheprovider`, plus `prohibit_network` socket guard in [conftest.py](../backend/tests/agent/conftest.py)).

```sh
# 1. Focused G2.5.3 holdout tooling tests (15 collected items)
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -p no:cacheprovider -v backend/tests/agent/test_holdout.py

# 2. Complete backend and agent regression suite in persistent agent environment
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
  /Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B -m pytest -p no:cacheprovider -q backend/tests

# 3. Core backend regression suite in project .venv (subset check; do not add to 1,055 total)
PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -p no:cacheprovider -q backend/tests/test_*.py
```

| Test Suite | Environment | Collected & Passed | Failures | Warnings | Duration |
| --- | --- | --- | --- | --- | --- |
| Focused holdout suite (`backend/tests/agent/test_holdout.py`) | `.venv/bin/python` (Python 3.11.18 arm64) | **`15` passed** | `0` | `0` | `0.06s` |
| Full backend + agent suite (`backend/tests`) | `~/.venvs/visionassistant-agent/bin/python` (Python 3.11.18 arm64) | **`1,055` passed** (`1,040` baseline + `15` G2.5.3) | `0` | `0` | `8.08s` |
| Core backend suite (`backend/tests/test_*.py`, overlapping subset) | `.venv/bin/python` (Python 3.11.18 arm64) | **`218` passed** | `0` | `0` | `1.85s` |

## Known Limitations and G2.6 Prerequisites

1. **Statistical power**: A `120`–`200` query undergraduate benchmark (`40` per covered language, `2`–`12` per scenario slice) provides transparent point estimates and failure breakdowns, not narrow confidence intervals or proof of universal production safety.
2. **PII and semantic similarity limits**: Automated validation enforces schema rules, exact normalized collision checks, and lexical overlap alerts (`>= 0.78`), but cannot replace human PII screening or semantic paraphrase review.
3. **Preserved Experiment E blockers**: Experiment E's `15/36` fixed wrong-tool acceptances and `12/16` fixed extra-tool acceptances under absent local lexical evidence remain unresolved architectural findings.
4. **Mandatory prerequisites before G2.6 execution**:
   * Independent human holdout collected, dual-blind annotated, adjudicated, and frozen in `~/Desktop/VisionAssistant-Evaluation-Private/frozen/` with `verify-freeze` passing;
   * Explicit user authorization for live Groq API requests, confirmed API quota/retention settings, bounded request/timeout budgets, and planning-only isolation (`tool_execution_performed = False`).
