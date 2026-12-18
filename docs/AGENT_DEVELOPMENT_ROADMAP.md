# Agent development roadmap

## Approved phases

**B1–B6 are committed through `2f64d67`. B7–B8 are planned.** The B3 implementation checkpoint on `feat/ai-agent-development` is `5e4aa91`. The following commit, `a01bdb5`, added the original illustrations. Use the [corrected B3 architecture figures](AGENT_ARCHITECTURE.md#architecture-figures) for the current phase assignments. The diagram shows request flow. The tables below give development order.

Ayushi owns the backend, ML services, agent, benchmarks and deployment. Vedant owns camera capture, voice interaction, accessibility and PWA integration. Both review the API and end-to-end results. The agent and cloud planning default to disabled. Currency recognition remains disabled and has no registered agent tool. The other capabilities can proceed independently of A2.3 training.

### Completed milestones

| Phase | Delivered work | Evidence |
| --- | --- | --- |
| B1 — Architecture planning and repository audit | Reviewed branches, existing contracts, frameworks, providers and safety. Selected one LangGraph root, deterministic ML tools, optional Gemini evaluation and local fallback. Proposed four agent documents. | Read-only audit and 218-test baseline on the approved core backend at `f7aa3619cd3b17f72508db0124e1bb62f9740a8f`. [Architecture decisions](AGENT_ARCHITECTURE.md) |
| B2 — Agent foundation and safe planning | Isolated dependency resolution, optional requirements, four documents, strict schemas, configuration, local and fake planners, optional Gemini and agent tests. [Implemented package](AGENT_ARCHITECTURE.md#implemented-package) | `a159380` passed 312 tests including the LangGraph compatibility check. Planning executed no ML tools and made no live LLM calls. |
| B3 — ML tool adapters and bounded execution | Registry, typed evidence, image ownership, shared expiry helper, OCR and YOLO adapters, deadlines and bounded workers. No new dependencies. | `5e4aa91` passed 401 tests including 89 new cases. One prepared image per execution and one OCR inference for expiry. [Real-service checks and cold-start limitation](AGENT_TOOL_EXECUTION.md#real-service-verification-and-measurements) |

### B4 — LangGraph orchestration and deterministic multilingual response composition

At `6c497fc` the [internal graph and response composer](AGENT_ORCHESTRATION.md) connect B2 planning and B3 execution. The final review passed 470 tests including 69 B4 cases. Two offline runs passed nine cases each. Native-speaker review is still required for English, Hindi and Tamil templates and speech segments.

**B4 acceptance criteria retained for review**

Review B2–B3 and connect the planner and executor in `agent/graph.py`. Extend planning and policy checks. Reuse existing normalization and localization in `agent/responses.py` for deterministic templates, clarification and recapture guidance. Test one root, explicit nodes, disabled tracing, bounded termination, a shared turn deadline, cancellation, partial results and preserved worker leases. Use English, Hindi and Tamil fixtures and native-speaker review to verify evidence, explicit language preference, independent OCR profiles, source scripts and speech segments.

### B5 — Conversational context and session management

The [B5 session layer](AGENT_SESSION_CONTEXT.md) uses `sessions.py`, `images.py` and `followups.py`. One active turn per session, owner identity, revisions, memory limits, expiration and a bounded retry window protect the current observation. The initial B5 suite passed 520 tests including 50 new cases covering follow-ups, clarification, ambiguous targets, replacement images, session isolation, fake-clock cleanup and rejection of stale writes. The focused final review added 46 cases, bringing the total to 566 passing tests. Five offline workflows verified reuse and invalidation before and after the corrections.

### B6 — Public agent API integration

Work started at B5 commit `f5aa4a2` on a clean branch verified against live origin. The [B6 public API](AGENT_API_CONTRACT.md#b6-public-agent-endpoints) connects the existing graph and store through six opt-in FastAPI routes. Tests cover anonymous authentication, bounded multipart uploads and preprocessing, partial responses, revisions, retry conflicts, capabilities, CORS, localized errors, privacy, cancellation and shutdown. The baseline passed 566 tests in 7.60 seconds. The initial implementation suite passed **617 tests in 8.45 seconds**, including 51 B6 cases. [Ten offline HTTP workflows](AGENT_API_EXAMPLES.md#offline-http-verification) verified local recognition, reuse and denial paths.

The focused B6 review reproduced the 617-test baseline. New regression cases covered strict headers and multipart fields, interrupted upload cleanup, query rejection before redirects, independent capability checks, expiry text privacy, deadline races and shutdown. Additional tests exercised concurrent admission, cancellation, deletion and retry recovery. All **642 tests passed in 9.04 seconds**, including the original 617 and 25 new cases. The [review rerun](AGENT_API_EXAMPLES.md#b6-final-review-rerun) passed all ten offline workflows with no outbound attempts. Both environments passed dependency checks. The protected inventory of 14,534 files and six historical figures remained unchanged.

The [handover](AGENT_FRONTEND_INTEGRATION.md) is ready for joint review. The local frontend tracking snapshot `977df8d` includes camera and voice modules and an unregistered service worker placeholder. Reconfirm the approved frontend tip and contract with Vedant before B7. No client changes or joint device results are claimed.

### G1 — Optional provider evaluation

The controlled Gemini request returned HTTP 403. The project owner reported a suspended Google project. The Gemini implementation remains intact. [G1.2 and G1.3](AGENT_GROQ.md) add the optional internal Groq planner and 62 offline tests. The first 704-test run preserved the 642-test baseline and 21 Gemini cases. The pre-commit review added 19 regression cases. All 723 tests passed with zero outbound attempts. G1.4 reached Groq but returned HTTP 400 without a plan. G1.4.1 added opt-in offline diagnostics. Basic generation and a minimal strict object succeeded. Full plans failed with `json_validate_failed` in G1.4.2C and G1.4.3 A. Experiment B produced one validated OCR plan through a simplified route. [G1.5](AGENT_GROQ.md) integrates that catalogue with local conversion. The review reproduced 898 passing tests and added 22 regression cases for a total of 920 passing offline tests. The 77-case experimental replay passed separately. Sessions and public analysis remain local. The B7 and B8 phase assignments are unchanged.

### G2 — Semantic planning research

G2.1 selected [Option C](AGENT_SEMANTIC_PLANNING.md) for further evaluation. G2.2 provides the [offline benchmark and review log](AGENT_INTELLIGENCE_EVALUATION.md) against G1.5 at `eb0d53a`. The original 200 cases and 48 development challenges are separate. The fixed set was disclosed before scoring. No runtime policy changed.

[G2.3 offline Experiment C](AGENT_EXPERIMENT_C.md) evaluated a separate hybrid prototype. Development executable acceptance rose from 35/68 to 55/68. Fixed acceptance fell from 3/36 to 2/36. Challenge excess operations fell from 6/48 to 0/48, but three incomplete fixed proposals were accepted. Revision and independent evaluation are needed before integration.
[G2.4 offline Experiment D](AGENT_EXPERIMENT_D.md) compared structured objectives and independent local constraints. With intended inputs, fixed executable acceptance rose from 2/36 to 6/36 while exact workflows fell from 26/60 to 25/60. The label-free control achieved 21/60. Two of 24 two-direction fixed omission probes still passed. Production safety is unresolved. Consider a controlled live evaluation only after separate review and authorization.
[G2.5.2 offline Experiment E](AGENT_EXPERIMENT_E.md) evaluated a closed single-enum hosted route with an asymmetric safety and multi-clause confirmation gate alongside a [benchmark rubric](AGENT_BENCHMARK_RUBRIC.md). Two-direction omission acceptance fell to 0/24 fixed, 0/40 development and 0/24 regression, with 0/48 challenge excesses and 0 unauthorized or currency plans. However, absent local lexical evidence allowed 15/36 fixed wrong-tool and 12/16 fixed extra-tool probes to pass, leaving Experiment E **not production-ready**. Live hosted performance and genuinely unseen evaluation remain unmeasured. After macOS `/tmp` cleanup damaged `/private/tmp/vision-b2-env`, a persistent Python 3.11.18 arm64 agent environment was recovered at `~/.venvs/visionassistant-agent` (`pip check` clean; 39 unpinned transitive packages constrained to `.venv` versions). Full offline regression passed **1,040 tests in 11.04s** (1,012 baseline + 28 Experiment E cases, 0 warnings), and `.venv` separately passed all **218 core backend tests in 1.76s**.

[G2.5.3 independent holdout preparation](AGENT_HOLDOUT_PROTOCOL.md) updated the [benchmark rubric](AGENT_BENCHMARK_RUBRIC.md), added blank author/reviewer/adjudication/freeze/result [evaluation templates](evaluation_templates/README.md), and implemented offline submission, contamination, blind-agreement ($\kappa$) and SHA-256 freeze-integrity tooling in `backend/evaluation/holdout.py` without generating synthetic holdout queries or altering Experiment E. Full offline regression in `~/.venvs/visionassistant-agent` passed **1,055 tests in 8.08s** (1,040 baseline + 15 G2.5.3 tooling cases, 0 warnings), and `.venv` separately passed all **218 core backend tests in 1.85s**.

Future steps require external human holdout collection and local SHA-256 freeze under the G2.5.3 protocol before any separately authorized hosted pilot (G2.6) and comparison (G2.7). All Experiment E production-readiness blockers and human review gates remain in force. These research phases leave B7 and B8 intact.

### Engineering Readiness — Phase E1 and E2 (Complete)

[Phase E1 (`E1.1`–`E1.7`)](AGENT_ENGINEERING_E1.md) completed **ENG-1** (configurable `MODEL_WARMUP` off-event-loop YOLO + default OCR startup warm-up, passive `GET /health/ready` and `detector_warmed` capability reporting, and lifespan-owned `WorkerPool` shutdown/lease retirement) and **ENG-4** (bounded LRU multi-profile OCR cache with `MAX_CACHED_READERS=4` / `MAX_LIVE_READERS=6` and post-`End()` capacity release, plus process-wide `NATIVE_ADMISSION` cross-route limits of `2` OCR / `1` legacy OCR and `1` detection with a bounded `50 ms` / `<= 4`-waiter legacy grace window) within single-process scope. Full offline regression passed **1,097 backend and agent tests in 8.58s** (`1,055` baseline + `42` new E1 tests, `0` warnings) and `.venv` separately passed **247 overlapping core tests in 2.22s**. Real offline HTTP acceptance (`MODEL_WARMUP=true`, `AGENT_ENABLED=true`) measured `7,604.36 ms` startup, `48.40 ms` HTTP (`39.06 ms` turn) first agent detection, `567.22 MiB` peak RSS, `0` timeouts/overloads/network attempts, and clean worker drain.

[Phase E2 (`E2.1`–`E2.6`)](AGENT_ENGINEERING_E2.md) delivered platform-specific dependency reproducibility (`backend/constraints-macos-arm64-py311.txt`, `78` verified pins distinguishing core runtime, agent runtime, and dev/test while excluding `pi-heif`), a fail-fast `AGENT_ENABLED=true` startup dependency guard (`backend/app/agent/dependencies.py`) that aborts cleanly before model warm-up with zero path leaks, multilingual accessibility and RFC 9110 `Accept-Language` localization fixes (removing disabled-currency advertising from spoken options across EN/HI/TA, improving overload/missing-image/upload error copy while preserving verbatim OCR segments), and single-pass image validation/preprocessing (`validate_and_load_image` + `preprocess_image(..., decoded=...)`, cutting image pipeline latency by `12.2%–34.9%` with exact quality parity). Full offline regression passed **1,155 backend and agent tests in 16.01s** (`1,097` baseline + `58` new E2 tests, `0` warnings) and `.venv` separately passed **292 overlapping core tests in 4.69s** (`pip check` clean in both environments). Currency recognition, hosted HTTP planning, G2.5.3 external human holdout collection, G2.6 hosted evaluation, and joint B7 device integration remain deferred or pending.

### Planned phases and acceptance criteria

| Phase | Scope and dependencies | Current status & remaining evidence |
| --- | --- | --- |
| B7 — Frontend agent integration | Connect Vedant's client adapter to the tested B6/E2 contract on a reviewed integration branch. Cover camera and image selection, voice and typed requests, speech, clarification, retakes and PWA behavior. | **Backend readiness PASS** ([B7 Handover](B7_FRONTEND_INTEGRATION_HANDOVER.md); isolated live Node check passed `5/5` legacy workflows against `origin/feat/frontend-development@faf38a4`; `Accept-Language` added to CORS). **Pending Vedant:** frontend `/api/v1/agent/*` adapter, `/health/ready` probe, port alignment (`8000` vs `8001`), and joint device/accessibility tests. |
| B8 — Final testing, reliability and deployment readiness | Consolidate safety policy, tests and documentation across B2–B7. Run the benchmark suite, verify deployment configuration and complete the academic record. | **Backend real-model acceptance CONDITIONAL PASS** (`1,164` automated tests, `38/38` real-model B8 checks, `0` network attempts, security & hash verification, [B8 Report](B8_BACKEND_ACCEPTANCE_REPORT.md), [Local Deployment Guide](DEPLOYMENT_LOCAL.md), [Project Technical Report](PROJECT_TECHNICAL_REPORT.md)). **Pending:** joint B7/B8 device/screen-reader testing, team approval, and deferred currency/G2 tracks. |

B6 defines the public interface. Internet exposure still requires the safety, reliability and deployment checks below. Earlier phases enforce their own controls as they are introduced.

## Previous roadmap mapping

The former twelve-phase plan is retained here for traceability. Complexity estimates describe the original work packages.

| Previous phase and estimate | Revised phase | Requirements carried forward |
| --- | --- | --- |
| B1 audit, B2 planning (medium), B3 execution | B1–B3 respectively | Preserve the completed milestones, branch and dependency decisions, tests and measured limitations below. |
| B4 orchestration (high) | B4 | Keep the allowlist, explicit graph transitions, shared deadlines, cancellation and evidence checks. |
| B5 sessions (high) | B5 | Preserve ownership, revisions, bounded context, expiry, idempotency and cleanup. |
| B6 multilingual responses (medium–high) | B4 | Compose text and speech from verified evidence. B5 carries language preferences across turns. B7 verifies playback. |
| B7 quality and clarification (medium) | B4–B8 | B4 requests clarification for missing or poor images and avoids linking text to objects without evidence. B5 invalidates stale observations. B6 returns guidance. B7 handles recapture. B8 measures false recapture rates. |
| B8 safety and reliability (high) | B2–B7 controls, B8 verification | Preserve injection defenses, evidence validation, timeouts, isolation, admission limits, cleanup, worker measurements and accessibility review. |
| B9 API and client integration (high) | B6 and B7 | B6 owns the server contract and regression tests. B7 owns the client adapter and joint accessibility tests. |
| B10 validated currency (high, independently blocked) | B8 disabled-path checks and separate release decision | Retain the conditional tool, policy, validation and rejection requirements below. No phase authorizes enablement. |
| B11 benchmarks (high) | B8 | Keep the benchmark runner, expanded tests, resource measurements and reproducibility requirements. |
| B12 deployment and academic records (high) | B8 | Keep deployment configuration, release checks, experimental evidence, limitations, rollback and team approval. |

### B8 verification and release requirements

- Exercise the [safety and privacy controls](AGENT_SAFETY_DESIGN.md) across all integrated paths. Test untrusted OCR, fabricated evidence, stale images, timeouts, isolation, resource cleanup, concurrent admission and accessibility on target devices.
- Measure task success and language quality on independent photographs, cold and warm latency, memory, concurrency and cost. Record sample counts, environment and methods. Require no regressions against the baseline, justify resource limits and keep paid calls out of CI. Distinguish local fixtures and proposed budgets from independent deployment evidence.
- Verify startup readiness, worker health and recovery from stuck inference, shutdown and restart in a fresh environment. Measure the cost of process isolation if hard cancellation is required. Test global limits across processes and cleanup after cancellation.
- Verify HTTPS, authentication, rate limits, secret management, cleanup and rollback. Preserve the results and limitations for the academic report and obtain team approval before deployment.

**Currency release remains conditional.** B8 must test that currency stays disabled. The former B10 enablement cannot safely be scheduled within B1–B8. A separate decision requires documented dataset rights and coverage, independent validation and calibration, an approved model release and explicit runtime authorization. If approved later, implement the validated tool and policy tests, restrict loading to the approved release, retain a null denomination on rejection and include currency in benchmarks. Other capabilities can complete B8 while currency remains unavailable.

## B2 dependency and preservation evidence

Before branch creation, the currency working tree was clean at `a05c6ce7a81bbb97e4315014381ae521bff43c6f`. The approved core branch and live remote matched the base commit, and no local or advertised remote agent branch existed. The new branch was created directly at the approved core commit.

An external temporary audit inventory recorded SHA-256, size and modification time for 14,531 ignored files under `ml/datasets` and `ml/models`. Every protected file matched after switching branches and at final verification. The protected file set also matched. The currency branch reference is preserved. Private inventory records remain outside the repository.

The original project environment was frozen into the temporary audit directory and constrained during clean-environment resolution. The optional requirements file pins LangGraph 1.3.3, existing Pydantic 2.14.4, shared runtime boundaries and all 22 additional resolved packages. No existing shared dependency needed an upgrade. Full LangChain and a Gemini SDK were unnecessary. The project `.venv` retains its prior package set.

A fresh Python 3.11 arm64 temporary environment installed and exercised the resolved packages. This includes the existing Torch, torchvision, OCR and YOLO dependencies. Tests do not establish real-model accuracy or provider service availability.

## B2 test record

The core branch baseline passed 218 backend tests. The complete isolated-environment B2 run passed 312 tests, comprising 218 existing backend tests and 94 new agent tests. The original project environment separately passed all 218 existing tests. Both environments passed `pip check`. Tracked and untracked files passed whitespace checks. The optional requirements file matched the isolated installed environment in an offline dry run. Tests use a fake provider, HTTPX MockTransport and a socket/DNS prohibition fixture. No live hosted API call was made. The LangGraph smoke test uses typed state, deterministic nodes, a conditional edge and successful termination for both branches.

Reproduction in an approved isolated environment uses:

```sh
python -m pip install -r backend/requirements-agent.txt
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q backend/tests
python -m pip check
git diff --check
```

The first B2 run exposed a test-only assumption about FastAPI route-list entries. The test now checks the public OpenAPI paths. Later tests cover provider injection and currency image-request rejection. No existing source behavior was altered to accommodate the agent tests.

## Outstanding validation

Representative English, Hindi and Tamil quality, latency distributions, quota and retention controls still require evaluation. Hosted model identifiers default to unset. One experimental Groq OCR success does not establish production reliability. A successful Gemini response remains unverified.

The B1 frontend snapshot is historical. B3 verified image ownership within one request. B5 verifies cross-turn ownership and evidence lifetime internally. B6 provides capability discovery. Device accessibility remains open.

B2 was committed as `a15938001c6f913ebf7ed7cfcd367949dc4f325a`. B3 started from that clean checkpoint and was committed as `5e4aa91d609e7b1f842ad2746664cd31e65caada`. B3 involved no branch switch, merge, rebase, currency change or frontend change.

## B3 development and verification record — 14 December 2026

Ayushi's backend/ML/agent work now includes the explicit local tool registry, service adapters, shared expiry helper, dependency execution, sanitized typed evidence, image ownership, bounded worker admission and test/smoke methodology. This records implementation evidence for the academic report; it does not claim independent user validation. Vedant's frontend scope remains unchanged.

The pre-implementation baseline passed 312 tests. Final verification passed **401 tests: 218 existing backend, 94 B2 and 89 B3**. The original `.venv` separately passed the 218 existing backend tests. Both environments passed `pip check`. Existing and new files passed whitespace checks. No dependencies were added or changed, and the original environment's package freeze matched its pre-work snapshot.

Before and after B3, all 14,531 protected ignored dataset/model files matched the B2 SHA-256, size and modification-time inventory. The B3 inventory also includes three tracked `.gitkeep` placeholders, for 14,534 total files. No protected files were added, removed or changed during B3. The currency branch remains `a05c6ce7a81bbb97e4315014381ae521bff43c6f`. Runtime agent/cloud/currency defaults remain disabled.

Real verification initially passed 14 OCR/expiry runs, then returned a safe timeout on the first cold YOLO call. A separate run measured explicit standalone YOLO startup at 14,179.24 ms and passed all 20 bounded warm-service runs across ten cases. No network attempts occurred in that completed smoke run. These are local development measurements, not an independent accuracy or latency benchmark. [Reproduction, exact timings, architecture and limitations](AGENT_TOOL_EXECUTION.md)

The B3 checkpoint provides the internal executor. B4 now runs single turns internally with cloud planning off by default. Startup readiness, native cancellation and worker health, production authentication and deployment evaluation remain open. B6 bounds uploads and keeps the executor behind session checks.
