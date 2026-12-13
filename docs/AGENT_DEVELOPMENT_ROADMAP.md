# Agent development roadmap

## Phase boundaries

B1 approved a LangGraph root orchestrator, deterministic ML tools, optional Gemini evaluation and local fallback. B2 implements the planning foundation on `feat/ai-agent-development`, based on `f7aa3619cd3b17f72508db0124e1bb62f9740a8f`. This work has no dependency on A2.3 training. Currency integration remains conditional on independent validation.

Ayushi owns backend implementation and verification. Vedant owns frontend camera, voice, accessibility and PWA integration. Both review the eventual API and end-to-end tests. Complexity estimates below are qualitative engineering estimates.

| Phase | Objective and expected files | Dependencies and implementation tasks | Acceptance and tests | Complexity |
| --- | --- | --- | --- | --- |
| B1 | Architecture audit and proposed four agent documents | Inspect branches, existing contracts, frameworks, providers and safety | Read-only report and verified baseline | Completed |
| B2 | Planning foundation in `agent/config.py`, `schemas.py`, `planner.py`, `providers/`, `tests/agent/`, optional requirements and four docs | Approved core branch, isolated dependency resolution, strict plans, fake and local planners, optional Gemini, graph smoke test | Validated proposals, zero ML execution or live LLM calls, cloud off by default, preserved backend tests | Medium |
| B3 | Existing ML service adapters in `agent/tools/registry.py`, `vision.py`, focused shared expiry helper | B2 approval. Define typed tool envelopes, metadata, preconditions, availability, error mapping and OCR reuse | One shared prepared image, one OCR inference for reading plus expiry, old expiry behavior equivalent, currency model never loaded | Medium–high |
| B4 | Root orchestration in `agent/graph.py` and planner/policy extensions | B2–B3. Explicit graph nodes, dependency execution, authorization and budgets | Single and multi-tool tasks, invalid plans blocked, repeated inference prevented, predictable partial/fallback results | High |
| B5 | `agent/sessions.py`, `images.py`, state schemas | B4. Capabilities, ownership, revisions, bounded history, image references, TTL and idempotency | Follow-ups and replacement images work, session isolation and fake-clock cleanup pass, concurrent stale writes fail | High |
| B6 | `agent/responses.py`, multilingual templates and tests | B4–B5. Existing normalization/localization, source scripts and speech segments | English/Hindi/Tamil fixtures, explicit preference, independent OCR profile and native-speaker review | Medium–high |
| B7 | Quality policy and clarification graph transitions | B3–B6. Recapture, ambiguous targets, image replacement and stale observations | Actionable missing/poor-image responses, retakes invalidate prior work, no unsupported text/object association | Medium |
| B8 | Safety policy, reliability tests and safety documentation | Controls begin in B2. Consolidate evidence checks, injection handling, timeouts, isolation and admission limits | Safety fixtures pass, privacy tests pass, resource cleanup and worker limits measured, accessibility review | High |
| B9 | `agent/api.py`, route registration, API tests and Vedant-owned client adapter | B5–B8 and reviewed frontend tip. Multipart contract, session capability, errors, cancellation and speech integration | Existing API regressions pass, new contract passes, joint camera/voice/keyboard/screen-reader checks | High |
| B10 | Validated currency tool and policy tests | Independent dataset rights, coverage, validation/calibration and approved model release plus runtime enablement | Disabled path remains tested, enabled path uses only approved release, rejection behavior preserved | High, independently blocked |
| B11 | Agent benchmark runner and expanded tests | B2–B9. Include B10 when ready. Measure task success, language quality, latency, memory, concurrency and cost | Reproducible sample counts and environment, no regressions, no paid calls in CI, justified resource limits | High |
| B12 | Deployment configuration and academic records | B8–B11. HTTPS, authentication, rate limits, secret management, cleanup and rollback | Fresh environment, restart/shutdown tests, evidence and limitations, team approval | High |

B11 and B12 can deliver the other agent capabilities while currency remains unavailable. B2 does not expose an HTTP endpoint, create memory stores, execute tools or provide a production graph.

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

Provider English/Hindi/Tamil quality, exact account quota, latency, paid access and configured retention remain unmeasured. The model identifier is configurable and defaults to unset. Official documentation supports the optional example model and structured REST interface, but no live endpoint was called.

Future frontend work must inspect the newer frontend branch. Session isolation, image lifecycle, API capabilities, native worker timeout behavior and assistive-device accessibility belong to their designated phases. Preserve the distinctions between proposed budgets, developer fixtures and independent deployment evidence in the academic report.

B2 requires review before committing. B3 starts only after separate approval.
