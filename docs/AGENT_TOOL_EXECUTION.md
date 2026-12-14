# Phase B3 — ML tool adapters and bounded execution

This record covers the 14 December 2026 B3 verification on macOS arm64 with Python 3.11.18. Work started from the clean B2 checkpoint `a15938001c6f913ebf7ed7cfcd367949dc4f325a` on `feat/ai-agent-development`. The B3 implementation was committed as `5e4aa91d609e7b1f842ad2746664cd31e65caada`. Ayushi owns the backend, ML service integration, agent execution design and verification. Vedant's frontend implementation was unchanged.

Use the [corrected B3 checkpoint figures](AGENT_ARCHITECTURE.md#architecture-figures) for the report. The original figures preserved at `a01bdb5` show the earlier phase assignments. The results below are the B3 development record.

## Implementation and scope

The execution engine consumes B2 `AgentPlan` objects and a trusted request-scoped image. It does not call an LLM, build a production LangGraph, create sessions, expose an HTTP endpoint or generate final assistant responses. Existing `/api/v1/analyze` behavior remains intact. Agent, cloud planning, privacy approval and currency remain disabled by default.

| File | Responsibility |
| --- | --- |
| `backend/app/agent/tools/registry.py` | Immutable, explicit registry, separate validated arguments, required inputs, languages, availability, handlers, budgets and result contracts |
| `backend/app/agent/tools/vision.py` | Existing OCR/YOLO/expiry service adapters, resource checks, evidence validation and sanitized failures |
| `backend/app/agent/execution_models.py` | Typed observations, step/dependency outcomes, aggregate results and bounded configuration |
| `backend/app/agent/executor.py` | Boundary validation, preflight, sequential dependency execution, partial outcomes and deadlines |
| `backend/app/agent/image_context.py` | Single-use image ownership and worker leases |
| `backend/app/agent/workers.py` | Shared process-wide native worker admission, asynchronous waiting and late-result abandonment |
| `backend/app/agent/schemas.py` | Additive bounded `read_text_and_describe_scene` goal; original constraints preserved |
| `backend/app/services/expiry.py` | Shared recognized-text helper; original image entry point retains existing behavior |
| `backend/tests/agent/test_execution.py` | 89 deterministic B3 cases, with native model loading/inference mocked |
| `backend/smoke_agent_tools.py` | Opt-in local real-service verification and performance record |

The package marker files and the four existing architecture/API/safety/roadmap documents are also updated. No dependency, frontend, dataset, model-weight, currency training or currency review file is changed.

## Registry and adapters

| Identifier | Input | Output | Deadline | Native inference cost |
| --- | --- | --- | --- | --- |
| `read_text` | Current prepared image; optional en/hi/ta profile | Existing `OCRResult`, actual confidence, warnings, image quality | 6 seconds | 1 |
| `detect_objects` | Current prepared image | Existing `DetectionResult`, actual scores/boxes/coarse positions, quality | 5 seconds | 1 |
| `check_expiry` | Current image and typed preceding OCR result from this execution | Existing `ExpiryResult`, null overall confidence, warnings, quality | 1 second | 0 |

Registered availability means policy permits the tool. Installed weights/language resources are checked inside its worker before inference and service exceptions remain handled. No download fallback is added. Existing model locks, lazy initialization, CPU execution, confidence thresholds, OCR profiles and date rules remain the service implementations' responsibility.

The registry exposes no currency or standalone quality execution handler. Existing image quality accompanies every completed observation. Pass `EXECUTABLE_TOOLS` to planning so only implemented tools are advertised. B2 schemas retain future identifiers, and execution independently rejects them even if a provider or caller proposes them.

For expiry, both `analyze(image, ...)` and `analyze_recognized(image, recognized, ...)` use the same private result-building helper. Equivalence tests compare everything except elapsed time across confirmed, ambiguous, unreadable, manufacturing-only and empty text. The shared helper is internal trusted Python API; image dimensions alone do not prove provenance. The executor establishes provenance by accepting no external dependency results and using only its own preceding OCR observation.

An expiry-only user request still requires two plan steps: reading and date resolution. Reading plus expiry also runs OCR once. Reading plus detection uses the new closed goal and two independent steps. Existing deterministic multi-intent conflict clarification is preserved; fake-provider fixtures demonstrate the explicitly combined proposal without broadening routing behavior.

## Execution and ownership

1. Validate configuration and claim the supplied image context once.
2. Check the disabled-by-default agent gate and reconstruct the strict plan, including all dependency constraints and the four-step limit.
3. Check every required tool, validate all tool-specific arguments and enforce at most two native inferences before starting work.
4. Resolve preceding dependencies from this invocation's private results. There is no string interpolation, lookup of previous requests or provider-supplied evidence.
5. Acquire a process-wide worker slot without waiting. Acquire an image lease, submit the registered handler and await its future through a shield with the shorter of the tool and remaining overall deadline.
6. Validate service evidence and produce an ordered typed step result. Failed prerequisites stop dependent steps; independent steps may still complete within budget and available capacity.
7. Close the context when execution returns. Actual buffer disposal waits for outstanding native leases to finish.

The default pool has two workers across ordinary engine instances and no unbounded submission queue. A full pool immediately returns `execution_busy`; the engine does not retry. Trusted test/lifecycle injection can supply a pool, but application code must reuse one bounded pool rather than instantiate one for every request. The bound is per process, not a distributed deployment limit.

The total execution limit is 15 seconds. Trusted `ExecutionLimits` can lower limits. An absolute monotonic deadline can only shorten the execution budget. B4 carries one turn deadline across planning, execution and deterministic multilingual response composition. Preprocessing happens before execution at trusted ingress and is excluded from the B3 execution timings. B6 runs the synchronous preparation factory off the event loop under bounded admission.

Cancelling an await cannot terminate Tesseract, Torch or another synchronous call. The underlying future remains live, the image lease remains valid and the worker slot remains occupied. The returned observation is null for that cancelled/timed-out step, and late native results are discarded. B3 does not forcibly stop a hung worker or guarantee shutdown time. Cancelled execution returns a structured result rather than propagating `CancelledError` once handled; B4 respects that terminal outcome.

Image ownership transfers to `TrustedImageContext`; the trusted caller must not mutate, close or wrap the same buffers elsewhere after transfer. Contexts have no persistent storage, filesystem selector, URL or session lookup. The original upload stream remains caller-owned. Preparation reuses existing validation/EXIF/RGB/resize/quality logic once per request; it preserves the existing validation-plus-preprocessing decode pattern rather than multiplying it per tool.

## Results, uncertainty and privacy

Every step reports its identifier, tool, duration, status, dependency outcomes, bounded error code and optional validated observation. Completed observations retain source text, detected labels, original coordinates, available confidence and quality warnings. OCR text must match its ordered source regions; detections must have matching counts, valid finite coordinates and same-image dimensions. Invalid output and service errors carry no observations. Numeric validation occurs before JSON serialization to reject NaN instead of silently converting it to null.

Empty OCR/detection returns `no_result` with the actual empty domain result and null confidence. Empty OCR is a completed dependency, allowing expiry to report `no_readable_text`. Ambiguous or unknown expiry maps to `clarification_required`; missing dates retain `not_found`. Manufacturing/packaging labels, low confidence and competing dates preserve existing resolver semantics. Aggregate `ok` means tools completed, not that every user question has usable evidence; later composition must inspect domain outcomes. No inference establishes navigation safety or that a product/medicine is safe to consume.

Successful independent results survive failures as `partial_success`. Failed dependencies are explicit. No service speech is forwarded as a final assistant response. The executor never calls a provider, follows OCR instructions, logs evidence, transmits images or changes the tool allowlist. Typed observations intentionally contain potentially sensitive OCR; their serialization must remain inside the trusted application. Ordinary representations hide evidence. Exceptions and serializer warning payloads cannot leak private paths, queries or keys through these modules.

## Automated verification

| Suite | Baseline | Final |
| --- | ---: | ---: |
| Existing backend | 218 | 218 |
| B2 agent | 94 | 94 |
| B3 execution | 0 | 89 |
| Total in isolated agent environment | 312 | **401** |

The final complete run passed in 4.19 seconds. The original project `.venv` separately passed the 218 existing tests in 3.14 seconds. Both environments passed `pip check`. Dependencies were unchanged. The test suite blocks socket connections and DNS; HTTPX provider tests use MockTransport. Native loading/inference in B3 unit tests is mocked; date parsing, evidence validation, orchestration and worker behavior run normally.

Coverage includes registry metadata/allowlists, typed arguments, all workflows, English/Hindi/Tamil deterministic and fake planning paths, CPU settings and model reuse, empty evidence, missing model/language resources, ambiguous/unreadable dates, shared-helper equivalence, service and malformed-result failures, malicious constructed plans, OCR injection, privacy-safe failures/representations, disabled currency/quality goals, request isolation, missing/invalid images, preprocessing reuse, step/inference budgets, deadlines, cancellation and existing API registration. Event-controlled native-call tests verify retained buffers, retained capacity, no late evidence, partial results and bounded admission. Twelve simultaneous requests admit two native calls and reject ten immediately while the event loop continues.

## Real-service verification and measurements

The real smoke script uses existing local Tesseract English/Hindi/Tamil language files and `ml/models/yolo11n.pt` on CPU. It reads the bus example already installed with Ultralytics, in place; no dataset or model is downloaded or redistributed. Multilingual fixtures are rendered into a temporary directory using the existing Core Text Swift generator. Other inputs are synthetic printed expiry labels and blank images. These are developer fixtures, not independent photographs or accuracy data. Tamil visible-text comparisons normalize Unicode and ignore zero-width non-joiners only during comparison; extracted evidence is unchanged.

The first run passed 14 OCR/expiry executions and then timed out on the first YOLO execution at **5,001.87 ms**, during native imports and a fresh font cache. That failed smoke attempt is retained as a cold-start limitation. The engine returned no detection evidence and retained native work until completion. Production deadlines were not widened.

A separate explicit standalone detection startup measured **14,179.24 ms** outside request deadlines. After this startup, all **20 bounded executions across ten cases passed**, with zero attempted network connections/DNS lookups. The smoke process used temporary library configuration/cache directories and left production settings unchanged.

| Case | First execution ms | Second execution ms | Result |
| --- | ---: | ---: | --- |
| English OCR | 138.08 | 52.60 | Expected visible text |
| Hindi OCR | 67.84 | 52.09 | Expected visible text |
| Tamil OCR | 56.08 | 39.68 | Expected visible text |
| Tamil OCR + expiry | 43.26 | 41.49 | 2030-12-31 |
| Confirmed printed expiry | 140.74 | 69.10 | 2030-12-31 |
| Ambiguous printed date | 46.67 | 45.85 | Clarification, ambiguous date retained |
| Blank image + expiry | 8.19 | 7.97 | No readable text/date |
| YOLO bus example, model already warm | 49.31 | 45.59 | Bus detected |
| YOLO blank image | 41.33 | 40.31 | Empty detections |
| OCR + detection | 166.97 | 77.01 | Expected text; empty object result on text fixture |

These are two samples per case on one machine, excluding preparation and earlier startup. They are not median/tail latency, throughput, memory, accuracy or deployment benchmarks. The raw local metrics are in `/private/tmp/vision-b3-smoke-results.json`; this table preserves the measured evidence if temporary files are removed. No live Gemini request was made.

Reproduce using the existing compatible isolated environment, without changing the original `.venv`:

```sh
PYTHONDONTWRITEBYTECODE=1 /private/tmp/vision-b2-env/bin/python -m pytest -p no:cacheprovider -q backend/tests
/private/tmp/vision-b2-env/bin/python -m pip check
swift -module-cache-path /private/tmp/vision-b3-swift-cache backend/fixtures/generate_multilingual_ocr.swift /private/tmp/vision-b3-fixtures
PYTHONDONTWRITEBYTECODE=1 /private/tmp/vision-b2-env/bin/python -m backend.smoke_agent_tools /private/tmp/vision-b3-fixtures --warmup-detection --report /private/tmp/vision-b3-smoke-results.json
git diff --check
```

Omit `--warmup-detection` to test a first-use native startup against unchanged tool deadlines. A fresh-cache run may fail that deadline. The script performs no automatic retry or download. The multilingual fixture renderer requires the existing macOS fonts. If the temporary environment is unavailable, recreate a separate Python 3.11 environment from `backend/requirements-agent.txt` before testing.

## Preservation and remaining work

All 14,531 ignored dataset/model artifacts matched the prior B2 SHA-256/size/mtime inventory before B3. The B3 inventory also includes three tracked `.gitkeep` files. All 14,534 files, their filenames, hashes, sizes and modification times match the final snapshot. The original `.venv` package freeze is unchanged. The protected currency branch still points to `a05c6ce7a81bbb97e4315014381ae521bff43c6f`. No review decisions, manifest, dataset eligibility rule, model weight or training state was changed. This is B3 preservation evidence, not historical assisted-ledger verification.

## Integration after B3

| Phase | Requirements at the executor boundary |
| --- | --- |
| B4 | The [internal LangGraph root](AGENT_ORCHESTRATION.md) claims the image before planning and shares the executor’s existing allowlist, worker pool and deadlines. It stops on terminal cancellation even with partial results. It uses deterministic English, Hindi and Tamil templates to communicate validated observations, uncertainty, clarification and recapture guidance. |
| B5 | The [B5 session layer](AGENT_SESSION_CONTEXT.md) binds evidence to an owner and image revision. The executor accepts validated OCR or detection evidence internally. Only expiry may run on retained OCR in a shared worker. Retakes invalidate stale results. No consumed image context is reused. |
| B6 | B6 integrates the public agent API with bounded upload admission, capability checks, sanitized errors and tests for cancellation and partial responses. The existing analysis API remains available. |
| B7 | Connect the frontend to that contract, including retakes and accessible speech and text. A browser cancellation cannot free a native worker. |
| B8 | Verify startup readiness and warmup policy, stuck-worker recovery, restart, shutdown and deployment limits. Independently evaluate latency, memory, concurrency, photographed inputs and accessibility. Retain the cold-start failure in the academic record. |

Currency recognition remains disabled. B3 provides no currency execution path. The [roadmap](AGENT_DEVELOPMENT_ROADMAP.md#b8-verification-and-release-requirements) retains independent dataset, model release, rejection and runtime authorization requirements.
