# Phase 3.7 backend integration report

## Scope and verification

The audit covered the FastAPI endpoint and schemas, configuration, upload and image preprocessing, the intent planner and service dispatcher, response localization, model adapters and dependencies. The public endpoint retains its existing form inputs, response envelopes and status codes. Explicit modes take precedence over inferred intent. Response language and OCR profile are independent, and recognized text, label IDs, dates and bounding boxes remain structured for frontend use.

All 218 backend tests passed. The suite covers all five modes, English, Hindi and Tamil responses, language and mode validation, clarification and conflicts, quality warnings, missing and invalid uploads, missing models and OCR weights, inference errors, empty detections and unreadable text. New coverage includes concurrent cold object detection, concurrent OCR and expiry with different language profiles, Tamil language selection through the internal router, sanitized failure logs, and closure of a disk-spooled upload after a service failure. Existing tests also verify successful cleanup and cleanup when the streaming body limit interrupts a partially spooled upload. `pip check` found no broken requirements and `git diff --check` passed.

Real-model requests detected a bus in the previously approved Ultralytics image, read the expected visible text in all generated scripts, resolved the Tamil expiry fixture to 2030-12-31, routed a Tamil OCR query while honoring a Hindi response preference, and rejected a synthetic non-banknote via the provisional currency checkpoint. The latter verifies loading, execution and rejection only. Currency was enabled inside the isolated benchmark process and remains disabled by default. The reserved split was untouched.

## Defects and fixes

- The internal router omitted the inferred Tamil OCR profile when callers supplied no explicit profile. The shared dispatcher now uses the inferred profile in that case. Explicit selections retain priority.
- OCR, currency and unexpected service exceptions could log tracebacks containing local paths or request-derived details. Service logs now record the failure category and, for unexpected errors, the exception type. Public error envelopes and warning codes remain compatible.

## Resource management and privacy

The upload route caps streamed multipart bytes and limits the request to one file and four text fields. It checks the compressed image size, validates file bytes with Pillow, and limits decoded dimensions to 4096 pixels per side before full decoding. The application has no upload archive and YOLO image saving is disabled. Multipart uploads may spool temporarily to disk. CORS uses an explicit configurable origin list, and preflight coverage checks allowed and disallowed origins. CORS is a browser policy. Authentication, rate limiting and external security testing were outside this local check. Dependency verification was limited to installed-environment consistency.

The model locks serialize mutable YOLO predictor use, Tesseract reader use and currency inference on its classifier. YOLO and the currency checkpoint were each loaded once per measured process. Tesseract holds one active profile, so concurrent calls with different profiles can trigger serialized reloads. Locking remains per worker. Multi-worker memory and sustained load were outside this run.

Image validation decodes pixels to catch corruption before preprocessing, which decodes the image again. Currency may also decode from the upload to preserve checkpoint preprocessing. Quality analysis uses full-resolution pixels. These paths cost memory on large images, and the small fixtures here do not characterize the 4096-pixel limit under concurrent load. The router and currency adapter both check the currency feature flag. The service-owned check protects direct callers and the router check supports availability queries. The audit left these paths intact.

## Local performance

Measurements use an in-process ASGI transport on Apple Silicon, from multipart POST to receipt of the response. They include parsing, validation, preprocessing and response serialization, with no network or browser overhead. Each case uses 12 warm samples. The nearest-rank p95 is the maximum at that sample size. First-request figures include lazy initialization where needed and vary with execution order, imported libraries and previously loaded profiles. Service time is the API's `processing_time_ms`; it includes more than model inference. OCR, expiry and currency inputs are synthetic. The bus photograph is one example and does not establish real-world latency or accuracy distributions.

| Case | Device | First API (ms) | Warm API median / p95 (ms) | Warm service median / p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Object | CPU | 2232.7 | 58.0 / 68.5 | 47.1 / 53.2 |
| English OCR | CPU | 158.7 | 57.9 / 61.5 | 50.7 / 51.6 |
| Hindi OCR | CPU | 78.2 | 58.2 / 61.8 | 50.6 / 51.7 |
| Tamil OCR | CPU | 65.1 | 46.5 / 50.7 | 38.7 / 41.2 |
| Mixed OCR | CPU | 241.0 | 144.7 / 147.3 | 133.9 / 134.8 |
| Tamil expiry | CPU | 66.9 | 47.7 / 51.4 | 40.6 / 41.3 |
| Auto with warm Tamil reader | CPU | 48.3 | 45.5 / 49.1 | 38.4 / 39.2 |
| Currency rejection | CPU | 175.3 | 102.2 / 106.1 | 96.1 / 98.2 |
| Object | MPS | 2648.9 | 37.8 / 47.3 | 26.1 / 33.6 |
| Currency rejection | MPS | 308.5 | 18.6 / 26.0 | 13.0 / 17.2 |

YOLO construction took 1271.2 ms in the CPU run and 1268.5 ms in the MPS run. The first API call also includes predictor setup and first inference. Currency checkpoint initialization was 68.8 ms on CPU and 138.1 ms on MPS. Currency's measured inference duration, including input preparation and forward computation, was 96.0 / 98.2 ms median / p95 on CPU and 13.0 / 17.1 ms on MPS. OCR reader initialization ranged from 8.6 to 93.6 ms across nine loads. Both models ran on MPS with native access. A restricted runtime reported MPS unavailable, and both services completed their smoke requests via CPU fallback.

The CPU process RSS went from 68.3 MiB at startup to 548.2 MiB after all cases and bursts. Warm YOLO requests grew RSS from 455.1 to 492.1 MiB after initial inference. The other 12-request warm blocks changed RSS by at most 1.5 MiB each. The MPS process, which ran object and currency only, ended at 648.7 MiB RSS. These are process samples and do not isolate accelerator allocations or establish long-run memory stability.

All 10 CPU burst requests produced their expected results. With four concurrent OCR profiles, the median API time was 219.9 ms and the slowest was 480.1 ms, including reader switching and lock waits. Bursts of three CPU requests reached 149.8 ms for object detection and 295.3 ms for currency. The MPS three-request maxima were 86.8 ms and 44.3 ms, respectively.

### Reproduction

Generate the OCR fixtures as described in the [frontend integration guide](MULTILINGUAL_FRONTEND.md), and use the approved bus sample from the [API contract](API_CONTRACT.md) and a synthetic non-banknote image.

```sh
YOLO_DEVICE=cpu CURRENCY_DEVICE=cpu .venv/bin/python -m backend.benchmark_integration \
  --ocr "$fixture_dir" --object "$bus_image" --currency "$synthetic_non_banknote"
YOLO_DEVICE=mps CURRENCY_DEVICE=mps .venv/bin/python -m backend.benchmark_integration \
  --object "$bus_image" --currency "$synthetic_non_banknote"
.venv/bin/python -m backend.evaluate_routing
.venv/bin/python -m pytest backend/tests -q
.venv/bin/python -m pip check
git diff --check
```

## Frontend integration and outstanding validation

The backend contract is ready for frontend integration testing. The developer-authored routing benchmark matched 73 of 79 fixtures (92.4%). Browser microphone input and speech playback, native-speaker review, photographed multilingual labels, and request behavior under sustained and large-upload workloads remain to be tested. Keep currency disabled for end users pending independent camera evaluation and confidence calibration.
