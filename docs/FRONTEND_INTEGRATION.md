# Vision Assistant frontend integration

This handover is for Vedant and anyone testing the browser against the Phase 3 backend. Use the [API contract](API_CONTRACT.md) for full schemas and the [captured API examples](FRONTEND_API_EXAMPLES.md) for verified requests and responses.

For the separate B6 session API use the [agent handover](AGENT_FRONTEND_INTEGRATION.md). The credential-free examples below apply to the legacy single-image endpoint.

## Local setup on macOS

From a new checkout or an existing clone, use the backend branch and Python 3.11. The verified environment uses Apple Silicon and Python 3.11.18. Skip cloning and environment creation if you already have them. Keep existing local settings when adopting the example.

```sh
git clone --branch feat/core-ml-services https://github.com/ayushichutani10/Visionassistant-minor.git
cd Visionassistant-minor
python3.11 --version
test -d .venv || python3.11 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
test -f .env || cp .env.example .env
```

### Install model files

Git ignores the models. Download them separately from the repository root. Use the trusted YOLO release and the pinned Tesseract language data. The pinned Apple Silicon `tesserocr` wheel supplies the native engine and Leptonica. OCR uses that Python binding on CPU and does not call a Homebrew command-line executable.

```sh
mkdir -p ml/models/ocr
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o ml/models/yolo11n.pt
for lang in eng hin tam; do
  curl -fL "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/${lang}.traineddata" \
    -o "ml/models/ocr/${lang}.traineddata" || break
done
test -s ml/models/yolo11n.pt &&
test -s ml/models/ocr/eng.traineddata &&
test -s ml/models/ocr/hin.traineddata &&
test -s ml/models/ocr/tam.traineddata
.venv/bin/python -c 'from tesserocr import tesseract_version; print(tesseract_version())'
```

- **Object and scene recognition.** YOLO11n identifies the 80 COCO classes. CPU is the default. Set `YOLO_DEVICE=mps` on Apple Silicon to opt in. The backend falls back to CPU when PyTorch reports MPS unavailable. Missing or unusable weights return HTTP 500 on recognition. Review the upstream AGPL-3.0 or Enterprise terms before redistribution or deployment. [YOLO11 model and licensing](https://docs.ultralytics.com/models/yolo11/)
- **OCR and expiry.** The application default is `OCR_LANGUAGES=en,hi`. The example config selects `en,hi,ta` after all weights are installed. A missing file returns HTTP 500 with warning code `ocr_weights_unavailable`. Tesseract and the pinned language-data distribution use Apache 2.0. Preserve applicable notices if redistributing. [Tesseract](https://github.com/tesseract-ocr/tesseract) · [Language data license](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/LICENSE)
- **Provisional currency.** For isolated development only, obtain the team's trusted MobileNetV3-Small baseline privately and place it at `ml/models/currency_mobilenetv3_small.pth`, or set `CURRENCY_MODEL_PATH` to an approved compatible checkpoint. A fresh clone contains no checkpoint. Keep it off GitHub and confirm provenance and distribution rights with the team before sharing. `CURRENCY_DEVICE=cpu` is the default and `mps` is optional. A disabled request returns HTTP 501. An enabled request with a missing or incompatible checkpoint returns HTTP 500 with `currency_model_unavailable`. Keep `CURRENCY_ENABLED=false` for normal integration. The current rejection thresholds are provisional and uncalibrated. [Currency evaluation guide](CURRENCY_CAMERA_EVALUATION.md)

### Start and check

```sh
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# In another terminal
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/openapi.json
```

`GET /health` verifies the process is reachable. Model initialization is lazy, so use a recognition smoke request for model readiness. `GET /` returns name, description and version. `GET /docs` opens Swagger. Restart after changing environment settings. The request limit is `MAX_UPLOAD_BYTES` (10 MiB by default), plus separate multipart framing and field allowances described in the contract.

### Browser origins and device testing

- Set the JavaScript API base to `http://127.0.0.1:8000` for local laptop testing. Serve frontend files over HTTP on an allowed origin, for example `python3.11 -m http.server 5500 --bind 127.0.0.1 --directory frontend`. Add an exact scheme, host and port to `CORS_ORIGINS` when using a different dev server. Do not add credentials to requests.
- On a second device, loopback refers to that device. For a trusted LAN connectivity check, bind Uvicorn to `0.0.0.0`, use the Mac's LAN IP and port 8000, and allow the origin serving the frontend. Limit exposure to a trusted network. The local backend has no authentication. If the firewall prompts, allow only the intended local access.
- For mobile camera and microphone tests, serve the **page** over trusted HTTPS. Prefer a trusted HTTPS development reverse proxy on the same origin that forwards the API to loopback Uvicorn. With a separate HTTPS API origin, allow the exact page origin in CORS. An HTTPS app fetching an HTTP LAN API can be blocked by mixed-content or local-network restrictions. Plain LAN HTTP is useful for basic reachability from a shell, and browser camera testing needs a secure context. Handle permission denial, missing hardware and an unavailable `navigator.mediaDevices`. Keep an image-picker fallback and stop media tracks when leaving capture. [Camera access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) · [Local network access](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Local_network_access)

## Browser integration

Use the captured JPEG Blob from the existing camera module or a File from an accessible image picker. For a canvas-based capture path, call `canvas.toBlob(callback, "image/jpeg", 0.9)` and reject a null Blob. Send one image per analysis and let the browser set the multipart boundary. The following plain JavaScript works in an ES module or script. Connect its returned values to the app's existing rendering and speech controls.

```js
const apiBase = "http://127.0.0.1:8000"; // Use location.origin with a same-origin proxy.
let pending = null;

async function checkBackend() {
  const response = await fetch(`${apiBase}/health`, {
    cache: "no-store",
    signal: AbortSignal.timeout(5000),
  });
  return response.ok && (await response.json()).status === "ok";
}

function cancelAnalysis() {
  pending?.abort("cancelled");
}

async function analyze({ image, mode = "auto", query, language, ocrLanguages }) {
  if (pending) return { kind: "busy" };
  const controller = new AbortController();
  pending = controller;
  const timer = setTimeout(() => controller.abort("timeout"), 15000);
  try {
    const form = new FormData();
    if (image) form.append("image", image, image.name || "camera.jpg");
    form.append("mode", mode);
    if (query?.trim()) form.append("query", query.trim());
    if (language) form.append("language", language);
    if (ocrLanguages) form.append("ocr_languages", ocrLanguages);

    const response = await fetch(`${apiBase}/api/v1/analyze`, {
      method: "POST", body: form, signal: controller.signal,
    });
    const body = await response.json().catch(() => null);
    if (controller.signal.aborted) return { kind: controller.signal.reason };
    if (!body?.status) return { kind: "error", httpStatus: response.status };
    return {
      kind: body.status,
      httpStatus: response.status,
      body,
      text: body.spoken_response ?? body.detail,
      speechLocale: { en: "en-IN", hi: "hi-IN", ta: "ta-IN" }[body.language?.response],
    };
  } catch {
    return { kind: controller.signal.aborted ? controller.signal.reason : "network_error" };
  } finally {
    clearTimeout(timer);
    pending = null;
  }
}
```

Example call using the existing camera Blob supplied by the camera module. Send an OCR profile only for OCR or expiry. For voice queries, set `mode: "auto"` and send the final command transcript as `query`.

```js
const result = await analyze({ image: jpegBlob, mode: "ocr", language: "ta-IN", ocrLanguages: "ta" });
```

Handle the response body even on HTTP 500 and 501. `ok` can still mean a currency rejection, unknown expiry or empty detections. Use `service_result.service_name` to choose the structured result renderer and `routing.selected_service` for intent feedback. For `clarification_required`, retain the captured image in memory for a follow-up and offer explicit mode buttons. For unsupported requests, explain the available tasks. For missing weights or inference failure, offer a retry or another mode. For `network_error`, check backend reachability, origin and connection before retrying. Distinguish timeout and cancellation, and use client-localized text for these cases or a non-JSON failure. An aborted browser request can leave already-started server inference running. Avoid automatic retries.

## Accessibility and language

- Speak top-level `spoken_response` once. Map **returned** `language.response` to `en-IN`, `hi-IN`, or `ta-IN`. Use the user's UI locale for client-generated feedback when no backend language is available. `language.requested` is a preference, and `language.detected_query` is the query classification. For voice input set the recognizer's locale independently, use final results, and allow typed requests and explicit mode controls.
- Keep raw OCR text and line breaks in the visible result. Its script can differ from the returned response locale. Preserve Unicode, mark known document sections with their language where possible, and avoid speaking raw mixed-script output as if it had been translated. Keep status text available when matching speech voices are unavailable. Select an exact voice, then a same-language voice if present, and give a visible fallback if speech is unusable. Listen for `voiceschanged`. Web speech recognition support and offline behavior vary by browser. [Speech recognition](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition) · [Speech voices](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis/getVoices)
- Update one pre-existing `role="status"` region for loading and completion, and use an assertive alert only for urgent actionable errors. When app speech delivers a result, avoid sending the same result to a live region concurrently. Keep a user-controlled speech setting and a visible, readable result. Label the cancel and retry buttons, keep keyboard focus stable, and expose `aria-busy` during analysis. Deduplicate final transcripts and guard against accidental repeat submissions. Pause listening during speech to avoid transcribing the assistant's own output.
- Display quality warnings once, using `quality.warnings`. Respect rejection reasons including `background`, `low_confidence` and `ambiguous`; withhold a denomination on rejection. Unknown or ambiguous expiry results require confirmation by the user. For disabled currency, announce the service status without offering a presumed value. Avoid safety claims based on object detection or an expiry date.

## Phase 4 checklist for Vedant

### Required for integration

- [ ] Check health, OpenAPI, CORS and a real model request from the browser origin.
- [ ] Verify camera capture, retake, denial and picker fallback on desktop and mobile, including a trusted HTTPS origin.
- [ ] Send the current image Blob once, test explicit object, OCR and expiry modes, then test final-transcript auto routing and clarification.
- [ ] Verify structured results, quality warnings, disabled currency and accessible loading, timeout, cancel, network loss and retry states.
- [ ] Test English, Hindi and Tamil switching, separate OCR profiles, raw OCR text and speech using the returned locale.
- [ ] Test keyboard and screen-reader announcements, voice-unavailable fallback, and no overlapping or duplicate speech.
- [ ] Test the installed PWA and standard mobile browsers. Keep live API calls out of offline cache and provide a clear offline state.
- [ ] Run both branches' regression suites and repeat end-to-end tests after integration.

### Optional later work

- [ ] Add script-aware reading of mixed OCR results, broader browser coverage and longer performance runs.
- [ ] Enable currency for end users only after independent evaluation and calibration.

## Branch integration plan

Observed backend baseline `f249686` and frontend remote head `37abd08`, with common ancestor `babe19b`. The frontend head changes only `frontend/`, and the backend branch changes no files under that directory since the fork. The tips have no overlapping changed paths. Recheck once this handover is committed and before merging. If both sides later change `.gitignore`, `.env.example`, or shared docs under `docs/`, reconcile those changes with both owners. Keep environment config and local models out of merge artifacts.

The frontend head already captures and retains a JPEG Blob and has voice and camera controls. Its inspected capture/voice flow does not submit photos to the analysis API. Phase 4 should connect the captured Blob and final recognition query to the API while preserving the existing cancel, retake and speech ownership behavior. Coordinate API base URL and HTTPS settings and consume structured responses, including 500/501 bodies. Review PWA navigation caching so a stale client cannot mask a changed API integration.

After both owners approve their tips, create a separate `integration/frontend-backend` branch from the reviewed backend branch, merge the reviewed frontend ref there, and implement the client connection in focused commits. Inspect `git diff --name-only` on both sides first. Run `.venv/bin/python -m pytest backend/tests -q`, `pip check`, `git diff --check`, `node --experimental-vm-modules --test frontend/tests/voice-camera.test.mjs`, and the device and API smoke checks above. Review the resulting branch before proposing a merge. If integration fails mid-merge, use `git merge --abort` on the integration branch. After a shared merge, revert the integration commit or the merge with the reviewed mainline parent. Keep both source branches intact and avoid rewriting shared history.

## Handover verification

The existing Python 3.11 environment passed all 218 backend tests and `pip check`. The fetched frontend snapshot passed all 11 voice/camera tests with the VM modules flag. Uvicorn startup, health, OpenAPI, the local CORS header and the 14 documented analysis cases were checked. The JavaScript example was exercised against the live API for health, OCR, disabled currency, duplicate submissions and cancellation. Browser camera, permissions, speech, screen-reader and PWA checks are Phase 4 work. Model setup was verified with local weights already installed.
