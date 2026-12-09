# Visionassistant-minor API contract

## Local setup

From the repository root, use Python 3.11.18 and create `.venv` if it is missing.

```sh
python3.11 --version
test -d .venv || python3.11 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

The local base URL is `http://127.0.0.1:8000`. Interactive API docs are at `/docs`, and the OpenAPI document is at `/openapi.json`.

## GET /

HTTP 200

```json
{
  "name": "Visionassistant-minor",
  "description": "Backend API for the Visionassistant-minor visual assistance project.",
  "version": "0.1.0"
}
```

## GET /health

HTTP 200

```json
{"status":"ok","version":"0.1.0"}
```

## POST /api/v1/analyze

Send a `multipart/form-data` request.

| Field | Type | Required | Behavior |
| --- | --- | --- | --- |
| `image` | File | Yes | JPEG, PNG, or WebP image. |
| `mode` | Text | No | `auto` (default), `ocr`, `currency`, `expiry`, or `object`. Send lowercase values. |
| `query` | Text | No | User’s question or command. In `auto` mode it determines which service to call. |

Explicit modes take precedence over the query. `auto` matches words and phrases case-insensitively and handles punctuation. For example, “Read this text” selects OCR, “What currency note is this?” selects currency, “Has this medicine expired?” selects expiry, and “What is in front of me?” selects object detection. The response `mode` echoes the selected request mode, including `auto`. The chosen service appears in `service_result.service_name` as `ocr`, `currency`, `expiry`, or `detection`. Use `object` in requests for object detection.

### Image metadata and quality

- `image` reports the source width and height in pixels before EXIF orientation correction, plus the detected format (`JPEG`, `PNG`, or `WEBP`).
- `processed_size` reports the dimensions after orientation correction and any aspect-ratio-preserving downscale. The default bounds are 2048 × 2048, set by `PREPROCESS_MAX_WIDTH` and `PREPROCESS_MAX_HEIGHT`. Smaller images are kept at their corrected dimensions.
- `quality` reports `laplacian_variance` (sharpness heuristic) and `mean_brightness` (grayscale mean on a 0–255 scale) from the full-resolution oriented image. Its `warnings` array contains zero or more `{code, message}` objects. Warnings are advisory and their messages can be read aloud.

| Warning code | Default trigger | Environment variable |
| --- | --- | --- |
| `blurry` | Laplacian variance below 100 | `IMAGE_BLUR_THRESHOLD` |
| `too_dark` | Mean brightness below 45 | `IMAGE_DARK_THRESHOLD` |
| `too_bright` | Mean brightness above 215 | `IMAGE_BRIGHT_THRESHOLD` |

### HTTP 501 · Recognition placeholder

Example for a 16 × 12 black PNG sent in `ocr` mode. Timing varies per request.

```json
{
  "status": "not_implemented",
  "mode": "ocr",
  "image": {"width": 16, "height": 12, "format": "PNG"},
  "processed_size": {"width": 16, "height": 12},
  "quality": {
    "laplacian_variance": 0.0,
    "mean_brightness": 0.0,
    "warnings": [
      {"code": "blurry", "message": "The image is blurry. Please hold your camera steady."},
      {"code": "too_dark", "message": "The image is too dark. Please move towards better lighting."}
    ]
  },
  "message": "Image validated. Recognition is not implemented.",
  "spoken_response": "Text recognition is not available yet.",
  "service_result": {
    "service_name": "ocr",
    "status": "not_implemented",
    "result": null,
    "confidence": null,
    "warnings": [
      {"code": "blurry", "message": "The image is blurry. Please hold your camera steady."},
      {"code": "too_dark", "message": "The image is too dark. Please move towards better lighting."}
    ],
    "spoken_response": "Text recognition is not available yet.",
    "processing_time_ms": 0.0015420373529195786
  },
  "clarification": null
}
```

Inspect the JSON before handling `response.ok`. A 501 with `status: "not_implemented"` means validation, preprocessing, and routing completed. Show the quality warnings and display or speak `spoken_response` once. The placeholder duplicates image quality warnings in `service_result.warnings`, so use `quality.warnings` for photo feedback. Recognition result and confidence are both `null`. The service timing measures the service call's work in milliseconds and excludes upload and preprocessing.

### HTTP 200 · Clarification

Example for the same PNG in `auto` mode with no query.

```json
{
  "status": "clarification_required",
  "mode": "auto",
  "image": {"width": 16, "height": 12, "format": "PNG"},
  "processed_size": {"width": 16, "height": 12},
  "quality": {
    "laplacian_variance": 0.0,
    "mean_brightness": 0.0,
    "warnings": [
      {"code": "blurry", "message": "The image is blurry. Please hold your camera steady."},
      {"code": "too_dark", "message": "The image is too dark. Please move towards better lighting."}
    ]
  },
  "message": "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects.",
  "spoken_response": "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects.",
  "service_result": null,
  "clarification": {
    "status": "clarification_required",
    "reason": "missing_query",
    "spoken_response": "Please choose one task. I can read text, identify currency, check an expiry date, or identify objects."
  }
}
```

`clarification.reason` is `missing_query` for an omitted or empty query or one with only punctuation or whitespace, `ambiguous_query` when no intent matches, or `conflicting_intents` when several intents match. Speak the prompt and ask for one task. Resubmit the image with the revised query or an explicit mode.

### HTTP status and errors

| HTTP | Body | Meaning |
| --- | --- | --- |
| 200 | `status: "clarification_required"` | Valid image. Ask the user to choose a task. The response schema also supports `status: "ok"` for future recognition. |
| 400 | `{"status":"error","detail":"Missing boundary in multipart."}` | Multipart parsing failed. The detail varies with the parser error. |
| 413 | `{"status":"error","detail":"Image exceeds the upload size limit"}` | The image exceeds the file limit, or the request exceeds the streaming body limit with detail `Request exceeds the multipart body size limit`. |
| 415 | `{"status":"error","detail":"Supported image formats are JPEG, PNG, and WEBP"}` | Pillow identified an unsupported format. |
| 422 | `{"status":"error","detail":"image: Field required"}` | Invalid fields or image, including invalid mode, empty or unreadable images, or excessive dimensions. The detail varies with the error. |
| 500 | Analysis response with `status: "error"` | Recognition service failure. Metadata and quality remain available. |
| 501 | Analysis response with `status: "not_implemented"` | Expected recognition placeholder. |

For a handled service failure, the analysis response has the same fields as the 501 example. Its `status` and `service_result.status` are both `error`, `clarification` is `null`, and the result and confidence are `null`. If a service throws, the nested warning code is `service_error` and the top-level `message` and `spoken_response` are both “I couldn't analyze the image right now. Please try again.” Keep a generic fallback for network failures and error responses outside this JSON contract.

### Upload limits and CORS

- The server validates the bytes with Pillow. The filename and declared MIME type can differ from the detected format. Unknown or corrupt bytes can produce HTTP 422, while a recognized unsupported format such as GIF produces HTTP 415.
- The image file limit defaults to 10 MiB (10,485,760 bytes), configurable with `MAX_UPLOAD_BYTES`. The server checks the file size before decoding and stops reading the multipart request if its total size exceeds the file limit plus 2 MiB and 16 KiB for form fields and framing. The request may contain one file and up to two text fields. Source images must be 1–4,096 pixels per side. Uploads use temporary spooling and are discarded after the request.
- CORS allows HTTP origins on `localhost` and `127.0.0.1` at ports 3000, 5173, and 5500. It allows GET and POST and accepts request headers. Credentialed CORS is disabled.
- To replace the defaults, set `CORS_ORIGINS` to a comma-separated list of exact origins in the environment or `.env`, such as `CORS_ORIGINS=http://localhost:8080,http://127.0.0.1:8080`, and restart the backend. Serve the frontend over an allowed local HTTP origin.

### Browser example

The canvas in this example already contains the captured camera frame. Let the browser set the multipart `Content-Type` so it includes the boundary.

```js
async function analyzeCameraFrame(canvas, { mode = "auto", query } = {}) {
  const image = await new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => blob ? resolve(blob) : reject(new Error("Could not capture the image.")),
      "image/jpeg",
      0.9,
    );
  });
  const form = new FormData();
  form.append("image", image, "camera.jpg");
  form.append("mode", mode);
  if (query?.trim()) form.append("query", query.trim());

  const response = await fetch("http://127.0.0.1:8000/api/v1/analyze", {
    method: "POST",
    body: form,
  });
  const body = await response.json().catch(() => null);

  if (response.status === 501 && body?.status === "not_implemented") return body;
  if (!response.ok || !body) {
    throw new Error(body?.spoken_response ?? body?.detail ?? `Request failed (HTTP ${response.status}).`);
  }
  return body;
}
```

The caller can render `quality.warnings` and speak `spoken_response` from the returned body. If `status` is `clarification_required`, offer a follow-up question or a mode picker.

## Implementation status

Image upload, content validation, EXIF correction, RGB conversion, downscaling, quality feedback, and deterministic routing are implemented. OCR, currency recognition, expiry detection, object recognition, and LLM agent integration are pending. The quality thresholds are initial heuristics awaiting calibration.
