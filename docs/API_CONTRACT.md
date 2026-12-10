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

For a Phase 2 virtual environment that already has `opencv-python-headless`, uninstall it before installing the updated requirements. If both OpenCV wheels are already installed, uninstall both first because they share the `cv2` package. The updated requirements install `opencv-python` at the same version to satisfy Ultralytics.

### Object detection setup

The backend uses the COCO-pretrained Ultralytics YOLO11n detection checkpoint. The nano variant keeps the model small for local CPU inference and recognizes the 80 COCO classes, including people, chairs, bottles, vehicles, animals, and household items. See the full class list and model specifications. [COCO class list](https://docs.ultralytics.com/datasets/detect/coco/#dataset-yaml), [YOLO11 model specifications](https://docs.ultralytics.com/models/yolo11/)

The installation was verified with Python 3.11.18 on Apple Silicon running macOS 15.7.9, with Ultralytics 8.4.109, PyTorch 2.15.0, and torchvision 0.29.2. PyTorch and torchvision are resolved together through Ultralytics. MPS uses the Mac GPU and falls back to CPU when PyTorch reports that MPS is unavailable. [Ultralytics package](https://pypi.org/project/ultralytics/8.4.109/), [Apple MPS requirements](https://developer.apple.com/metal/pytorch/)

Download the official checkpoint once from the repository root. Git ignores `.pt` files.

```sh
mkdir -p ml/models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o ml/models/yolo11n.pt
```

Set these variables in the environment or `.env` before starting the backend.

| Variable | Default | Behavior |
| --- | --- | --- |
| `YOLO_MODEL_PATH` | `ml/models/yolo11n.pt` in the repository | Path to a trusted local detection checkpoint. Relative overrides resolve from the working directory. |
| `YOLO_CONFIDENCE` | `0.35` | Minimum confidence, from 0 to 1. |
| `YOLO_MAX_DETECTIONS` | `20` | Maximum detections returned per image. |
| `YOLO_DEVICE` | `cpu` | Set to `mps` to opt into Apple GPU inference. |

The first object request loads the checkpoint. Requests in a worker reuse the model and run inference one at a time. Missing checkpoints and inference failures use the existing HTTP 500 analysis response. The backend expects a local checkpoint at request time.

### Real-model smoke test

With the weights installed, use a local photo that contains a known COCO class. The script sends it through the existing FastAPI endpoint in process and prints the JSON response. The optional label assertion makes the command fail if that class is absent.

```sh
curl -fL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg -o /tmp/visionassistant-bus.jpg
YOLO_DEVICE=cpu .venv/bin/python -m backend.smoke_detection /tmp/visionassistant-bus.jpg --expect-label bus
```

The automated suite uses mocked predictions and needs neither a checkpoint nor GPU access. Run it with `.venv/bin/python -m pytest -q`.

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

### HTTP 200 · Object detection

Send the sample image or use a camera upload with the same multipart fields.

```sh
curl -fS http://127.0.0.1:8000/api/v1/analyze \
  -F 'mode=object' -F 'image=@/tmp/visionassistant-bus.jpg'
```

Example response for a photo containing one chair.

```json
{
  "status": "ok",
  "mode": "object",
  "image": {"width": 640, "height": 480, "format": "JPEG"},
  "processed_size": {"width": 640, "height": 480},
  "quality": {"laplacian_variance": 300, "mean_brightness": 120, "warnings": []},
  "message": "There is a chair on your left.",
  "spoken_response": "There is a chair on your left.",
  "service_result": {
    "service_name": "detection",
    "status": "ok",
    "result": {
      "image_size": {"width": 640, "height": 480},
      "count": 1,
      "objects": [
        {
          "label": "chair",
          "confidence": 0.91,
          "bounding_box": {"x_min": 40, "y_min": 100, "x_max": 180, "y_max": 370},
          "position": "left"
        }
      ]
    },
    "confidence": 0.91,
    "warnings": [],
    "spoken_response": "There is a chair on your left.",
    "processing_time_ms": 180
  },
  "clarification": null
}
```

- Keep sending `mode=object` or a matching `auto` query. Read the detections from `service_result.result` when `service_result.service_name` is `detection` and `status` is `ok`.
- Each box uses pixel coordinates relative to the upper-left corner of the full-resolution, EXIF-oriented image. Use `result.image_size` to scale overlays against the oriented image. Box centers in the first third are `left`, centers in the middle third are `center`, and centers in the final third are `right`.
- Objects are sorted by descending confidence. The service confidence is the highest returned score. An empty result is HTTP 200 with `count: 0`, `objects: []`, and a null service confidence.
- Speak the top-level `spoken_response` once. It groups repeated labels within each position and names up to four groups. Use `quality.warnings` for photo feedback. Continue handling 500 errors, 501 placeholders, and clarification responses as described below.

YOLO11n can miss or mislabel objects, particularly when objects are small, obscured, or poorly lit. Confidence scores are model scores. Position refers to the image frame. Object detections provide no distance, obstacle clearance, or navigation safety assessment.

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
| 200 | `status: "ok"` or `status: "clarification_required"` | Object detection completed or the request needs clarification. |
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

Image upload, content validation, EXIF correction, RGB conversion, downscaling, quality feedback, deterministic routing, and YOLO11n object detection are implemented. OCR, currency recognition, expiry detection, and LLM agent integration are pending. The quality thresholds are initial heuristics awaiting calibration.
