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

### OCR setup

The backend uses Tesseract through `tesserocr` and the official `tessdata_fast` LSTM models for English, Hindi, and Tamil. The Apple Silicon wheel bundles Tesseract and Leptonica and installs with the existing requirements command. EasyOCR requires `opencv-python-headless`, which shares the `cv2` namespace with the OpenCV distribution required by Ultralytics. The Tesseract wheel adds no OpenCV or PyTorch dependency. [tesserocr package](https://pypi.org/project/tesserocr/2.13.0/), [EasyOCR requirements](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/requirements.txt)

Download the language models once from the repository root. The backend reads local files only and Git ignores `.traineddata` files.

```sh
mkdir -p ml/models/ocr
for lang in eng hin tam; do
  curl -fL "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/${lang}.traineddata" -o "ml/models/ocr/${lang}.traineddata"
done
```

| Variable | Default | Behavior |
| --- | --- | --- |
| `OCR_MODEL_DIR` | `ml/models/ocr` in the repository | Directory containing local model files. Relative overrides resolve from the working directory. |
| `OCR_LANGUAGES` | `en,hi` | Default comma-separated document OCR profile. Set `en,hi,ta` for mixed-script recognition or choose a single language. |
| `OCR_CONFIDENCE` | `0.50` | Minimum line confidence, from 0 to 1. |

Set environment variables or `.env` before starting the backend. Each worker lazily loads one CPU reader and serializes its use. Changing the ordered OCR profile reloads the reader. A missing language file produces HTTP 500 with warning code `ocr_weights_unavailable`. The API makes no model downloads. An unreadable model uses the existing service error envelope.

Run the real endpoint in process using local images and known text. The script prints the HTTP status, extracted text, confidence scores, and service timing.

```sh
.venv/bin/python -m backend.smoke_ocr /path/to/english.png --expect-text 'Welcome to the library'
.venv/bin/python -m backend.smoke_ocr /path/to/hindi.png --expect-text 'आपका स्वागत है'
```

The `tesserocr` wrapper uses MIT. Tesseract and the selected `tessdata_fast` models use Apache-2.0. When distributing the wheel or models, review license notices for the bundled native libraries as well. [tesserocr license](https://github.com/sirfz/tesserocr/blob/master/LICENSE), [Tesseract license](https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE), [model license](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/LICENSE)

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
| `image` | File | Conditional | JPEG, PNG, or WebP image. Required except for recognized help or unsupported requests in `auto`. |
| `mode` | Text | No | `auto` (default), `ocr`, `currency`, `expiry`, or `object`. Send lowercase values. |
| `query` | Text | No | User’s question or command. In `auto` mode it determines which service to call. |
| `language` | Text | No | Preferred response language, `en`, `hi`, `ta`, or an `-IN` alias such as `ta-IN`. |
| `ocr_languages` | Text | No | Ordered, comma-separated OCR language codes for OCR or expiry. For example, `en,hi,ta` or `ta`. |

Explicit modes take precedence over the query. Use `object` for object detection. The response `mode` echoes the requested mode, and `service_result.service_name` identifies the selected recognition service.

### Multilingual routing

The offline router supports English, Hindi, Tamil, and common Hinglish, Tanglish, and mixed-script commands. Unicode normalization retains Indic marks and handles capitalization, punctuation, and spacing. Language-specific patterns match whole tokens or phrases and distinguish general context from more specific task cues. In a single clause, a general reading cue can defer to a specific expiry or currency task. Independent requests for different services return clarification. Negated clauses are skipped, with a shared negative scope across joined phrases such as “do not read or identify currency.” A clear contrast or a new sentence can introduce a positive action.

| Command | Intent | Selected service |
| --- | --- | --- |
| Read this sign | `text_recognition` | `ocr` |
| Read the expiry date | `expiry_recognition` | `expiry` |
| Tell me how much this note is worth | `currency_recognition` | `currency` |
| What objects are in front of me? | `object_detection` | `detection` |
| Describe this scene | `scene_description` | `detection` |
| क्या लिखा है? | `text_recognition` | `ocr` |
| இந்தப் பொருளின் காலாவதி தேதி என்ன? | `expiry_recognition` | `expiry` |
| Ye note kitne rupaye ka hai? | `currency_recognition` | `currency` |
| Board ah read pannunga | `text_recognition` | `ocr` |
| Do not read the text; identify the currency | `currency_recognition` | `currency` |

Scene description uses the same detector and spoken object summary as object mode. Its output is limited to detected objects. Detected query language informs response language when there is no explicit preference. Document OCR language is selected separately. A matched `auto` request explicitly asking to read Tamil text selects `ta` unless the caller supplies an OCR profile.

The additive `routing` object appears on completed analysis and guidance responses:

```json
{
  "intent": "expiry_recognition",
  "selected_service": "expiry",
  "language": "ta",
  "reason": "matched_intent",
  "ambiguous": false,
  "availability": "enabled"
}
```

Reasons distinguish explicit mode, a matched intent, help, missing or unclear queries, conflicting intents, negation, and unsupported requests or languages. Unmatched paraphrases and unclear references ask for clarification. For recognized help or unsupported `auto` requests, a form can omit the image. The response uses HTTP 200 and `clarification_required`, with null `image`, `processed_size`, `quality`, and `service_result`. The more specific `routing.reason` distinguishes those outcomes from legacy clarification. Other requests still require a valid image. Disabled currency recognition remains HTTP 501 with `routing.availability: "disabled"`. A recognition failure uses the existing error envelope and `routing.availability: "unavailable"`.

The rules cover a bounded command vocabulary. Unseen paraphrases, pronunciation or transcription errors, novel transliterations, and complex negation may need rephrasing. Language identification is heuristic, especially for short or Latin-script queries. Match weights are ordinal rules with no probability interpretation. To reproduce developer-authored evaluation results, run `.venv/bin/python -m backend.evaluate_routing`. The fixture set does not establish real-user accuracy or speech accessibility.

Future callers can use `plan_route` for intent metadata, `service_enabled` for feature policy, and `execute_route` with a validated preprocessed image. The existing registry and structured service outputs remain the execution interface. No agent or network call participates in routing.

### Response and document languages

A supported `language` value takes priority. Without it, Hindi/Hinglish queries choose Hindi and Tamil/Tanglish queries choose Tamil. English, unknown, unsupported, and mixed language classifications fall back to English. Values are case-insensitive and normalized to their base codes. Invalid explicit language selections produce HTTP 422. Response language changes human-readable messages, guidance, expiry date descriptions, and warnings. Object descriptions use localized names and counts for the 80 COCO classes, while structured labels and coordinates remain canonical.

The document OCR profile normally comes from `OCR_LANGUAGES` (`en,hi` by default for existing deployments). Set the environment to `en,hi,ta` for a multilingual default once all three files are installed. For OCR or expiry requests, `ocr_languages` overrides that profile. Hinglish and Tanglish are query classifications and cannot be used as OCR codes. OCR text and region text retain the exact returned Unicode, reading order and coordinates. The backend does not translate document text. Tamil OCR may emit zero-width non-joiners.

```sh
curl -fS http://127.0.0.1:8000/api/v1/analyze \
  -F 'mode=ocr' -F 'language=ta-IN' -F 'ocr_languages=en,hi,ta' \
  -F 'image=@/path/to/label.png'
```

Example language metadata for this request:

```json
{
  "requested": "ta",
  "detected_query": "unknown",
  "response": "ta",
  "ocr_languages": ["en", "hi", "ta"]
}
```

This object appears as `language` on analysis and guidance responses. The OCR profile is reported for successful OCR and expiry analysis, and is null for other responses. Error responses retain the existing status and detail fields. Errors before the form language can be determined fall back to English.

See the [frontend integration guide](MULTILINGUAL_FRONTEND.md) for browser speech handling and reproducible OCR checks.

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

### HTTP 200 · Text recognition

```sh
curl -fS http://127.0.0.1:8000/api/v1/analyze \
  -F 'mode=ocr' -F 'image=@/path/to/text-image.png'
```

```json
{
  "status": "ok",
  "mode": "ocr",
  "image": {"width": 640, "height": 360, "format": "PNG"},
  "processed_size": {"width": 640, "height": 360},
  "quality": {"laplacian_variance": 300, "mean_brightness": 180, "warnings": []},
  "message": "Library\nआपका स्वागत है",
  "spoken_response": "Library\nआपका स्वागत है",
  "service_result": {
    "service_name": "ocr",
    "status": "ok",
    "result": {
      "text": "Library\nआपका स्वागत है",
      "regions": [
        {"text": "Library", "confidence": 0.96, "bounding_box": {"x_min": 40, "y_min": 30, "x_max": 195, "y_max": 65}},
        {"text": "आपका स्वागत है", "confidence": 0.92, "bounding_box": {"x_min": 40, "y_min": 100, "x_max": 255, "y_max": 145}}
      ],
      "image_size": {"width": 640, "height": 360},
      "languages": ["en", "hi"]
    },
    "confidence": 0.94,
    "warnings": [],
    "spoken_response": "Library\nआपका स्वागत है",
    "processing_time_ms": 205
  },
  "clarification": null
}
```

- Send `mode=ocr` or use an OCR query in `auto` mode. Display `service_result.result.text` as Unicode with line breaks. The text and regions follow the engine’s reading order. `languages` lists the configured models for the request.
- Each region is a recognized line. Its box uses the full-resolution EXIF-oriented image coordinate space from `result.image_size`. Service confidence is the mean of retained line scores. These scores are model estimates.
- Speak the top-level `spoken_response` once, including any uncertainty or photo guidance. Retained lines below 0.75 trigger the `low_text_confidence` warning. Use `quality.warnings` if rendering photo feedback separately.
- An empty result returns HTTP 200 with empty `text` and `regions`, null service confidence, and the prompt “No readable text was detected. Try moving closer or improving the lighting.”

Printed documents, signs, menus, and packaging may contain recognizable text. Small or stylized print, glare, skew, curved labels, and complex layouts can reduce accuracy or disrupt reading order. OCR preserves the recognized script and does no translation or medical interpretation.

### Indian currency recognition

Currency recognition is disabled by default. When disabled, explicit `mode=currency` and matching `auto` queries use HTTP 501, with null `service_result.result` and `confidence`. To enable a local provisional run, set `CURRENCY_ENABLED=true` before starting the backend.

| Environment variable | Default | Behavior |
| --- | --- | --- |
| `CURRENCY_ENABLED` | `false` | Enables the provisional currency service |
| `CURRENCY_MODEL_PATH` | `ml/models/currency_mobilenetv3_small.pth` | Local baseline checkpoint. Set to `ml/models/currency_mobilenetv3_small_v2_a_full.pth` for Experiment A when starting from the repository root. |
| `CURRENCY_DEVICE` | `cpu` | Set to `mps` to use Apple Metal. The service falls back to CPU if PyTorch reports MPS unavailable. |
| `CURRENCY_CONFIDENCE_THRESHOLD` | `0.90` | **Uncalibrated** minimum top-1 softmax score for provisional use |

Restart the process after changing currency settings. Each worker loads the local checkpoint on its first enabled currency request, validates its metadata and weights, and serializes calls to the cached model. The worker can handle other modes without loading currency weights. Missing or incompatible checkpoints return HTTP 500 with the warning code `currency_model_unavailable` and null prediction fields. No weights are downloaded by the service.

The service uses the training input pipeline with EXIF orientation, RGB conversion, aspect-fit resizing, centered ImageNet-mean padding, and ImageNet normalization at 224 × 224. Supported classes are ₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000, and background. A successful recognition uses provisional phrasing such as “This appears to be a 100 rupee note.” The model provides one frame-level classification. It offers no authenticity or note-count assessment.

```sh
curl -fS http://127.0.0.1:8000/api/v1/analyze \
  -F 'mode=currency' -F 'image=@/path/to/note.jpg'
```

Illustrative `service_result` inside an HTTP 200 analysis response:

```json
{
  "service_name": "currency",
  "status": "ok",
  "result": {
    "denomination": 100,
    "currency": "INR",
    "recognition_status": "recognized",
    "rejection_reason": null,
    "inference_duration_ms": 28.4
  },
  "confidence": 0.96,
  "warnings": [],
  "spoken_response": "This appears to be a 100 rupee note.",
  "processing_time_ms": 31.1
}
```

Rejections also use HTTP 200 and set `recognition_status` to `rejected`, with a null denomination. The service checks for `low_confidence` first, then `ambiguous` if the top two scores differ by less than 0.10, then `background` if the winning class is background. The margin is a provisional heuristic. The confidence field is the top-1 model score, including when a prediction is rejected. Inference timing includes currency input preparation and forward computation and excludes lazy loading and time waiting for the model lock.

Currency responses, including disabled and unavailable responses, use the resolved response language. Frontend consumers can read the top-level `spoken_response` and should check `recognition_status` before presenting a denomination.

Run a checkpoint smoke test separately from the automated suite:

```sh
CURRENCY_ENABLED=true .venv/bin/python -m backend.smoke_currency /path/to/note.jpg
```

For external sample collection and a paired baseline versus Experiment A evaluation, see the [independent camera guide](CURRENCY_CAMERA_EVALUATION.md).

### Expiry date recognition

Send `mode=expiry` or an expiry-related `auto` query. The backend runs the shared offline OCR reader once. It looks for nearby expiry, use-by, best-before, manufacturing, and packing labels. Abbreviations include `EXP`, `BB`, `MFG`, `MFD`, and `PKD`. Date labels can precede the date on the same line, follow a lone date on that line, or appear in the immediately preceding OCR region if the boxes align. Common Hindi and Tamil label phrases and month names are recognized. Dates retain their structured precision and are spoken with month names in the resolved response language.

Supported printed formats include `DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY`, `DD/MM/YY`, `MM/YYYY`, `MM/YY`, `YYYY-MM-DD`, `DD MMM YYYY`, and `MMM YYYY`. English full month names, common separators, and variable spacing are supported. If unequal day and month components are both in 1–12, the service reports both possible interpretations and withholds the selected date. Month/year forms such as `10/12` could be partial dates and are also withheld. Other two-digit years are interpreted as 2000–2099 and carry that assumption. Invalid calendar dates and suspected OCR letter/digit confusions are withheld.

Relative statements such as “Best before 6 months from manufacture” require one reliable reference date and a readable duration. The service uses calendar-month or calendar-year arithmetic for those units and moves to the target month's last day when the original day is unavailable. Day and week durations require a day-precise reference. Calculated month-only results remain month-only. The response records any calculation assumption.

| Setting | Default | Purpose |
| --- | --- | --- |
| `EXPIRY_TIMEZONE` | `Asia/Kolkata` | IANA timezone used to determine today's date |
| `EXPIRY_SOON_DAYS` | `30` | Upcoming-date window, inclusive |
| `EXPIRY_MIN_OCR_CONFIDENCE` | `0.75` | Minimum raw OCR score for involved regions after the OCR service's own filtering |

```sh
curl -fS http://127.0.0.1:8000/api/v1/analyze \
  -F 'mode=expiry' -F 'image=@/path/to/product-label.jpg'
```

Example `service_result.result` for a best-before date read on December 11, 2026:

```json
{
  "recognized_text": "BEST BEFORE 31 DECEMBER 2026",
  "candidates": [
    {
      "text": "31 DECEMBER 2026",
      "classification": "best_before",
      "normalized_date": "2026-12-31",
      "precision": "day",
      "ocr_confidence": 0.96,
      "issue": null,
      "possible_dates": [],
      "calculation_assumption": null
    }
  ],
  "classification": "best_before",
  "normalized_date": "2026-12-31",
  "precision": "day",
  "status": "expiring_soon",
  "days_remaining": 20,
  "reason": null,
  "calculation_assumption": null
}
```

HTTP 200 includes nested outcomes `expired`, `not_expired`, `expires_today`, `expiring_soon`, `unknown`, `ambiguous`, and `not_found`. For a day-precise date, `days_remaining` is signed and is zero on that day. A month-only date uses `YYYY-MM` and has null days remaining. The service only reports a past or upcoming month when the whole month supports that status, and returns `unknown` when the label gives the current month. Invalid, conflicting, and low-confidence candidates can carry a reason. A manufacturing or packing date by itself does not establish expiry. The top-level `spoken_response` asks for a clearer photo or one product when appropriate.

OCR scores are raw recognition scores. `service_result.confidence` is null because the date rules do not yield a calibrated probability. OCR may miss an entire line or confidently misread text. Curved labels, cropped dates, far-apart label blocks, and visually separate products can defeat association. Frame one product at a time. For food, best-before dates address quality. The service compares printed dates with the calendar and cannot establish whether a product is safe to consume or use. [Best-before and use-by guidance](https://www.gov.uk/understanding-food-labelling/best-before-and-use-by-dates)

To verify with the installed local OCR models:

```sh
.venv/bin/python -m backend.smoke_expiry --synthetic
.venv/bin/python -m backend.smoke_expiry /path/to/product-label.jpg --expect-date 2026-12-31
```

Future improvements include multilingual OCR, word-level label association, and evaluation on product photos with glare, curved packaging, and unfamiliar date layouts.

### HTTP 501 · Recognition placeholder

Example for a 16 × 12 black PNG sent in disabled `currency` mode. Timing varies per request.

```json
{
  "status": "not_implemented",
  "mode": "currency",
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
  "spoken_response": "Currency recognition is not available yet.",
  "service_result": {
    "service_name": "currency",
    "status": "not_implemented",
    "result": null,
    "confidence": null,
    "warnings": [
      {"code": "blurry", "message": "The image is blurry. Please hold your camera steady."},
      {"code": "too_dark", "message": "The image is too dark. Please move towards better lighting."}
    ],
    "spoken_response": "Currency recognition is not available yet.",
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
| 200 | `status: "ok"` or `status: "clarification_required"` | Object detection, OCR, currency, or expiry analysis completed, or the request needs clarification. |
| 400 | `{"status":"error","detail":"Missing boundary in multipart."}` | Multipart parsing failed. The detail varies with the parser error. |
| 413 | `{"status":"error","detail":"Image exceeds the upload size limit"}` | The image exceeds the file limit, or the request exceeds the streaming body limit with detail `Request exceeds the multipart body size limit`. |
| 415 | `{"status":"error","detail":"Supported image formats are JPEG, PNG, and WEBP"}` | Pillow identified an unsupported format. |
| 422 | `{"status":"error","detail":"image: Field required"}` | Invalid fields or image, including invalid mode, empty or unreadable images, or excessive dimensions. The detail varies with the error. |
| 500 | Analysis response with `status: "error"` | Recognition service failure. Metadata and quality remain available. |
| 501 | Analysis response with `status: "not_implemented"` | Recognition placeholder or currency recognition disabled. |

For a handled service failure, the analysis response has the same fields as the 501 example. Its `status` and `service_result.status` are both `error`, `clarification` is `null`, and the result and confidence are `null`. If a service throws, the nested warning code is `service_error` and the top-level `message` and `spoken_response` are both “I couldn't analyze the image right now. Please try again.” Keep a generic fallback for network failures and error responses outside this JSON contract.

### Upload limits and CORS

- The server validates the bytes with Pillow. The filename and declared MIME type can differ from the detected format. Unknown or corrupt bytes can produce HTTP 422, while a recognized unsupported format such as GIF produces HTTP 415.
- The image file limit defaults to 10 MiB (10,485,760 bytes), configurable with `MAX_UPLOAD_BYTES`. The server checks the file size before decoding and stops reading the multipart request if its total size exceeds the file limit plus 2 MiB and 16 KiB for form fields and framing. The request may contain one file and up to four text fields. Source images must be 1–4,096 pixels per side. Uploads use temporary spooling and are discarded after the request.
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

Image upload, content validation, EXIF correction, RGB conversion, downscaling, quality feedback, deterministic routing, YOLO11n object detection, and English, Hindi, and Tamil OCR are implemented. Provisional currency recognition is available behind a default-off setting. Offline expiry date recognition is implemented. Independent currency camera evaluation and LLM agent integration are pending. The quality thresholds are initial heuristics awaiting calibration.
