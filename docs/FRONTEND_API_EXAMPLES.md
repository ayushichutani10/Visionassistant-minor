# Verified API examples

The requests below were exercised with the live loopback backend, except for the two explicitly isolated cases. OCR and expiry use generated fixtures, currency uses a synthetic non-banknote, and object and scene use the approved Ultralytics bus photograph. The outputs are excerpts from the actual responses. The full field reference is in the [API contract](API_CONTRACT.md).

Generate fixtures using the [multilingual guide](MULTILINGUAL_FRONTEND.md). Set `fixture_dir` to their directory, `bus_image` to the sample in the API contract and `synthetic_non_banknote` to a local synthetic image (for example a plain white PNG). For exact repetition of the observed currency result use the team's smoke fixture and baseline checkpoint.

```sh
endpoint=http://127.0.0.1:8000/api/v1/analyze
curl -sS "$endpoint" -F "image=@$bus_image" -F mode=object
curl -sS "$endpoint" -F "image=@$bus_image" -F 'query=Describe this scene'
curl -sS "$endpoint" -F "image=@$fixture_dir/english.png" -F mode=ocr -F language=en-IN -F ocr_languages=en
curl -sS "$endpoint" -F "image=@$fixture_dir/hindi.png" -F mode=ocr -F language=hi-IN -F ocr_languages=hi
curl -sS "$endpoint" -F "image=@$fixture_dir/tamil.png" -F mode=ocr -F language=ta-IN -F ocr_languages=ta
curl -sS "$endpoint" -F "image=@$fixture_dir/mixed.png" -F mode=ocr -F language=ta-IN -F ocr_languages=en,hi,ta
curl -sS "$endpoint" -F "image=@$fixture_dir/tamil_expiry.png" -F mode=expiry -F language=ta-IN -F ocr_languages=ta
curl -sS "$endpoint" -F "image=@$fixture_dir/tamil.png" -F 'query=தமிழ் எழுத்தைப் படி' -F language=hi-IN
curl -sS "$endpoint" -F "image=@$fixture_dir/english.png" -F 'query=What about this?'
curl -sS "$endpoint" -F 'query=Tell me a joke'
curl -sS "$endpoint" -F "image=@$synthetic_non_banknote" -F mode=currency
printf 'invalid' | curl -sS "$endpoint" -F 'image=@-;filename=invalid.png' -F mode=ocr
```

For an isolated enabled currency request, use the in-process smoke command below. Leave the live server and `.env` disabled.

```sh
CURRENCY_ENABLED=true CURRENCY_DEVICE=cpu .venv/bin/python -m backend.smoke_currency "$synthetic_non_banknote"
```

To exercise an isolated service failure without disturbing installed models, start the OCR smoke client with a newly created empty model directory. The smoke helper prints the handled HTTP 500 response and then exits nonzero because OCR could not complete.

```sh
empty_ocr_dir="$(mktemp -d)"
OCR_MODEL_DIR="$empty_ocr_dir" OCR_LANGUAGES=ta .venv/bin/python -m backend.smoke_ocr "$fixture_dir/tamil.png"
rmdir "$empty_ocr_dir"
```

## Captured results

| Case | HTTP | Selected observed output |
| --- | ---: | --- |
| Object | 200 | ok · explicit_mode · 5 detections · first label bus |
| Scene | 200 | ok · matched_intent · 5 detections · first label bus |
| English | 200 | ok · explicit_mode · Welcome to the library / Please keep quiet |
| Hindi | 200 | ok · explicit_mode · नमस्ते दुनिया / आपका स्वागत है |
| Tamil | 200 | ok · explicit_mode · வணக்கம்‌ உலகம்‌ / தமிழ்‌ மொழி |
| Mixed | 200 | ok · explicit_mode · Welcome to the library / आपका स्वागत है / வணக்கம்‌ உலகம்‌ |
| Expiry | 200 | ok · explicit_mode · 2030-12-31 |
| Auto | 200 | ok · matched_intent · வணக்கம்‌ உலகம்‌ / தமிழ்‌ மொழி |
| Ambiguous | 200 | clarification_required · unclear_query · ambiguous_query |
| Unsupported | 200 | clarification_required · unsupported_request · ambiguous_query |
| Disabled currency | 501 | not_implemented · explicit_mode · disabled |
| Invalid | 422 | error · Image content is invalid or corrupted |
| Provisional currency | 200 | ok · explicit_mode · background |
| Missing weights | 500 | error · explicit_mode · ocr_weights_unavailable |

### Auto response excerpt

```json
{
  "status": "ok",
  "spoken_response": "வணக்கம்‌ உலகம்‌\nதமிழ்‌ மொழி\nतस्वीर बहुत उजली है। सीधी रोशनी से दूर जाएँ।",
  "language": {
    "requested": "hi",
    "detected_query": "ta",
    "response": "hi",
    "ocr_languages": [
      "ta"
    ]
  },
  "routing": {
    "intent": "text_recognition",
    "selected_service": "ocr",
    "reason": "matched_intent",
    "availability": "enabled"
  },
  "service_result": {
    "service_name": "ocr",
    "status": "ok",
    "result": {
      "text": "வணக்கம்‌ உலகம்‌\nதமிழ்‌ மொழி",
      "languages": [
        "ta"
      ]
    }
  }
}
```

### Unsupported response excerpt

```json
{
  "status": "clarification_required",
  "mode": "auto",
  "spoken_response": "I cannot perform that task. Please choose one task. I can read text, identify currency, check an expiry date, or identify objects.",
  "language": {
    "requested": null,
    "detected_query": "en",
    "response": "en",
    "ocr_languages": null
  },
  "routing": {
    "intent": "unsupported",
    "selected_service": null,
    "reason": "unsupported_request",
    "availability": "not_applicable"
  },
  "clarification": {
    "reason": "ambiguous_query"
  }
}
```

### Disabled currency response excerpt

```json
{
  "status": "not_implemented",
  "mode": "currency",
  "spoken_response": "Currency recognition is not available yet.",
  "language": {
    "requested": null,
    "detected_query": "unknown",
    "response": "en",
    "ocr_languages": null
  },
  "routing": {
    "intent": "currency_recognition",
    "selected_service": "currency",
    "reason": "explicit_mode",
    "availability": "disabled"
  },
  "service_result": {
    "service_name": "currency",
    "status": "not_implemented",
    "result": null
  }
}
```

### Provisional currency response excerpt

```json
{
  "status": "ok",
  "mode": "currency",
  "spoken_response": "I couldn't find an Indian banknote in the image.",
  "language": {
    "requested": null,
    "detected_query": "unknown",
    "response": "en",
    "ocr_languages": null
  },
  "routing": {
    "intent": "currency_recognition",
    "selected_service": "currency",
    "reason": "explicit_mode",
    "availability": "enabled"
  },
  "service_result": {
    "service_name": "currency",
    "status": "ok",
    "result": {
      "denomination": null,
      "currency": "INR",
      "recognition_status": "rejected",
      "rejection_reason": "background",
      "inference_duration_ms": 77.73595792241395
    }
  }
}
```

### Invalid response excerpt

```json
{
  "status": "error",
  "detail": "Image content is invalid or corrupted"
}
```

### Missing weights response excerpt

```json
{
  "status": "error",
  "spoken_response": "தேர்ந்தெடுத்த மொழிக்கான உரை அங்கீகாரக் கோப்பு நிறுவப்படவில்லை.",
  "language": {
    "requested": "ta",
    "detected_query": "unknown",
    "response": "ta",
    "ocr_languages": null
  },
  "routing": {
    "intent": "text_recognition",
    "selected_service": "ocr",
    "reason": "explicit_mode",
    "availability": "unavailable"
  },
  "service_result": {
    "service_name": "ocr",
    "status": "error",
    "result": null,
    "warnings": [
      {
        "code": "ocr_weights_unavailable",
        "message": "தேர்ந்தெடுத்த மொழிக்கான உரை அங்கீகாரக் கோப்பு நிறுவப்படவில்லை."
      }
    ]
  }
}
```
