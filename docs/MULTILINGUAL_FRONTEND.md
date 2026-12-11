# Multilingual frontend integration

Start with the [frontend integration handover](FRONTEND_INTEGRATION.md) for application setup and accessible response handling.

1. Include the user's preferred response language as the multipart `language` field. The API accepts `en`, `hi`, `ta` and their `-IN` variants. Read `language.response` for the resolved language and `routing.language` for the query classification. The latter can be Hinglish, Tanglish, mixed, or unknown.
2. For OCR and expiry, send an `ocr_languages` list based on the document, such as `ta` or `en,hi,ta`. This choice is independent of the user's response language. Configure the server default profile when mixed-script OCR is needed without a client selection.
3. Display or speak `spoken_response` once. Use the canonical nested fields for logic and overlays. For OCR, `service_result.result.text` and region text retain their source scripts. The response language describes the localized prompts, so a mixed OCR passage may require separate script-aware speech handling. The API provides no translated document text.
4. Handle `clarification_required`, HTTP 501 for disabled currency, and HTTP 500 for a recognition failure. If an OCR model is missing, display or speak the returned localized message and keep the chosen OCR language visible so the user can correct the request.
5. Keep a typed-command alternative. Browser speech recognition support varies and may use a browser-vendor server. Browser text-to-speech voices depend on the device. Map the base response code to `en-IN`, `hi-IN`, or `ta-IN` when supported, inspect `speechSynthesis.getVoices()`, and handle a missing matching voice. Test this on the target browser and operating system before claiming end-to-end speech accessibility. [MDN speech recognition](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition) · [MDN speech synthesis voices](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis/getVoices)

## Backend verification

Install the three local weights as described in the [API contract](API_CONTRACT.md). On macOS, Core Text shapes the generated Tamil and Hindi fixtures using installed system fonts:

```sh
fixture_dir="$(mktemp -d)"
swift backend/fixtures/generate_multilingual_ocr.swift "$fixture_dir"
.venv/bin/python -m backend.smoke_multilingual_ocr "$fixture_dir" --repetitions 5
```

The runner compares exact and visible text, with visible comparisons ignoring Tamil's OCR-emitted zero-width non-joiners. It reports warm service-time medians for each profile. Rendered fixtures exercise the pipeline and cannot establish accuracy on photographed labels. Object display names and templates have automated coverage checks and await native-speaker review.
