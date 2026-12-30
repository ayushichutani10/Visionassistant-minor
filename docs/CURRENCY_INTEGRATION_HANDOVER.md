# VisionAssistant — Currency Recognition Integration Handover

**Source Branch:** `feat/currency-recognition` (`Visionassistant-currency` worktree)  
**Target Branch (for future controlled integration):** `feat/full-integration` (`Visionassistant-integration` worktree)  
**Default Activation Policy:** **`CURRENCY_ENABLED=false`** *(must remain disabled by default until physical-device QA and background-negative blockers in `docs/FINAL_CURRENCY_READINESS_REPORT.md` are resolved).*

---

## 1. Model Artifact & Provenance

| Property | Value |
| --- | --- |
| **Local Checkpoint Path (gitignored)** | `ml/models/currency_selected_v3_calibrated.pth` |
| **Architecture** | `torchvision.efficientnet_b0` (7-class head) |
| **Classes (`class_to_index`)** | `{"10": 0, "20": 1, "50": 2, "100": 3, "200": 4, "500": 5, "background": 6}` |
| **Excluded Denomination** | `2000` (withdrawn; rejected safely if any legacy checkpoint outputs `"2000"`) |
| **Input Policy** | `EXIF transpose, RGB, aspect-fit and centered ImageNet-mean padding` (`224×224`, ImageNet `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`) |
| **Calibration Temperature** | `T = 0.5806` (fitted on frozen 175-image `calibration.csv`) |
| **File Size** | `16,353,919 bytes` (`15.60 MiB`) |
| **SHA-256 Checksum** | `fcae37654b1c2fc26ea4a5e65fedf416ff052e29746b3026de0ff3f1261e4fa2` |
| **Redistribution Note** | Trained locally using self-captured private photographs + CC0/research datasets. **Do NOT commit `.pth` weights or raw currency photographs to Git.** |

---

## 2. Runtime Dependencies

Exact versions verified on Apple Silicon MacBook Air M4:
- `torch` (`>= 2.4`, verified `2.15.0` with MPS + CPU fallback)
- `torchvision` (`>= 0.19`, verified `0.29.2`)
- `Pillow` (`>= 10.0`, verified `13.0.0`)
- Standard backend stack (`fastapi`, `pydantic`, `python-dotenv`)

No additional cloud APIs, external OCR engines, or VLM calls are required for currency inference.

---

## 3. Exact Files to Sync into `feat/full-integration`

When ready for controlled opt-in integration, sync only these 3 tracked files from `feat/currency-recognition` (zero API-breaking changes):

1. **`backend/app/services/currency_model.py`**
   - Adds allowlisted multi-architecture loading (`SUPPORTED_ARCHITECTURES = {"torchvision.mobilenet_v3_small", "torchvision.mobilenet_v3_large", "torchvision.efficientnet_b0"}`) with strict `torch.load(..., weights_only=True, map_location="cpu")` and metadata validation.
   - Adds `normalized_entropy: float = 0.0` to `Prediction`.
   - Retains full backward compatibility with both 7-class (`ACTIVE_CLASSES`) and legacy 8-class (`LEGACY_CLASSES`) checkpoints.
2. **`backend/app/services/currency.py`**
   - Adds `MAX_NORMALIZED_ENTROPY = 0.55` safe abstention guard alongside `confidence < threshold`, `(top1 - top2) < AMBIGUITY_MARGIN (0.10)`, `label == "background"`, and `label not in SUPPORTED_DENOMINATIONS`.
   - Preserves `CURRENCY_ENABLED=false` default and exact `ServiceResult` / `CurrencyResult` contract.
3. **`backend/tests/test_currency.py`**
   - Adds regression tests for `mobilenet_v3_large` and `efficientnet_b0` checkpoints, unallowlisted architecture rejection, high-entropy abstention, and non-counterfeit EN/HI/TA message assertions.

Then copy the local gitignored checkpoint to the target worktree's `ml/models/currency_selected_v3_calibrated.pth` and verify its SHA-256:
```bash
shasum -a 256 ml/models/currency_selected_v3_calibrated.pth
# Expected: fcae37654b1c2fc26ea4a5e65fedf416ff052e29746b3026de0ff3f1261e4fa2
```

---

## 4. Environment Configuration

### Default (Production / Safe Shipping Default)
```dotenv
CURRENCY_ENABLED=false
```
When disabled:
- Zero PyTorch currency model is loaded into memory.
- `POST /api/v1/analyze` with `mode=currency` (or currency query intent) returns HTTP `501` with `status: "not_implemented"` and localized message (`"Currency recognition is not available yet."`).

### Controlled Opt-In Evaluation Configuration (Local MacBook Air M4 / Private Tailscale QA)
```dotenv
CURRENCY_ENABLED=true
CURRENCY_MODEL_PATH=ml/models/currency_selected_v3_calibrated.pth
CURRENCY_DEVICE=mps
CURRENCY_CONFIDENCE_THRESHOLD=0.90
```
- Use `CURRENCY_DEVICE=cpu` on non-Apple-Silicon hosts (`88.9 ms` median latency, `381.7 MiB` peak RSS).
- Use `CURRENCY_CONFIDENCE_THRESHOLD=0.95` for stricter precision (`98.72%` accepted accuracy on real camera holdout, `85.71%` `₹2000` abstention, at `51.0%` coverage).

---

## 5. FastAPI API Contract (`POST /api/v1/analyze`)

Unchanged from existing `VisionAssistant` backend contract (`backend/app/schemas.py`):

- **Request (`multipart/form-data`):**
  - `image`: JPEG / PNG / WEBP file (max `MAX_UPLOAD_BYTES`, default `10 MiB`)
  - `mode`: `"currency"` or `"auto"` (with natural EN/HI/TA/Hinglish/Tanglish currency query)
  - `query`: optional text query (e.g., `"Which note is this?"`, `"Yeh kitne ka note hai?"`, `"Idhu evvalavu roobai nottu?"`)
  - `language`: optional `"en"`, `"hi"`, or `"ta"`
- **Success Response (`200 OK`, Recognized):**
```json
{
  "status": "ok",
  "mode": "currency",
  "spoken_response": "This appears to be a 100 rupee note.",
  "service_result": {
    "service_name": "currency",
    "status": "ok",
    "confidence": 0.9996,
    "result": {
      "denomination": 100,
      "currency": "INR",
      "recognition_status": "recognized",
      "rejection_reason": null,
      "inference_duration_ms": 18.9
    }
  }
}
```
- **Success Response (`200 OK`, Safe Abstention):**
  - `result.denomination`: `null`
  - `result.recognition_status`: `"rejected"`
  - `result.rejection_reason`: `"background"` | `"low_confidence"` | `"ambiguous"`
- **Model File Missing/Corrupt (`500`):**
  - `service_result.status`: `"error"`, warning code `"currency_model_unavailable"`, `spoken_response`: `"Currency recognition is temporarily unavailable."`

---

## 6. Accessibility & Multilingual Spoken Behaviour

Localized templates in `backend/app/language.py` (`CURRENCY_MESSAGES`):

| Outcome | English (`en`) | Hindi (`hi`) | Tamil (`ta`) |
| --- | --- | --- | --- |
| `recognized` | `This appears to be a {denomination} rupee note.` | `यह {denomination} रुपये का नोट लगता है।` | `இது {denomination} ரூபாய் நோட்டு போலத் தெரிகிறது.` |
| `background` | `I couldn't find an Indian banknote in the image.` | `तस्वीर में मुझे कोई भारतीय नोट नहीं मिला।` | `படத்தில் இந்திய ரூபாய் நோட்டு எதுவும் தெரியவில்லை.` |
| `low_confidence` | `I couldn't read the denomination confidently. Try showing one whole note in better light.` | `मैं नोट का मूल्य पक्के तौर पर नहीं पढ़ सका। बेहतर रोशनी में एक पूरा नोट दिखाएँ।` | `நோட்டின் மதிப்பை உறுதியாகப் படிக்க முடியவில்லை. நல்ல வெளிச்சத்தில் ஒரு முழு நோட்டைக் காட்டுங்கள்.` |
| `ambiguous` | `I couldn't distinguish the denomination. Try a clearer photo of one whole note.` | `मैं नोट का मूल्य तय नहीं कर सका। एक पूरे नोट की साफ़ तस्वीर लें।` | `நோட்டின் மதிப்பைத் தீர்மானிக்க முடியவில்லை. ஒரு முழு நோட்டைத் தெளிவாகப் படம் எடுங்கள்.` |

**Mandatory Accessibility Rules:**
- Always hedge recognized responses (`"appears to be"`) — never assert counterfeit authenticity or legal tender status.
- Always instruct the user to show **one whole note** in good lighting on abstention.
- Pair with existing camera framing guidance (blur / dark / bright / partial-visibility prompts) before accepting live phone frames.

---

## 7. Verification Commands After Syncing into Integration

```bash
# 1. Verify default-disabled regression tests
pytest -q backend/tests/test_currency.py

# 2. Verify checkpoint checksum matches handover
shasum -a 256 ml/models/currency_selected_v3_calibrated.pth

# 3. Verify opt-in local smoke test (without changing default .env)
CURRENCY_ENABLED=true \
CURRENCY_MODEL_PATH=ml/models/currency_selected_v3_calibrated.pth \
CURRENCY_DEVICE=mps \
CURRENCY_CONFIDENCE_THRESHOLD=0.90 \
pytest -q backend/tests/test_currency.py
```
