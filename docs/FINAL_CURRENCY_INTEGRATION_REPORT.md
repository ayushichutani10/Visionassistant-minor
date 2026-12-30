# VisionAssistant — Final Controlled Currency Recognition Integration Report

**Target Branch:** `feat/full-integration` (`Visionassistant-integration` worktree)  
**Source Currency Branch / Commit:** `feat/currency-recognition` (`2f7683ce6ef7d6e1660736fe2879059af9e89e58`)  
**Default Committed Runtime State:** **`CURRENCY_ENABLED=false`** *(strictly preserved — NOT enabled for unsupervised production use)*  
**Live Controlled Demo State:** Running explicitly via `./scripts/start_visionassistant.sh --tailscale --currency-demo` on Apple Silicon MacBook Air M4 behind private Tailscale HTTPS (`https://ayushis-macbook-air.tail68ec8c.ts.net`)

---

## 1. Integrated Model Details

| Property | Verified Value |
| --- | --- |
| **Local Checkpoint Path (gitignored via `*.pth`)** | `ml/models/currency_selected_v3_calibrated.pth` |
| **Architecture** | `torchvision.efficientnet_b0` (7-class head) |
| **SHA-256 Checksum (Verified in Target Worktree)** | `fcae37654b1c2fc26ea4a5e65fedf416ff052e29746b3026de0ff3f1261e4fa2` |
| **File Size** | `16,353,919 bytes` (`15.60 MiB`) |
| **Calibration Temperature** | `T = 0.5806` (fitted strictly on 175-image `calibration.csv`, ECE `0.0613 -> 0.0313`) |
| **Supported Denominations** | `₹10`, `₹20`, `₹50`, `₹100`, `₹200`, `₹500` + `background` |
| **Unsupported / Excluded Denomination** | Withdrawn `₹2000` (excluded from active classes; safely rejected if emitted by any legacy checkpoint) |
| **Security & Safety Controls** | Strict `torch.load(..., weights_only=True, map_location="cpu")`, architecture allowlist (`mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_b0`), finite positive temperature validation, `CURRENCY_CONFIDENCE_THRESHOLD=0.90`, `AMBIGUITY_MARGIN=0.10`, `MAX_NORMALIZED_ENTROPY=0.55`, VLM override strictly blocked |

---

## 2. Exact Runtime Configuration & Startup Commands

### Committed Safe Default (Normal Application Mode — `CURRENCY_ENABLED=false`)
```bash
# Stop any running instance
./scripts/stop_visionassistant.sh

# Normal local mode (currency disabled by default)
./scripts/start_visionassistant.sh

# Normal mode with private Tailscale HTTPS (currency disabled by default)
./scripts/start_visionassistant.sh --tailscale
```

### Explicit Controlled Experimental Currency Demo Mode (`CURRENCY_ENABLED=true`, `thr=0.90`)
```bash
# Stop any running instance
./scripts/stop_visionassistant.sh

# Local controlled currency demo mode
./scripts/start_visionassistant.sh --currency-demo

# Controlled currency demo mode with private Tailscale HTTPS for physical iPhone 16 testing
./scripts/start_visionassistant.sh --tailscale --currency-demo
```

**Environment Variables Applied by `--currency-demo`:**
```dotenv
CURRENCY_ENABLED=true
CURRENCY_MODEL_PATH=ml/models/currency_selected_v3_calibrated.pth
CURRENCY_DEVICE=mps
CURRENCY_CONFIDENCE_THRESHOLD=0.90
AGENT_ENABLED=true
AGENT_CLOUD_ALLOWED=false
```

---

## 3. Architecture & UX Changes Implemented

1. **Currency Inference Service (`backend/app/services/currency_model.py`, `backend/app/services/currency.py`, `backend/app/config.py`, `backend/app/main.py`):**
   - Synced allowlisted multi-architecture `weights_only=True` loader, temperature validation, normalized-entropy abstention guard (`MAX_NORMALIZED_ENTROPY = 0.55`), and optional startup warm-up (`currency.warmup()`, runs ONLY when `CURRENCY_ENABLED=true`).
   - Preserved `CURRENCY_ENABLED=false` as the strict default and kept `/health/ready` schema 100% backward-compatible.
2. **Multilingual Natural-Language & LangGraph Agent Routing (`backend/app/services/query_rules.py`, `query_intents.py`, `backend/app/agent/graph.py`, `tools/vision.py`, `execution_models.py`, `responses.py`, `api_models.py`, `api.py`):**
   - Expanded live `A22_LANGUAGE_RULES` (without altering frozen G2.2 rules) so English, Hindi, Tamil, Hinglish, and Tanglish currency questions (`"What note is this?"`, `"How much money am I holding?"`, `"Identify this currency."`, `"Is this a 100 rupee note?"`, `"Which denomination is this?"`, `"What is the value of this note?"`, `"Yeh kitne ka note hai?"`, `"Mere haath mein kitne ka note hai?"`, `"Hey Vision, which note am I holding?"`, `"Idhu evvalavu roobai nottu?"`) route deterministically to `currency_recognition` without conflicting with generic hand/scene queries or mis-detecting English `"100 rupee note"` as Tanglish.
   - Kept `EXECUTABLE_TOOLS` / `AVAILABLE_TOOLS` and cloud planners untouched; when `CURRENCY_ENABLED=false`, currency remains `unsupported` and `/api/v1/agent/capabilities` returns `currency: false`.
   - When `CURRENCY_ENABLED=true`, LangGraph executes `recognize_currency` locally via the calibrated classifier, sets `capabilities.currency = true`, returns localized EN/HI/TA `CurrencyObservation` results, and **strictly prevents VLM invocation or override on classifier abstentions**.
3. **Blind-First Currency Experience & PWA Cache Update (`frontend/assistant.mjs`, `frontend/sw.js`, `backend/app/language.py`):**
   - Audible pre-capture guidance in EN/HI/TA: `"Let me check. Please hold one note in front of the camera."`
   - Audible post-capture feedback: `"Photo captured. Checking the denomination."`
   - Calibrated hedged recognition: `"This appears to be a {denomination} rupee note."`
   - Safe abstention prompts: `"I couldn't identify the note confidently. Please unfold it and try again."` and `"I couldn't detect a currency note clearly."` (localized in EN/HI/TA; zero counterfeit/authenticity claims).
   - Clear experimental capability disclosure (`"Currency (Experimental)"`) in backend status & capability notes.
   - Bumped service worker cache to `visionassistant-shell-v3` in `frontend/sw.js` so installed iPhone PWAs fetch the updated UI cleanly.

---

## 4. Automated Test Results & Real-Model Verification

### 4.1 Automated Regression Suites (Zero Failures)
| Suite | Result | Notes |
| --- | --- | --- |
| **Full Backend + Agent + Currency Suite (`pytest -q backend/tests`)** | **`1,435 passed`** (`10.27s`) | Includes new `test_currency.py` v3 checks + `test_currency_agent_integration.py` (20+ currency routing, disabled-default, VLM non-override, and capability tests). |
| **Core-Only Backend Suite (`pytest -q backend/tests --ignore=backend/tests/agent`)** | **`301 passed`** (`2.36s`) | Subset of full backend suite (verified independently; not double-counted). |
| **Full Frontend & PWA Suite (`node --experimental-vm-modules --test frontend/tests/*.test.mjs`)** | **`138 passed`** (`0.77s`) | Includes iOS reliability, PWA `visionassistant-shell-v3`, and blind-first currency UX tests. |
| **Unique Automated Tests Passing** | **`1,573 passed` (`0` failed)** | `1,435` backend/agent + `138` frontend/PWA. |

### 4.2 Real-Model End-to-End Verification Through Integrated LangGraph Agent (`thr = 0.90`, M4 MPS)
Executed against the actual calibrated `ml/models/currency_selected_v3_calibrated.pth` checkpoint and frozen authorized fixtures (`camera_holdout`, `test_v2`, `stress_unsupported_2000`, `stress_multinote`):

| Scenario | Verified Outcome (`thr = 0.90`) | Actual Latency (M4 MPS) |
| --- | --- | ---: |
| **All 6 Supported Denominations (`camera_holdout`, 153 real iPhone photos)** | **All 6 denominations recognized accurately:** `₹10` (`3/3` acc), `₹20` (`3/3` acc), `₹50` (`4/4` acc), `₹100` (`10/10` acc), `₹200` (`37/40` acc), `₹500` (`29/30` acc) -> **`86/90` (`95.56%`) accepted accuracy**, `63` safely abstained. | `14.7 – 26.0 ms` |
| **Front & Back Views (real holdout)** | Front (`0.9986`) and back (`0.9433`) both recognized cleanly. | `23.8 – 24.0 ms` |
| **Folded & Cropped Notes (real holdout)** | Low-confidence folded/cropped samples safely abstained (`"Please unfold it and try again."`); overall holdout accepted acc at `0.85`: folded `93.75%`, cropped `92.31%`. | `22.6 – 23.5 ms` |
| **Rotated (`90° / 180° / 270°`) & Poor Lighting (`0.45×`)** | All 4 recognized `₹100` (`0.9938 – 0.9997` confidence), English `"Is this a 100 rupee note?"` responded in English. | `12.4 – 22.9 ms` |
| **Multilingual Queries (HI, Hinglish, TA, Tanglish)** | `"यह कितने का नोट है?"`, `"Mere haath mein kitne ka note hai?"` -> Hindi spoken output; `"இது எத்தனை ரூபாய் நோட்டு?"`, `"Idhu evvalavu roobai nottu?"` -> Tamil spoken output. | `11.8 – 22.5 ms` |
| **Non-Currency Backgrounds (`test_v2`, all 60 negatives)** | **`60 / 60` (`100%`) safely rejected** (`0` false accepts). | `~20 ms` |
| **Withdrawn `₹2000` Stress Set (`stress_unsupported_2000`, all 63)** | **`48 / 63` (`76.19%`) safely abstained**; `15 / 63` false-accepted (`13` as lavender `₹100`, `2` as `₹20`) — documented limitation. | `~20 ms` |
| **Mixed Multi-Note Stress Set (`stress_multinote`, `n = 2`)** | `0 / 2` abstained (single-label classifier locks onto dominant bill) — documented limitation. | `23.1 – 24.3 ms` |
| **Empty Hands / Wallets / Receipts / Cards (Physical Camera)** | **Not yet present in local authorized datasets (`0` self-captured physical background photos).** Not fabricated; must be tested on physical iPhone 16 below. | N/A |

### 4.3 Live Tailscale HTTPS Same-Origin Proxy Verification (`https://ayushis-macbook-air.tail68ec8c.ts.net`)
- `GET /health/ready` -> `200 OK` (`ready=true`, `detector_warmed=true`, `ocr_reader_warmed=true`, `agent_enabled=true`)
- `GET /api/v1/agent/capabilities` -> `200 OK` (`currency=true`, `vlm_enabled=true`, `vlm_model="qwen2.5vl:3b"`, `cloud_planning=false`)
- `GET /sw.js` -> `200 OK`, verified `SHELL_CACHE = "visionassistant-shell-v3"`
- `POST /api/v1/agent/analyze` (`"Hey Vision, which note am I holding?"`, real held-out `₹100` photo, Tailscale `Origin`) -> `200 OK` in **`167.4 ms`** round-trip (`22.9 ms` inference), `"This appears to be a 100 rupee note."` (`conf=0.9997`)
- `POST /api/v1/agent/analyze` (`"Yeh kitne ka note hai?"`, real held-out `background` photo, Tailscale `Origin`) -> `200 OK` in **`25.9 ms`** round-trip, `status="no_result"`, `"तस्वीर में कोई भारतीय नोट स्पष्ट रूप से नहीं मिला।"`
- `POST /api/v1/analyze` (`mode="currency"`, `language="ta"`) -> `200 OK` in **`39.2 ms`** round-trip, `"இது 100 ரூபாய் நோட்டு போலத் தெரிகிறது."`

---

## 5. Known Limitations (Honest Scope Boundary)

1. **Experimental Feature — Not Certified for Unsupervised Production:** Committed defaults keep `CURRENCY_ENABLED=false`.
2. **No Counterfeit Detection:** Denomination classification only; never verifies security features or note authenticity.
3. **Single-Note Assumption:** Cannot count multiple bills or reliably warn when two different denominations appear together.
4. **Withdrawn `₹2000` Exclusion:** `₹2000` is unsupported and may still false-accept as `₹100` (`13/63` on static OOD stress set at `thr=0.90`).
5. **Physical Background Negatives Gap:** `0` self-captured physical-camera background negatives (empty hands, wallets, receipts, cards) have been collected yet.
6. **Sparse Physical Low-Denomination & Old-Series Coverage:** Physical holdout has small counts for `₹10` (8), `₹20` (4), `₹50` (5), and `0` pre-2016 old-series physical notes.

---

## 6. Physical iPhone 16 Test Checklist (Manual QA Required by Ayushi)

*First, refresh the installed PWA once so `visionassistant-shell-v3` activates (close the PWA from App Switcher and reopen, or reload `https://ayushis-macbook-air.tail68ec8c.ts.net/` in Safari).*

| # | Test Scenario | Spoken Query / Action | Expected Accessible Behaviour | Pass / Fail |
| --- | --- | --- | --- | --- |
| 1 | PWA & capability check | Open PWA / Siri shortcut | Status badge shows `Currency (Experimental)` and `Audio ready`. | [ ] |
| 2 | English single note (`₹10`–`₹500`) | `"Hey Vision, which note am I holding?"` | Speaks `"Let me check. Please hold one note in front of the camera."` -> `"Photo captured. Checking the denomination."` -> `"This appears to be a <X> rupee note."` | [ ] |
| 3 | Hinglish query | `"Yeh kitne ka note hai?"` / `"Mere haath mein kitne ka note hai?"` | Responds in Hindi with denomination or safe unfold prompt. | [ ] |
| 4 | Confirmation query | `"Is this a 100 rupee note?"` | Responds in English (not Tamil) with classifier output, never VLM guess. | [ ] |
| 5 | Folded / partially hidden note | Hold folded note in hand | Either recognizes accurately or safely abstains (`"Please unfold it and try again."`). | [ ] |
| 6 | Empty hand / wallet / receipt / card | Point camera at empty hand, wallet, receipt, or debit card and ask `"What note is this?"` | Safely rejects (`"I couldn't detect a currency note clearly."`) without guessing a denomination. | [ ] |
| 7 | Non-currency regression check | Hold a pen and ask `"Hey Vision, what is in my hand?"` | Routes to object-in-hand / VLM and identifies the pen normally. | [ ] |
| 8 | OCR & Expiry regression check | Point at medicine/food label and ask `"Read this label"` / `"Is this expired?"` | OCR and expiry work identically to before. | [ ] |
| 9 | Low-light / covered lens | Cover camera lens and ask `"What note is this?"` | Audible framing/lighting guidance without hanging. | [ ] |
| 10 | Normal-mode safety check | Restart with `./scripts/stop_visionassistant.sh && ./scripts/start_visionassistant.sh --tailscale` | `/api/v1/agent/capabilities` shows `currency: false` and currency asks return disabled message. | [ ] |
