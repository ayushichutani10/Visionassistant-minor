# VisionAssistant — Final Product Readiness Report

- **Integration Branch:** `feat/full-integration` (descended cleanly from `origin/main` @ `f3e2fe4`)
- **Verified Hardware:** Apple Silicon MacBook Air M4 (16 GB unified memory, macOS arm64)
- **Default Privacy & Safety Locks:** `CURRENCY_ENABLED=false`, `AGENT_CLOUD_ALLOWED=false`, `AGENT_PRIVACY_APPROVED=false`, `AGENT_TRACING_DISABLED=true`, loopback-only Ollama (`127.0.0.1:11434`).

---

## 1. Acceptance Gate Verdict Matrix

| Category | Verdict | Evidence Summary |
|---|---|---|
| **Core Backend & Agent API (`15/15` routes)** | **PASS** | `1,410` backend/agent tests + `296` independent core-only tests (`0` failures); real-model M4 runtime verified. |
| **Frontend Companion, PWA & Shortcuts** | **PASS** | `132` frontend/PWA/companion tests (`0` failures); PNG icons, `sw.js` privacy invariants, `/voice` route, and same-origin proxy verified. |
| **Real-Model M4 Inference & Performance** | **PASS** | Warmup `1.57 s`, RSS `592 MiB`, YOLO `22.3 ms`, OCR EN/HI `23–70 ms`, Expiry `37.9 ms`, Guidance `3.8 ms`, Observe `25.6 ms`, VLM `qwen2.5vl:3b` SSE streaming verified, `faster-whisper` local STT verified. |
| **Security & Privacy Audit** | **PASS** | Zero tracked secrets/env/models/private photos, zero `/Users/` leaks, EXIF stripped, memory-only sessions, `sw.js` strictly bypasses `/api/*`, `/health*`, and `Authorization`. |
| **Private Mobile HTTPS Deployment** | **CONDITIONAL PASS** | Same-origin reverse proxy (`serve_frontend.py --proxy-api`), automatic HTTPS origin resolution, and PID-locked `start_visionassistant.sh` / `stop_visionassistant.sh` verified locally; **Tailscale installation & sign-in on Mac + iPhone 16 required by Ayushi** to obtain a live private HTTPS URL. |
| **Currency Recognition (`feat/currency-recognition`)** | **CONDITIONAL PASS (GATED OFF)** | Safe 7-class + temperature-calibrated (`T=0.7055`) + withdrawn `₹2000` abstention adapter integrated behind `CURRENCY_ENABLED=false` (`86.81%` `test_v2`, `0/60` BG false accepts, `7.27 ms` MPS). Kept disabled pending self-captured background negatives, low-denomination depth, and cropped-note accuracy (`20%`). |
| **Physical Mobile & Screen-Reader Acceptance** | **PENDING HUMAN QA** | Sequential iPhone 16 (VoiceOver + Safari PWA + Siri/Action Button/Back Tap) and Android (TalkBack + Chrome PWA) checklists prepared in `docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md`. |

---

## 2. Real-Model Verification Summary (MacBook Air M4, Zero Mocks)

| Scenario | Observed Result | Measured Latency |
|---|---|---:|
| Cold Startup + Warm-Up (`YOLO11n` + `Tesseract` + `LangGraph`) | `ready: true`, `592.0 MiB` RSS | `1,566.2 ms` |
| English Product Label OCR (`PARACETAMOL 500 MG`, `EXP 31 DEC 2030`) | Exact 4-line extraction, `0.952` confidence | `69.5 ms` |
| Expiry Recognition (Clear vs Ambiguous) | `not_expired` (with safety disclaimer) / `ambiguous` (safe abstention) | `37.9 ms` |
| Hindi OCR (`दवाई की बोतल / ताज़ा दूध`) | Accurate Devanagari extraction | `23.3 ms` |
| YOLO11n Object Detection (5-run median, CPU) | Deterministic detections / `0` objects on blank frame | `22.3 ms` |
| Camera Framing Guidance (`/companion/guidance`) | Good=`true`; Dark=`[obstructed_lens, too_dark]` (localized Hindi); Blurry=`[blurry]` | `3.8 ms` |
| Continuous Observation (`/companion/observe`) | Adaptive `recommended_next_ms`, duplicate skip=`true`, stale reject=`true` | `25.6 ms` |
| Same-Origin Proxy SSE Stream + Session Follow-Up | `event: final` streamed cleanly; follow-up reused `earlier_photo=true` | `44.7 ms` |
| Local Ollama VLM (`qwen2.5vl:3b`) SSE Stream | 3 streamed sentences accurately describing architecture diagram | `11,967.2 ms` (cold load) |
| Local STT (`/companion/stt/status` & `/transcribe`) | `faster_whisper` (`base`), `is_offline_capable: true`, silence VAD rejected in `2.6 ms` | `2.6 ms` (VAD) |
| Unsupported Safety Query (*"safe to cross busy road?"*) | Deterministic `status: "unsupported"` refusal | `< 5 ms` |
| Currency Disabled Gate (`CURRENCY_ENABLED=false`) | HTTP `501`, zero model access, zero fabricated denomination | `< 2 ms` |
| Calibrated Currency Checkpoint Check (Opt-In Script) | SHA-256 matched; non-currency gray frame rejected as `background` (`0.988`) | `7.27 ms` (MPS) / `26.89 ms` (CPU) |
| Proxy Backend-Down Resilience | Clean `502 backend_unreachable` JSON while static PWA serves `200` | `< 5 ms` |

---

## 3. Known Limitations (Honest Disclosure)

1. **Physical Mobile QA Required:** Automated suites cannot test live iPhone/Android cameras, specular glare, human speech accents, Bluetooth headset routing, or OS VoiceOver/TalkBack ergonomics.
2. **Tamil Synthetic Font Limitation:** In synthetic PIL tests without shaped Indic text layout (HarfBuzz/raqm), Pillow rendered unshaped Tamil glyphs that Tesseract skipped; real printed Tamil documents with proper glyph shaping should be verified on physical camera captures.
3. **Follow-Up Phrasing Sensitivity:** Deterministic follow-up routing handled `"Check the expiry date"` on an earlier photo (`earlier_photo=true`), whereas ambiguous short phrasing like `"Is it expired?"` returned a safe `clarification_required` prompt rather than guessing.
4. **Mobile Browser Security Restrictions:** One user tap is mandatory after Siri/Action Button/Back Tap/Android shortcut launch; no background lock-screen wake word; iOS Safari lacks `navigator.vibrate`.
5. **Currency Recognition Disabled by Default:** Kept behind `CURRENCY_ENABLED=false` until real-camera holdout gaps (background negatives, `₹10`/`₹20`/`₹50` depth, cropped notes) are closed.
6. **Project License Unselected:** Awaiting joint contributor approval (see `THIRD_PARTY_LICENSES.md`).

---

## 4. Consolidated Documentation Index

- [README.md](../README.md) — Project overview, architecture, verified metrics & quickstart
- [MOBILE_PWA_AND_SHORTCUTS_GUIDE.md](MOBILE_PWA_AND_SHORTCUTS_GUIDE.md) — iPhone 16 & Android PWA + Siri/Action Button/Back Tap setup
- [DEPLOYMENT_AND_HOSTING_GUIDE.md](DEPLOYMENT_AND_HOSTING_GUIDE.md) — Private Tailscale HTTPS, lightweight VPS & hosted GPU analysis
- [MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md](MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md) — Sequential iPhone 16 / Android QA checklists + voluntary usability study protocol
- [RECRUITER_AND_INTERVIEW_KIT.md](RECRUITER_AND_INTERVIEW_KIT.md) — Technical trade-offs, resume bullets, 2-min pitch, demo script & interview Q&A
- [GITHUB_RELEASE_PREP.md](GITHUB_RELEASE_PREP.md) — Release notes, topics, merge steps & public visibility checklist
