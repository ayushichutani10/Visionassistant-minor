# VisionAssistant — GitHub Release Preparation & Public Visibility Checklist

> **Current Safety State:**
> - Repository visibility: **PRIVATE** (do NOT make public until all checklist items below are approved by contributors).
> - Default branch: **`main`** (currently at verified recruiter checkpoint `f3e2fe4`).
> - Active integration branch: **`feat/full-integration`** (do NOT merge into `main` until Ayushi completes physical iPhone 16 / Android acceptance testing).
> - Project license: **Unselected** pending joint contributor approval (see `THIRD_PARTY_LICENSES.md`).

---

## 1. Suggested GitHub Repository Metadata

- **Description:**  
  `Local-first, voice-first, multilingual agentic visual accessibility companion (FastAPI, LangGraph, YOLO11n, Tesseract OCR, Qwen2.5-VL 3B, faster-whisper, Mobile PWA)`
- **Suggested Topics:**  
  `accessibility`, `assistive-technology`, `blind-accessibility`, `langgraph`, `agentic-ai`, `vision-language-model`, `computer-vision`, `fastapi`, `pwa`, `multilingual`, `ocr`, `local-first`
- **Suggested Pre-Release / Release Tag (after physical acceptance):**  
  - Pre-release candidate (now, on `feat/full-integration`): `v1.0.0-rc1`
  - Public release (after physical iPhone/Android sign-off + merge to `main`): `v1.0.0`

---

## 2. Draft Release Notes (`v1.0.0-rc1` — Mobile-First Companion Integration)

### Highlights
- **Full Companion Endpoint Wiring:** Integrated `/api/v1/companion/guidance`, `/api/v1/companion/observe`, `/api/v1/companion/analyze/stream` (progressive SSE sentence speech with instant cancel), `/api/v1/companion/stt/status`, and `/api/v1/companion/stt/transcribe` (bounded 16-bit PCM WAV fallback).
- **Blind-First Mobile UX & Accessibility:** Primary home actions (`Start Assistance`, `Ask Question`, `Check Framing`, `Repeat Last Response`, `Upload Photo`, contextual `Cancel / Stop`), watch-object alerts, localized EN/HI/TA permission-denial recovery with focus management, Android haptic mapping, and landscape/200%-text hardening.
- **Installable Mobile PWA & Phone Shortcuts:** Added `192×192`, `512×512`, maskable `512×512`, and `180×180` Apple touch PNG icons, privacy-safe static-shell Service Worker (`sw.js`, strictly bypassing `/api/*`, `/health*`, and `Authorization`), `/voice` launch route, and setup guides for Siri Shortcuts, iPhone 16 Action Button, Back Tap, and Android App Shortcuts.
- **Same-Origin HTTPS Deployment & Operations:** Added reverse-proxy support in `scripts/serve_frontend.py --proxy-api`, PID-locked `scripts/start_visionassistant.sh` & `scripts/stop_visionassistant.sh` with `--tailscale` support, automatic HTTPS same-origin API resolution, and `deploy/Caddyfile.example` + `deploy/.env.production.example`.
- **Safe 7-Class Currency Adapter (Locked Disabled):** Ported 7-class + temperature-calibration (`T=0.7055`) + withdrawn `₹2000` abstention support while keeping `CURRENCY_ENABLED=false` pending real-camera holdout gaps.
- **Verification:** `1,410` backend/agent tests + `132` frontend/PWA tests (`1,542` unique automated tests; `296` core-only backend subset independently verified) + live MacBook Air M4 real-model checks.

---

## 3. Exact Final Merge Instructions (Run ONLY After Physical Acceptance Sign-Off)

Preserve full contributor history with a clean fast-forward merge (no squash, no rebase, no force push):

```sh
# 1. Verify working tree is clean on feat/full-integration
cd /path/to/Visionassistant-integration
git status -sb

# 2. Switch to main in the release worktree (or pull main)
cd /path/to/Visionassistant-release
git fetch origin
git checkout main
git merge --ff-only origin/feat/full-integration

# 3. Verify contributor history is intact
git shortlog -sn main

# 4. Push main and create signed/annotated release tag
git push origin main
git tag -a v1.0.0 -m "VisionAssistant v1.0.0 — Verified mobile-first visual accessibility companion"
git push origin v1.0.0
```

---

## 4. Public Visibility Checklist (Before Switching Private → Public)
- [ ] Physical iPhone 16 acceptance checklist completed with zero P0/P1 failures (`docs/MOBILE_PHYSICAL_ACCEPTANCE_CHECKLIST.md`).
- [ ] Contributor agreement recorded on repository open-source license (note `ultralytics` AGPL-3.0 implications in `THIRD_PARTY_LICENSES.md`).
- [ ] Confirm `git log --all` contains zero `.env` secrets, private currency photographs, or unlicensed datasets (already audited clean on `main` and `feat/full-integration`).
- [ ] Confirm GitHub default branch remains `main` and branch protection is enabled if desired.
- [ ] Update GitHub repository description and topics from Section 1.
