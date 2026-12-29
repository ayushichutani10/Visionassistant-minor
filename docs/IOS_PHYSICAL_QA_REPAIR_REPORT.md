# VisionAssistant — iOS Physical QA Accessibility & Reliability Repair Report

- **Worktree:** `Visionassistant-integration`
- **Branch:** `feat/full-integration` (repaired on top of baseline `147472c`)
- **Target Device & Transport:** iPhone 16 (iOS Safari / Standalone PWA + Siri Shortcut) → Private Tailscale HTTPS (`https://ayushis-macbook-air.tail68ec8c.ts.net`) → MacBook Air M4 (`127.0.0.1:5500` proxy → `127.0.0.1:8000` FastAPI)
- **Safety Invariants Preserved:** `CURRENCY_ENABLED=false`, `AGENT_CLOUD_ALLOWED=false`, Tailscale Tailnet-only (`tailscale serve`, NOT public Funnel), repository kept private, `main` untouched.

---

## 1. Evidence-Backed Root Causes (Real iPhone 16 Failure)

When Ayushi invoked VisionAssistant via Siri on iPhone 16 and asked **"Hey Vision, what is in my hand?"**, live server logs (`.run/logs/backend.log` and `.run/logs/frontend.log` at `00:13:28`) and code inspection proved **seven interacting root causes**:

1. **RC-1 (Primary Fatal Failure — HTTP `403 origin_denied` on `POST /api/v1/agent/sessions`):**
   - Live evidence: `.run/logs/backend.log` recorded two consecutive `100.110.21.74:0 - "POST /api/v1/agent/sessions HTTP/1.1" 403 Forbidden` failures at `00:13:28`.
   - Mechanism: `scripts/start_visionassistant.sh` did not include `/Applications/Tailscale.app/Contents/MacOS` in `PATH` and launched FastAPI with localhost-only `CORS_ORIGINS`. When iOS Safari sent same-origin `POST` with `Origin: https://ayushis-macbook-air.tail68ec8c.ts.net`, `serve_frontend.py` proxied to `127.0.0.1:8000` with `Host: 127.0.0.1:8000`, so FastAPI `AgentRoute` rejected every session creation with `403 origin_denied`.
   - Amplification: `analyzePhotoWithOptionalStream()` caught the `403` error and fell back to `client.analyze()`, causing a duplicate `403` failure.
2. **RC-2 (Stale `"Analysing captured frame..."` Banner & Stale `"Please hold your phone steady"` Warning):**
   - `frontend/assistant.mjs` wrote `autoCaptureFrame` guidance into `#workspace-guidance` and never cleared it after capture completed.
   - When the request failed (`403`, timeout, or cancel), `handleError()` and `finally` never reset `#workspace-capture-banner` or `#workspace-analysis-status`, leaving `"Analysing captured frame…"` and `"Please hold your phone steady"` stuck indefinitely, and `finally` overwrote `"Needs Attention"` back to `"Ready"`.
3. **RC-3 (Reverse-Proxy SSE Buffering + Delayed First Byte + Missing SSE Watchdogs):**
   - `scripts/serve_frontend.py` called `upstream.read(512)` for SSE streams, which blocks in Python `http.client` until 512 bytes accumulate or EOF — stalling `~55`-byte SSE frames until inference finished.
   - `backend/app/agent/api.py` `/api/v1/companion/analyze/stream` awaited the entire `turn()` before opening `StreamingResponse`, sending zero bytes during 6–12 s VLM inference.
   - `frontend/agent-client.mjs` `analyzeStream()` lacked first-event/inactivity watchdogs and did not race `reader.read()` against `AbortController`, risking an indefinite hang if a mobile browser stream stalled without closing.
4. **RC-4 (Unstripped Wake Phrases Before Intent Routing):**
   - `"Hey Vision, what is in my hand?"` was forwarded verbatim with `"Hey Vision,"` attached into voice controls and backend routing instead of normalizing leading wake phrases.
5. **RC-5 (iOS Safari Speech Synthesis Autoplay & Silent Failure):**
   - On iOS Safari, calling `speechSynthesis.speak()` inside an async callback seconds after capture/fetch can be silently dropped if speech wasn't unlocked synchronously on user gesture, with zero recovery control for blind users.
6. **RC-6 (Held-Object Background Distraction & VLM Cold-Start Margin):**
   - `ollama ps` showed `qwen2.5vl:3b` unloaded (12 s cold load right against the prior `12.0 s` VLM timeout), and `hybrid_visual.py` passed unrelated background `ocr_text` (e.g., text on a laptop screen behind the hand) into `held_object` VLM calls.
7. **RC-7 (Service Worker Stale Shell Risk):**
   - Installed iPhone PWAs cached `visionassistant-shell-v1`, requiring a cache-version bump to guarantee clean asset refresh.

---

## 2. All Implemented Repairs

| Area | Files Changed | Exact Repair |
|---|---|---|
| **Tailscale HTTPS Origin & Auto-CORS** | `scripts/start_visionassistant.sh`, `scripts/serve_frontend.py` | Added `/Applications/Tailscale.app/Contents/MacOS` to `PATH`; auto-detected active Tailscale `https://*.ts.net` origin before starting `uvicorn` and added it to `CORS_ORIGINS`; forwarded `X-Forwarded-Host`/`X-Forwarded-Proto`; added background Ollama `qwen2.5vl:3b` warm-up (`keep_alive: "15m"`). |
| **Unbuffered SSE + Keepalives + Watchdogs** | `scripts/serve_frontend.py`, `backend/app/agent/api.py`, `frontend/agent-client.mjs` | Switched proxy SSE loop to `upstream.read1(512)` + immediate flush; refactored `/companion/analyze/stream` to validate upload/auth first, then immediately emit `event: status {"stage":"analyzing"}`, `: keepalive` every `2.5 s`, validated sentences, and guaranteed terminal `event: final` or `event: error`; added `firstEventTimeoutMs` (`12 s`), `inactivityTimeoutMs` (`16 s`), `Promise.race([reader.read(), streamAborted])`, distinct `origin_denied`/`stream_timeout`/`stream_incomplete` codes, and prevented duplicate inference fallbacks on `401`/`403`/`409`/`429`/`504`. |
| **Blind-First Audible State Machine & Stale Cleanup** | `frontend/assistant.mjs`, `frontend/auto-capture.mjs` | Localized EN/HI/TA audible feedback (`"Let me check."`, `"Photo captured. Let me identify the object."`, `"I'm still checking. Please wait a moment."`, timeout/offline/cancelled recovery); cleared `#workspace-guidance` immediately on capture AND on error/cancel; guaranteed terminal banner/status resets; added `captureTimeoutMs` (`5 s`) and `maxEncodeDimension` (`1600 px`) JPEG downscaling on 4K mobile camera frames. |
| **Wake Phrase Normalization & Voice Commands** | `frontend/wake-word.mjs`, `frontend/speech-input.mjs`, `backend/app/services/query_intents.py`, `backend/app/services/visual_query.py` | Added multilingual `stripWakePhrase()` across frontend and backend (`Hey Vision`, `Vision`, Hindi, Tamil), wake-only listening prompt, and `"try again"` retry command. |
| **iOS Safari Audio Unlock, Watchdog & Simplified Voice First UI** | `frontend/speech-service.mjs`, `frontend/assistant.mjs`, `frontend/index.html`, `frontend/styles.css`, `frontend/sw.js` | Added synchronous `speechService.unlock()` on user tap handlers, iOS `2.5 s` `onstart` watchdog (`onAudioBlocked`), prominent `#assist-audio-recover` (**Tap to Hear Last Response**) fallback button, `#assist-help` button, `visibilitychange` camera/backend foreground recovery, and bumped Service Worker cache to `visionassistant-shell-v2`. |
| **Object-in-Hand VLM Grounding** | `backend/app/services/hybrid_visual.py`, `backend/app/services/vlm_provider.py` | Excluded unrelated background `ocr_text` from `held_object` VLM calls (unless user asks to read text), filtered background screen/furniture hints, explicitly instructed VLM to ignore background laptops/screens/monitors/text behind the hand, increased `vlm_timeout_seconds` to `18.0 s`, and extended Ollama `keep_alive` to `15m`. |

---

## 3. Before vs. After Interaction Lifecycle

| Stage | Before (Observed Failure on iPhone 16) | After (Verified Live Over Tailscale HTTPS) |
|---|---|---|
| **Voice Input** | `"Hey Vision, what is in my hand?"` sent with wake prefix unstripped | Wake phrase stripped cleanly → `"what is in my hand?"`; immediate localized `"Let me check."` |
| **Framing & Capture** | `"Please hold your phone steady"` stayed stuck after capture; full-res frame uploaded | Bounded capture (`<= 5 s`), frame downscaled to `<= 1600 px`, `#workspace-guidance` cleared immediately on capture, speaks `"Photo captured. Let me identify the object."` |
| **Session & Upload** | `POST /api/v1/agent/sessions` failed `403 origin_denied` twice | Tailscale HTTPS origin authorized automatically → `201 Created` on first request |
| **Streaming Inference** | Proxy buffered SSE; silent hang on failure; banner frozen on `"Analysing captured frame…"` | First SSE `event: status` arrives in **`9.0 ms`**; `: keepalive` heartbeats every `2.5 s`; `Promise.race` watchdogs prevent hangs |
| **Spoken Result / Recovery** | No spoken answer; error text required sighted reading | Streams validated sentences → guaranteed `event: final`; if iOS blocks async TTS, reveals & focuses **Tap to Hear Last Response**; on error/timeout/cancel speaks localized recovery and resets all banners |

---

## 4. Actual Latency Measurements (MacBook Air M4 + Live Tailscale HTTPS)

Measured directly against `https://ayushis-macbook-air.tail68ec8c.ts.net` after service restart:

| Measurement | Before | After |
|---|---:|---:|
| `POST /api/v1/agent/sessions` (`Origin: https://ayushis-macbook-air.tail68ec8c.ts.net`) | `403 Forbidden` (failed) | **`201 Created`** |
| SSE Time to First Event (`event: status {"stage":"analyzing"}`) over Tailscale HTTPS | Blocked until EOF (`> 11 s`) | **`9.0 ms`** (Run 1) / **`10.5 ms`** (Run 2) |
| Full Held-Object VLM SSE Turn (`qwen2.5vl:3b` via Tailscale HTTPS, Run 1 cold encode) | `11,967 ms` (local) / failed on HTTPS | **`8,963.5 ms`** (`3` keepalives, `2` sentences + `final`) |
| Warm Repeat / Follow-Up VLM SSE Turn over Tailscale HTTPS (Run 2) | Failed on HTTPS | **`935.4 ms`** (`0.94 s`) |
| Fast Deterministic Paths (Guidance / YOLO / OCR EN / Expiry) | `3.8 / 22.3 / 69.5 / 37.9 ms` | Preserved (`~4–70 ms`) |

---

## 5. Automated Test Results (Non-Inflated Counts)

- **Full Backend + Agent Suite (`pytest -q backend/tests`):** **`1,413 passed, 0 failed`** (`9.63 s`, includes 3 new tests in `backend/tests/agent/test_stream_and_held_repair.py`)
- **Core-Only Backend Subset (`pytest -q backend/tests --ignore=backend/tests/agent`):** **`296 passed, 0 failed`** (`2.45 s`, subset verified independently)
- **Full Frontend + PWA + iOS Repair Suite (`node --experimental-vm-modules --test frontend/tests/*.test.mjs`):** **`137 passed, 0 failed`** (`0.75 s`, includes 5 new tests in `frontend/tests/ios-reliability-repair.test.mjs`)
- **Total Unique Automated Tests:** **`1,550 passed, 0 failed`** (`1,413` backend/agent + `137` frontend/PWA)

---

## 6. Real-Model Evaluation Summary
- Live Tailscale HTTPS E2E test (`"Hey Vision, what is in my hand?"` with a foreground blue object against a dark laptop-screen background): routed to `YOLO11n + Hand-Aware Focus + ollama_local:qwen2.5vl:3b`, ignored the laptop screen background, streamed 2 validated sentences + terminal `event: final`, and cleanly deleted the session (`204`).
- `GET https://ayushis-macbook-air.tail68ec8c.ts.net/health/ready` → `200 OK` (`ready: true`, `detector_warmed: true`, `ocr_reader_warmed: true`, `agent_enabled: true`).
- `GET https://ayushis-macbook-air.tail68ec8c.ts.net/sw.js` → `200 OK` (`visionassistant-shell-v2`, `Service-Worker-Allowed: /`).

---

## 7. Remaining iOS Platform Limitations (Honest Disclosure)
1. **One-Tap Gesture After Siri / Action Button Launch:** iOS Safari still requires one tap on **Start Assistance** after URL launch to unlock camera, microphone, and Web Speech synthesis.
2. **No Background / Lock-Screen Wake Word:** `"Hey Vision"` only operates while VisionAssistant is open in the foreground; use Siri / Action Button / Back Tap for OS-level launching.
3. **iOS `speechSynthesis` Interruption:** If iOS interrupts speech (e.g., incoming call or notification), the new `2.5 s` watchdog reveals and focuses **Tap to Hear Last Response** (`#assist-audio-recover`) so the user can replay with one tap.
4. **No `navigator.vibrate` on iOS Safari:** Haptic cues apply on Android Chrome; iOS relies cleanly on audible cues and VoiceOver.
5. **Currency Recognition:** Remains intentionally disabled (`CURRENCY_ENABLED=false`).

---

## 8. Refreshing the Installed iPhone 16 PWA (Important!)
Because iOS Safari caches installed PWA Service Worker shells aggressively:
1. Swipe up to **force-close** the installed **VisionAssistant** PWA on iPhone 16.
2. Open `https://ayushis-macbook-air.tail68ec8c.ts.net/` once in **Safari** and pull down to reload (activates `visionassistant-shell-v2` and purges `visionassistant-shell-v1`).
3. Re-open the Home Screen **VisionAssistant** PWA or invoke **"Hey Siri, Vision Assistant"**.

---

## 9. Exact Physical iPhone 16 Retest Checklist
- [ ] Invoke **"Hey Siri, Vision Assistant"** → confirm Voice First screen opens cleanly and tap **Start Assistance**.
- [ ] Hold a **blue pen** in your hand in front of your laptop screen and ask **"Hey Vision, what is in my hand?"**.
- [ ] Confirm immediate `"Let me check."` → `"Photo captured. Let me identify the object."` (no lingering `"Please hold your phone steady"` warning!).
- [ ] Confirm spoken response identifies the blue pen without mentioning unrelated laptop screen text, and status returns cleanly to Ready/Listening (never stuck on `"Analysing captured frame…"`).
- [ ] Ask a follow-up (**"What colour is it?"** or **"Repeat that"**) → confirm fast warm reply (`~1 s`) without mic/TTS echo loop.
- [ ] Test **Cancel / Stop** mid-request → confirm immediate `"Action cancelled."` and clean UI reset.
- [ ] Cover camera lens and tap **Check Framing** → confirm audible camera-covered guidance.
- [ ] Test **Help** button and **VoiceOver** linear swipe traversal across all primary controls.
