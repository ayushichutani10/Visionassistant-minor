# Phase J — Mobile Accessibility & Device Setup Guide

This guide documents mobile PWA installation, iPhone/Android hands-free activation workflows, security constraints, and honest platform feasibility for **VisionAssistant-minor** (`feat/full-integration`).

---

## 1. Secure Phone-to-Backend Connectivity (`J1`)

> **Browser Security Rule:** iOS Safari and Android Chrome **require HTTPS** (or `localhost` on the same machine) to grant camera (`getUserMedia`) and microphone (`SpeechRecognition`) permissions. Plain `http://<LAN-IP>:5500` on a phone will be blocked as an insecure context.

**Recommended Safe Setup for Local Academic Demo (No Public Internet Exposure):**
1. Keep the backend bound to loopback (`127.0.0.1:8000`) with `AGENT_CLOUD_ALLOWED=false` and `CURRENCY_ENABLED=false`.
2. For phone testing on the **same trusted Wi-Fi LAN**, place a local HTTPS reverse proxy (e.g., mkcert + local Caddy/nginx on your Mac) forwarding `/` -> `127.0.0.1:5500` and `/api/` + `/health` -> `127.0.0.1:8000`, OR use a private tailnet HTTPS URL (Tailscale Serve — private to your authenticated device, never public).
3. Add the exact `https://<your-local-origin>` to `CORS_ORIGINS` before launching `./scripts/run_full_app_local.sh`.
4. Never disable CORS origin checks, never commit TLS private keys, and never expose an unauthenticated server to the public internet.

---

## 2. Installable Mobile PWA & Direct Voice First Launch (`J2`, `J3`, `J8`, `J9`)

`frontend/manifest.json` configures:
- `"display": "standalone"` and `"start_url": "./?launch=voice"`
- App shortcuts for **Start Assistance** (`./?launch=voice`) and **Live Vision** (`./?launch=live`)
- Strict network-only guard in `frontend/sw.js` (never caches `/api/*`, `/health*`, tokens, or photographs)
- Supported haptic feedback (`navigator.vibrate` on Android Chrome; iOS Safari does not expose Web Vibration API)

**Install on iPhone (Safari):**
1. Open the HTTPS VisionAssistant URL in Safari.
2. Tap **Share → Add to Home Screen → Add**.
3. Open **VisionAssistant** from the Home Screen — it launches directly into the minimal **Voice First** screen with **Start Assistance** focused.

**Install on Android (Chrome):**
1. Open the HTTPS VisionAssistant URL in Chrome.
2. Tap **Menu (⋮) → Install app** (or **Add to Home screen**).

---

## 3. Hands-Free Activation on iPhone (`J4`, `J6`, `J7`)

### Siri Shortcuts (`J4`)
1. Open Apple **Shortcuts** on iPhone → tap **+** (New Shortcut).
2. Name it **"Open Vision Assistant"** (or **"Start Vision"**).
3. Add action: **Open URLs** → set URL to `https://<your-local-https-host>/?launch=voice`.
4. Optional: Add action **Speak Text** → `"VisionAssistant opening. Tap Start Assistance."`.
5. Now say **"Siri, Open Vision Assistant"** to launch directly into Voice First mode.

### iPhone Action Button (`J6` — iPhone 15 Pro / 16 series)
1. Open **Settings → Action Button**.
2. Swipe to **Shortcut** → select **"Open Vision Assistant"**.
3. Holding the Action Button launches VisionAssistant immediately.

### iPhone Back Tap (`J7` — iPhone 8 and later)
1. Open **Settings → Accessibility → Touch → Back Tap**.
2. Choose **Double Tap** or **Triple Tap**.
3. Scroll to **Shortcuts** → select **"Open Vision Assistant"**.

> **Honest iOS Platform Limitation:** iOS Safari requires a user tap inside the web page to start Web Speech synthesis/recognition and requires explicit OS permission dialogs for camera and microphone on first use. These OS protections cannot and must not be bypassed.

---

## 4. Android System Assistant Activation (`J5`)
- Install the PWA in Chrome so it appears in the Android launcher.
- Use **Google Assistant / Gemini** ("Open VisionAssistant") or bind a quick-tap / side-button gesture in **Settings → System → Gestures** to launch the installed VisionAssistant app shortcut (`./?launch=voice`).

---

## 5. Native Packaging & Custom Wake-Word Feasibility (`J10`, `J11`)

| Capability | Browser PWA Status | Native Wrapper Feasibility (Capacitor / Swift / Kotlin) | Notes & Constraints |
| --- | --- | --- | --- |
| **Camera + Live Vision** | Supported over HTTPS (foreground only) | Full native camera control + background audio session | PWA works today with zero extra SDK installs |
| **Voice Commands + TTS** | Foreground Web Speech API (Chrome/Safari) | Native `AVSpeechSynthesizer` / `SFSpeechRecognizer` / Android `SpeechRecognizer` | Eliminates browser voice-list delays and enables offline on-device voices |
| **Custom `"Hey Vision"` Wake Word (`J11`)** | **Not feasible** in closed/background PWA | Feasible only in a native app with an on-device keyword-spotting engine (e.g., Porcupine / OpenWakeWord) while app holds active foreground/audio entitlement | iOS restricts third-party always-on lock-screen wake words; Apple Siri Shortcuts + Action Button + Back Tap is the sanctioned, battery-safe iOS path |
| **Native Packaging (`J10`)** | Ready to wrap (`frontend/` is static zero-build ESM) | Capacitor (`npx cap init` + iOS/Android projects) requires Xcode / Android Studio | Not installed during autonomous session to avoid large unauthorized system SDK downloads |

---

## 6. Real-Device Accessibility Evaluation Checklist (`J12` — Pending Human Execution)
- [ ] Launch installed PWA via iPhone Back Tap / Action Button / Siri Shortcut (`?launch=voice`).
- [ ] Verify VoiceOver (iOS) / TalkBack (Android) announces status pill, **Start Assistance**, **Ask Question**, and **Repeat Last Response** cleanly.
- [ ] Verify physical speaker playback of welcome prompt, Live Vision object announcement, OCR reading, expiry check, and disabled-currency explanation.
- [ ] Verify physical microphone capture of `"yah picture Mein Kya Hai"`, `"what is in this picture"`, `"इस पैकेट पर क्या लिखा है"`, and `"இந்த படத்தில் என்ன இருக்கிறது"`.
- [ ] Verify **Stop Assistance** immediately releases camera and microphone indicators on the device status bar.
