# VisionAssistant Physical Mobile Acceptance Checklist

> **Important:** Automated Node/Pytest verification confirms API contracts, state machines, DOM accessibility markup, PWA assets, and service-worker privacy rules in simulated environments. **Physical iPhone and Android device testing has NOT yet been performed by automation** and MUST be completed before merging to `main` or distributing to visually impaired users.

---

## Prerequisites Before Testing
- [ ] Backend running with `AGENT_ENABLED=true` and `MODEL_WARMUP=true` (optional Ollama `qwen2.5vl:3b` running).
- [ ] Frontend + backend served over valid **HTTPS** (e.g., `tailscale serve` or Caddy + `mkcert`), NOT plain `http://<LAN-IP>`.
- [ ] Test objects ready: 1 packaged food/medicine item with a printed expiry date, 1 multilingual label (English/Hindi/Tamil), 1 everyday object (bottle/cup), and 1 dim lighting spot.

---

## Part A — iPhone Physical Acceptance Checklist (iOS Safari + VoiceOver)

### A1. PWA Installation & Standalone Launch
- [ ] Open `https://<host>/` in iOS Safari → Share → **Add to Home Screen**.
- [ ] Confirm Home Screen icon renders sharply (`apple-touch-icon-180.png`, no white/broken placeholder).
- [ ] Launch from Home Screen → opens full-screen without Safari URL chrome (`display: standalone`), safe-area notch/home-indicator insets do not clip header or buttons.

### A2. Siri, Action Button & Back Tap Shortcut Flow
- [ ] Create Apple Shortcut opening `https://<host>/?launch=voice&source=siri`.
- [ ] Trigger via **"Hey Siri, Vision Assistant"** (and Action Button / Back Tap if available).
- [ ] Confirm shortcut banner appears (`#companion-shortcut-banner`) and VoiceOver focus lands on **Start Assistance**.
- [ ] Confirm a **single tap** on **Start Assistance** unlocks camera, microphone, and speech playback cleanly without requiring extra hidden steps.

### A3. VoiceOver & Blind-First Operation
- [ ] Enable **VoiceOver** (`Settings → Accessibility → VoiceOver`).
- [ ] Swipe linearly through home screen: confirm every button (`Start Assistance`, `Ask Question`, `Check Framing`, `Repeat Last Response`, `Upload Photo`, `Audio Check`) has a clear label and >= 48–56 pt tap target.
- [ ] Test **Rear Camera** opens by default (`environment`), NOT selfie camera.
- [ ] Tap **Check Framing** in dim light and good light → verify spoken framing guidance is clear and accurate (left/right directions match rear camera orientation without mirroring inversion).
- [ ] Tap **Ask Question** and ask:
  - *"What is in front of me?"* (English)
  - *"Is packet par kya likha hai?"* / *"इस पैकेट पर क्या लिखा है?"* (Hindi/Hinglish)
  - *"Check the expiry date"* (Expiry flow)
  - *"Read that again"* / *"Repeat"* (Repeat flow)
  - *"Stop"* during a long answer → verify speech stops immediately and microphone does NOT transcribe the assistant's own voice (zero echo loop).
- [ ] Test **Dynamic Type / Text Size 200%** and **High Contrast / Low Vision Mode** in portrait AND landscape orientation → verify zero clipped text or unreachable buttons.

### A4. Permission Denial & Offline Recovery
- [ ] Deny camera permission in Safari site settings → tap **Start Assistance** → verify spoken camera-denial guidance plays and **Upload Photo** works immediately as fallback.
- [ ] Enable Airplane Mode → open installed PWA → confirm cached UI shell opens cleanly and `#companion-connectivity-banner` honestly reports offline status without pretending AI inference works.

---

## Part B — Android Physical Acceptance Checklist (Chrome + TalkBack)

### B1. PWA Installation & App Shortcuts
- [ ] Open `https://<host>/` in Android Chrome → verify **Install App** button appears (`beforeinstallprompt`) or Chrome **Install app** menu works.
- [ ] Confirm adaptive maskable Home Screen icon (`icon-maskable-512.png`) is properly centered inside circular/squircle launcher masks.
- [ ] Long-press Home Screen icon → confirm **Start Voice Assistance**, **Live Awareness**, and **Check Camera Framing** shortcuts appear and open the correct mode/focus.

### B2. TalkBack, Haptics & Continuous Companion Flows
- [ ] Enable **TalkBack** (`Settings → Accessibility → TalkBack`).
- [ ] Tap **Start Assistance** → confirm rear camera opens, welcome speech plays, and **haptic vibration** triggers cleanly on listening, capture, framing `ready`/`adjust`/`warning`, and stop.
- [ ] Test **Check Framing** → verify distinct vibration feedback when ready vs adjustment needed.
- [ ] Test **Live Awareness** mode (`mode=awareness`) and say **"Watch for bottle"** → verify `#companion-watch-banner` appears and backend `/api/v1/companion/observe` alerts when a bottle enters view without repetitive chatter on static frames.
- [ ] Test **streaming response** (`/api/v1/companion/analyze/stream`) and press **Cancel / Stop** mid-response → confirm immediate abort and clean return to Ready state.
- [ ] Test **Bluetooth headset / earbuds** (if available): confirm TTS audio routes to headset and microphone picks up spoken follow-ups without echo feedback.
- [ ] Test **Camera/Mic permission denial** and **Offline Airplane Mode** recovery flows identically to Section A4.
