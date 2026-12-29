# VisionAssistant — Physical Accessibility Acceptance Package

> **Integrity Notice:** Automated tests and sighted developer testing **never** replace physical hardware testing or evaluation with actual blind and low-vision users. No physical device checks have been marked complete by automation. Complete every test below on physical hardware before merging `feat/full-integration` into `main`.

---

## Severity Classification for Failures
- **P0 (Release Blocker):** Crash, silent hang, TTS/mic feedback loop, inaccessible primary control under VoiceOver/TalkBack, privacy leak, or fabricated safety/expiry/currency claim.
- **P1 (Major Accessibility Defect):** Incorrect focus order, unclear permission-denial recovery, mirrored left/right framing guidance, clipped text at 200% scaling, or broken shortcut launch.
- **P2 (Minor Polish):** Slight latency variance, non-blocking visual spacing, or voice phrasing preference.

---

## Prerequisites (MacBook Air M4 + Private HTTPS)
1. Install Tailscale on Mac (`brew install --cask tailscale` or Mac App Store) and on iPhone 16 (App Store), sign into the same private Tailnet, and enable **HTTPS Certificates** in Tailscale Admin Console → DNS.
2. Start VisionAssistant on Mac:
   ```sh
   cd /path/to/Visionassistant-integration
   ./scripts/start_visionassistant.sh --tailscale
   ```
3. Record the verified private HTTPS URL printed by the script (e.g., `https://<mac>.<tailnet>.ts.net`).
4. Prepare physical test items: 1 packaged medicine/food item with a clear expiry date, 1 multilingual label (English/Hindi/Tamil), 1 household bottle/cup, and 1 dim room/corner.

---

## Part 1 — iPhone 16 Sequential Acceptance Checklist (iOS Safari + VoiceOver)

| # | Test Step | Expected Result | Pass / Fail | Severity / Notes |
|---|---|---|---|---|
| I-01 | Open `https://<mac>.<tailnet>.ts.net/` in **iOS Safari**. | Page loads over HTTPS; backend status badge reports Ready (same-origin automatic resolution, zero manual URL entry). | [ ] Pass / [ ] Fail | |
| I-02 | Tap Share → **Add to Home Screen** → launch VisionAssistant from Home Screen. | High-contrast icon (`apple-touch-icon-180.png`) appears; launches full-screen (`standalone`) with notch/home-bar safe areas intact. | [ ] Pass / [ ] Fail | |
| I-03 | Create Apple Shortcut (**Open URLs** → `https://<mac>.<tailnet>.ts.net/?launch=voice&source=siri`) named **Vision Assistant**; invoke **"Hey Siri, Vision Assistant"**. | Opens Voice First view; shortcut banner appears; initial focus lands on oversized **Start Assistance** button. | [ ] Pass / [ ] Fail | |
| I-04 | Assign shortcut (`?launch=voice&source=action_button`) to **iPhone 16 Action Button** (Settings → Action Button → Shortcut) and press/hold button. | Launches VisionAssistant directly with Action Button recovery banner; one tap on **Start Assistance** activates camera/audio. | [ ] Pass / [ ] Fail | |
| I-05 | Optional: Assign shortcut (`?launch=voice&source=back_tap`) to **Settings → Accessibility → Touch → Back Tap** and double-tap back. | Launches Voice First screen cleanly with one-tap Start Assistance recovery. | [ ] Pass / [ ] Fail | |
| I-06 | Enable **VoiceOver** (`Settings → Accessibility → VoiceOver`) and swipe linearly through `#companion-home`. | Every control (`Start Assistance`, `Ask Question`, `Check Framing`, `Repeat Last Response`, `Upload Photo`, `Audio Check`) announces an accurate accessible label with >= 48–56 pt tap targets. | [ ] Pass / [ ] Fail | |
| I-07 | Tap **Start Assistance** and grant Camera + Microphone permissions. | **Rear camera** (`environment`) opens by default (not front selfie camera); welcome speech plays without mic echo. | [ ] Pass / [ ] Fail | |
| I-08 | Point rear camera at dim corner and tap **Check Framing**, then move to bright light and tap **Check Framing** again. | Dim test announces lighting guidance cleanly; bright sharp frame confirms camera is ready; left/right directions match rear camera orientation. | [ ] Pass / [ ] Fail | |
| I-09 | Point at packaged product and ask **"Read this label and check the expiry date"**. | Reads printed text verbatim, reports expiry status with safety disclaimer, and does not invent dates. | [ ] Pass / [ ] Fail | |
| I-10 | Ask a follow-up **"Repeat that"** or **"Check the expiry date"** without retaking the photo. | Reuses session evidence (`earlier_photo`) cleanly and speaks once without duplicate screen-reader overlap. | [ ] Pass / [ ] Fail | |
| I-11 | Point at household object (e.g., bottle/cup) and ask **"What is in front of me?"** and in Hindi/Hinglish **"Mere saamne kya hai?"**. | Speaks localized English/Hindi response without fabricating unseen items. | [ ] Pass / [ ] Fail | |
| I-12 | Start a visual description (**"Describe what is in front of me"**) and tap **Cancel / Stop** mid-response. | Immediately aborts SSE stream and stops TTS playback cleanly. | [ ] Pass / [ ] Fail | |
| I-13 | Switch to **Low Vision** mode, **High Contrast**, and **200% text size** in both Portrait and Landscape. | Zero clipped buttons, zero horizontal overflow, all primary controls reachable. | [ ] Pass / [ ] Fail | |
| I-14 | Deny Camera permission in Safari Settings → tap **Start Assistance**. | Speaks camera-denial guidance and focuses **Upload Photo** fallback; uploading a photo from Photos works. | [ ] Pass / [ ] Fail | |
| I-15 | Deny Microphone permission → tap **Ask Question**. | Announces recovery guidance and opens/focuses manual text query box without silent failure. | [ ] Pass / [ ] Fail | |
| I-16 | Turn on **Airplane Mode** → open installed PWA. | Cached shell opens cleanly; `#companion-connectivity-banner` honestly reports offline status without claiming offline AI works. | [ ] Pass / [ ] Fail | |
| I-17 | Verify currency safety: ask **"Identify this banknote"** with default `CURRENCY_ENABLED=false`. | Safely explains currency recognition is currently disabled (HTTP `501`); zero fabricated denomination. | [ ] Pass / [ ] Fail | |

---

## Part 2 — Android Sequential Acceptance Checklist (Chrome + TalkBack)

| # | Test Step | Expected Result | Pass / Fail | Severity / Notes |
|---|---|---|---|---|
| A-01 | Open `https://<mac>.<tailnet>.ts.net/` in **Android Chrome** and install via **Install App** header button or Chrome menu. | Standalone PWA installs cleanly with centered adaptive maskable icon (`icon-maskable-512.png`). | [ ] Pass / [ ] Fail | |
| A-02 | Long-press Home Screen icon. | Three shortcuts appear: **Start Voice Assistance**, **Live Awareness**, **Check Camera Framing** and launch respective modes. | [ ] Pass / [ ] Fail | |
| A-03 | Enable **TalkBack** and tap **Start Assistance**. | Rear camera opens, welcome speech plays, and **haptic vibration** triggers on listening/capture/stop. | [ ] Pass / [ ] Fail | |
| A-04 | Tap **Check Framing** in good light vs poor light. | Distinct haptic cues (`ready` vs `adjust`/`warning`) + spoken framing guidance. | [ ] Pass / [ ] Fail | |
| A-05 | Say **"Watch for bottle"** in Awareness mode and bring a bottle into view. | `#companion-watch-banner` shows `Watching for: bottle`; `/companion/observe` alerts when visible without spamming static scenes. | [ ] Pass / [ ] Fail | |
| A-06 | Test Camera/Mic denial, mid-stream **Cancel / Stop**, and Airplane Mode offline launch. | All recovery flows match iPhone expectations I-12, I-14, I-15, I-16. | [ ] Pass / [ ] Fail | |

---

## Troubleshooting Quick Reference
- **Camera/mic blocked immediately:** Verify the URL begins with `https://` (NOT `http://192.168...`).
- **Backend shows Offline on phone:** Confirm Tailscale is connected on both Mac and phone, and check `.run/logs/backend.log` and `.run/logs/frontend.log`.
- **No speech heard on iPhone:** Check the physical Silent switch / volume buttons and ensure **Audio On** is toggled in the header.
- **Port already in use on Mac:** Run `./scripts/stop_visionassistant.sh` before starting again.

---

## Part 3 — Voluntary Usability Study Protocol (Future Testing with Visually Impaired Participants)

> **Ethical & Scientific Scope:** Conduct this protocol only after Parts 1–2 pass with zero P0/P1 defects. Sighted developer testing does not substitute for evaluation by actual blind and low-vision users.

1. **Informed Consent & Safety Briefing:**
   - Clearly disclose that VisionAssistant is an academic prototype (not a certified mobility aid, navigation tool, medical device, or currency authenticator).
   - Confirm voluntary participation, right to pause/withdraw anytime, and privacy handling (local-only transient RAM processing; zero photographs retained without explicit separate consent).
2. **Participant Profile & Setup (5–8 participants recommended):**
   - Mix of screen-reader-only (VoiceOver/TalkBack) and low-vision (magnification/high contrast) participants across English, Hindi, and Tamil speakers.
   - Allow participants to use their preferred audio output (speaker or Bluetooth earbuds) and screen-reader speech rate.
3. **Structured Real-World Tasks (Unassisted After 2-Minute Orientation):**
   - Task 1: Launch VisionAssistant via Home Screen icon or Siri/Action Button and start assistance.
   - Task 2: Check framing and read a household medicine/food label + expiry date.
   - Task 3: Ask a natural follow-up question in the participant's preferred language.
   - Task 4: Identify an everyday tabletop object and cancel a slow description mid-sentence.
   - Task 5: Recover from a simulated lighting obstruction or muted audio state.
4. **Metrics to Record Honestly:**
   - Task completion rate (unassisted vs. prompted), time to first useful spoken answer, number of VoiceOver/TalkBack focus traps or speech collisions, subjective System Usability Scale (SUS) score, and qualitative verbatim feedback on clarity, trust, and pacing.
