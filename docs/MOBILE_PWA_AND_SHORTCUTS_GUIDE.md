# VisionAssistant Mobile PWA & Phone Shortcut Setup Guide

This guide documents how to install VisionAssistant as a mobile Progressive Web App (PWA) and configure hands-free launch shortcuts on **iPhone (iOS)** and **Android**, including honest platform restrictions enforced by mobile browsers.

---

## 1. Prerequisites (HTTPS Is Required on Phones)

Mobile browsers (iOS Safari and Android Chrome) **block `getUserMedia` (camera) and microphone access** on plain `http://` LAN IP addresses (such as `http://192.168.1.10:5500`). Camera and microphone APIs work **only** on:

1. `https://<your-domain-or-tailscale-host>` (recommended for phones), or
2. `http://localhost` / `http://127.0.0.1` (same-device local testing).

See [DEPLOYMENT_AND_HOSTING_GUIDE.md](DEPLOYMENT_AND_HOSTING_GUIDE.md) for zero-cost local HTTPS options (Tailscale HTTPS, Caddy, or `mkcert`).

---

## 2. Launch URLs & Deep-Link Parameters

VisionAssistant exposes a dedicated voice-first launch route and query parameters parsed by `parseLaunchParams()`:

| Purpose | URL |
|---|---|
| Direct voice-first route | `https://<host>/voice` (redirects to `/?launch=voice&source=direct_route`) |
| Siri Shortcut | `https://<host>/?launch=voice&source=siri` |
| iPhone Action Button | `https://<host>/?launch=voice&source=action_button` |
| iPhone Back Tap | `https://<host>/?launch=voice&source=back_tap` |
| Android Shortcut | `https://<host>/?launch=voice&source=android_shortcut` |
| Live Awareness mode | `https://<host>/?launch=live&mode=awareness&source=pwa_shortcut` |
| Camera Framing Check | `https://<host>/?launch=voice&action=framing&source=pwa_shortcut` |
| Language override (`en`, `hi`, `ta`) | Add `&lang=hi` or `&lang=ta` (e.g., `/?launch=voice&lang=hi&source=siri`) |

---

## 3. iPhone (iOS Safari) Installation & Shortcuts

### 3.1 Install to iPhone Home Screen (Standalone PWA)
1. Open `https://<your-host>/` in **Safari** (note: iOS only supports Add to Home Screen PWAs cleanly from Safari).
2. Tap the **Share** button (bottom toolbar, VoiceOver announces *"Share"*).
3. Scroll down and select **Add to Home Screen**.
4. Confirm the name **VisionAssistant** and tap **Add**.
5. VisionAssistant now appears on the Home Screen with its high-contrast icon (`apple-touch-icon-180.png`) and launches in standalone full-screen mode directly to `/?launch=voice&source=pwa_shortcut`.

### 3.2 Configure Apple Shortcuts + Siri ("Hey Siri, Open VisionAssistant")
1. Open the Apple **Shortcuts** app.
2. Tap **+** (New Shortcut) in the top right.
3. Tap **Add Action** → search for **Open URLs** (under Safari).
4. Set the URL to:
   ```text
   https://<your-host>/?launch=voice&source=siri
   ```
   *(Optional: append `&lang=hi` for Hindi or `&lang=ta` for Tamil, or `&mode=awareness` for live scene updates.)*
5. Tap the shortcut name at the top → **Rename** → enter a clear phrase such as **`Vision Assistant`**.
6. Now say **"Hey Siri, Vision Assistant"** (or **"Siri, Vision Assistant"**).
7. Safari opens directly to the Voice First screen with keyboard/VoiceOver focus placed on the full-width **Start Assistance** button and an accessible recovery banner.

### 3.3 Configure iPhone Action Button (iPhone 15 Pro / 16 series)
1. Create the Apple Shortcut from Section 3.2 using `?launch=voice&source=action_button`.
2. Open **Settings → Action Button**.
3. Swipe to **Shortcut** → tap **Choose a Shortcut…** → select **Vision Assistant**.
4. Press and hold the physical Action Button anytime to launch VisionAssistant immediately.

### 3.4 Configure Back Tap (All Face ID iPhones)
1. Create the Apple Shortcut from Section 3.2 using `?launch=voice&source=back_tap`.
2. Open **Settings → Accessibility → Touch → Back Tap**.
3. Choose **Double Tap** or **Triple Tap** → scroll to **Shortcuts** → select **Vision Assistant**.

---

## 4. Android (Chrome) Installation & Shortcuts

### 4.1 Install Android PWA
1. Open `https://<your-host>/` in **Google Chrome**.
2. Tap the **Install App** button in the VisionAssistant header when available (powered by `beforeinstallprompt`), **or** open Chrome's menu (**⋮**) → **Install app** / **Add to Home screen**.
3. VisionAssistant installs as a standalone app with adaptive maskable icon (`icon-maskable-512.png`).

### 4.2 Android Home Screen App Shortcuts (Long-Press Icon)
After installing the PWA, long-press the **VisionAssistant** icon on your Home Screen (or use TalkBack Actions menu) to access three built-in shortcuts from `manifest.json`:
- **Start Voice Assistance** (`/?launch=voice&source=pwa_shortcut`)
- **Live Awareness** (`/?launch=live&mode=awareness&source=pwa_shortcut`)
- **Check Camera Framing** (`/?launch=voice&action=framing&source=pwa_shortcut`)

### 4.3 Android Voice / Routine Launch (Google Assistant / Bixby Routines)
- **Google Assistant:** Say **"Open VisionAssistant"** after installing the PWA (installed WebAPKs on Android appear as launchable apps in the launcher).
- **Samsung Modes & Routines / Android Shortcut widget:** Open URL `https://<your-host>/?launch=voice&source=android_shortcut`.

---

## 5. Verified Platform Limitations (Honest Disclosure)

VisionAssistant strictly respects browser security models and **never claims these restrictions can be bypassed**:

1. **One-Tap User Gesture Required After Shortcut Launch (iOS & Android):**
   - Mobile browsers forbid web pages from silently opening the camera (`getUserMedia`), starting microphone speech recognition (`SpeechRecognition`), or playing audio (`speechSynthesis`) purely from a URL launch without a direct user tap.
   - **Accessible recovery:** Launching via Siri, Action Button, Back Tap, or Android shortcut automatically focuses the oversized (`>= 82px`) **Start Assistance** button and announces: *"Opened via [shortcut]. Mobile browsers require one tap to activate camera and microphone — tap Start Assistance now."* One tap anywhere on that button unlocks camera, microphone, and speech together.
2. **No Background / Lock-Screen Wake-Word:**
   - Web apps cannot listen for `"Hey Vision"` in the background or while the screen is locked. The optional `"Hey Vision"` toggle is strictly foreground-only (`isBackgroundCapable: false`). Use Siri Shortcuts, Action Button, Back Tap, or Android Assistant for OS-level launching.
3. **Vibration / Haptics on iOS Safari:**
   - iOS Safari does not implement `navigator.vibrate`. VisionAssistant degrades cleanly to audio/spoken cues on iOS, while Android Chrome uses structured haptic patterns (`ready`, `adjust`, `warning`, `listening`, `captured`, `error`, `stopped`).
4. **Offline Capabilities:**
   - The Service Worker (`sw.js`) caches **only** the static UI shell (HTML, CSS, JS, icons) so the app opens cleanly when offline and displays an honest connectivity warning.
   - **AI inference is NOT performed in-browser.** Visual analysis requires a reachable VisionAssistant backend (local network or hosted HTTPS server). Browser Web Speech API also requires vendor connectivity unless the backend has an offline local Whisper runtime installed (`GET /api/v1/companion/stt/status` reports `is_offline_capable: true`).
5. **Rear Camera Preference:**
   - VisionAssistant requests `facingMode: { ideal: "environment" }` by default so phones open the rear camera facing the user's surroundings, with a Switch Camera control available if needed.
