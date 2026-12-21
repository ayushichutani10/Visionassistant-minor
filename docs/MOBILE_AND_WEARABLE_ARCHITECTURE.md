# VisionAssistant — Mobile, Hands-Free Activation, Wake Word & Smart Glasses Architecture (Phases L13–L16)

> **Honest Scope Statement:** All mobile PWA interfaces, device providers (`frontend/device-providers.mjs`), and the simulated smart-glasses adapter (`backend/app/services/wearable_adapter.py`) are implemented and verified in automated tests and headless Chrome device emulation. Physical iPhone 16 Safari/VoiceOver testing, physical Bluetooth headset routing, and physical smart-glasses hardware integration remain human-dependent verification tasks documented in [HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md](HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md).

---

## 1. Mobile Companion Architecture (Phase L13)

### 1.1 Client Delivery Comparison

| Dimension | Progressive Web App (Current) | Capacitor Hybrid Wrapper | Native Swift (iOS) / Kotlin (Android) |
|---|---|---|---|
| **Current Status** | **Implemented** (`frontend/manifest.json`, `sw.js`, `device-providers.mjs`) | Recommended next mobile milestone | Recommended for production App Store / wearable release |
| **VoiceOver / TalkBack** | Good with semantic ARIA landmarks & live regions | Good + native audio session control | Best (native `AVAudioSession`, zero WebKit quirks) |
| **Camera & Audio Unlock** | Requires user tap per WebKit policy; rear camera via `facingMode: "environment"` | Native camera plugin + audio session stability | Full rear camera, torch, focus, Bluetooth HFP/A2DP control |
| **iOS Haptics** | `navigator.vibrate` unsupported on iOS Safari (graceful no-op) | Native `UIImpactFeedbackGenerator` | Native `CoreHaptics` |
| **Siri / Action Button / Back Tap** | Works today via iOS Shortcut opening `/?launch=voice&mode=conversational&source=siri` | App Intents + deep links | Native App Intents, Lock Screen widget, Siri integration |
| **Background Mic / Wake Word** | **Not supported** by browser sandbox | Foreground + limited VoIP/audio modes | OS-regulated audio session & native speech APIs |

### 1.2 Mobile Inference Topology Options

| Topology | Latency (Expected) | Privacy | Battery / Thermal | Current Readiness |
|---|---|---|---|---|
| **Local LAN Companion (Recommended Today)** — iPhone browser talks to MacBook Air M4 over trusted local HTTPS/LAN | ~0.8–2.5 s VLM / <150 ms YOLO+OCR | Images stay inside home Wi-Fi LAN | Minimal phone drain; M4 runs `qwen2.5vl:3b` | Ready with local TLS cert (`mkcert`) on LAN |
| **On-Device Phone VLM (Future Native)** — Quantized 1.5B–3B VLM via CoreML / MLX-Swift on iPhone 16 (8 GB RAM) | ~1.5–4.0 s | 100% on-device | High thermal/battery load during continuous vision | Future native Swift exploration; RAM budget tight with iOS jetsam limits |
| **Self-Hosted Private Authenticated Server** — User-owned encrypted backend with mutual auth | Network + ~0.8–2.5 s | Private to owner; requires explicit user opt-in & TLS | Low phone drain | Architecture-compatible via existing bearer session token & CORS controls |

### 1.3 Mobile UX & Accessibility Rules Enforced
- Rear camera default (`facingMode: "environment"`) on mobile devices via `detectDeviceCapabilities()`.
- Minimum `44×44 px` touch targets, `env(safe-area-inset-*)` spacing, zero horizontal overflow at `390×844` (iPhone 16 portrait) and `844×390` (landscape).
- Zero silent failures when iOS Safari suspends `SpeechSynthesis` or lacks `navigator.vibrate`.
- Explicit honesty: browser `SpeechRecognition` is declared `isOfflineCapable: false, usesVendorService: true`.

---

## 2. Hands-Free Activation Architecture (Phase L14)

VisionAssistant exposes a unified launch-parameter contract parsed by `parseLaunchParams()` in `frontend/device-providers.mjs`:

| Activation Channel | Launch URL / Mechanism | Privacy & Permission Guarantee |
|---|---|---|
| **iPhone 16 Action Button** | iOS Shortcuts → *Open URL* → `https://<lan-host>:5500/?launch=voice&mode=conversational&source=action_button` | Opens directly to Voice First control; camera/mic start only with granted Safari permissions & visible/audible confirmation |
| **iOS Back Tap / Siri Shortcut** | "Hey Siri, open Vision Assistant" → `/?launch=voice&source=siri` | Announces startup audibly; never captures silently in background |
| **Android App Shortcuts** | `manifest.json` shortcuts (`Start Voice Assistant`, `Awareness Mode`) | Respects Android runtime camera/mic indicators |
| **Keyboard / Switch Access** | `Space` / `Enter` on primary Start/Stop button, Escape to cancel | Full focus order without requiring touch or sight |
| **Hardware Wearable Button** | `WearableFramePacket(trigger="button_press")` | Requires active privacy LED before frame acceptance |

---

## 3. Wake-Word ("Hey Vision") Technical Evaluation (Phase L15)

| Option | Offline? | Background on iOS/Android? | License / Footprint | Suitability for VisionAssistant |
|---|---|---|---|---|
| **Foreground Opt-In Phrase Matcher (Implemented)** (`createExperimentalWakeWordMatcher`) | Depends on speech provider | **No (foreground only)** | Zero extra deps, cooldown-guarded | Safe experimental opt-in inside active web session; splits trailing query (`"Hey Vision, what am I holding?"`) |
| **openWakeWord (ONNX)** | Yes | Native app foreground audio session only | Apache-2.0, ~2–5 MB | **Best future open-source local wake word** for desktop/native companion |
| **Picovoice Porcupine** | Yes | Native foreground audio session only | Proprietary access key / commercial tier | High accuracy, but requires vendor access key (avoided for zero-credential local-first build) |
| **OS Native Triggers (Siri / Google Assistant)** | Mixed | Yes (OS-managed) | Built-in OS | **Recommended primary hands-free trigger on mobile today** via Shortcuts / App Intents |

**Platform & Privacy Constraints:**
- Browsers strictly forbid background microphone access when a tab is closed or the phone screen is locked.
- Continuous local microphone listening increases battery drain and false activations in noisy environments.
- Therefore, push-to-start, hardware Action Button / Back Tap, and explicit Start/Stop Assistance remain the primary reliable controls; `"Hey Vision"` is clearly labeled **Experimental (Foreground Only)**.

---

## 4. Smart Glasses & Wearable Architecture (Phase L16)

### 4.1 Hardware Requirements for Blind & Low-Vision Wearables
- **Camera:** Eye-level wide-normal FOV (`80°–110°`), 720p–1080p still keyframe capture (`<= 10 MB` cap), fast auto-exposure for handheld close-ups.
- **Audio:** **Open-ear directional speakers or bone-conduction audio** (critical so blind users never lose environmental traffic and ambient awareness) paired with beamforming microphones.
- **Transport:** Dual-channel **BLE** (low-power button triggers, battery telemetry, audio control) + **Local Wi-Fi Direct / companion phone link** (on-demand JPEG keyframes only — never raw continuous video upload).
- **Mandatory Privacy LED:** Hardware-coupled capture indicator LED; `MockWearableAdapter` enforces `privacy_led_active=True` and raises `PermissionError` if capture is attempted without the indicator.
- **Battery & Thermal Protection:** `BatteryAwareScheduler` in `backend/app/services/wearable_adapter.py`:
  - `>= 35%`: Normal (`4.0 s` bounded awareness interval).
  - `20–34%`: Battery saver (`9.0 s` interval + spoken advisory).
  - `10–19%` or thermal throttle: `voice_only` (passive scanning disabled; explicit queries still work).
  - `< 10%`: `critical_pause` (continuous vision paused with spoken warning).

### 4.2 Verified Software Interfaces
- `frontend/device-providers.mjs`: `createBrowserCameraProvider`, `createSimulatedCameraProvider`, `createSimulatedAudioOutputProvider`, `createBrowserHapticProvider`, `createExperimentalWakeWordMatcher`, `createConnectivityMonitor`, `parseLaunchParams`, `detectDeviceCapabilities`.
- `backend/app/services/wearable_adapter.py`: `WearableDeviceCapabilities`, `WearableFramePacket`, `WearableAudioReply`, `BatteryAwareScheduler`, `WearableAdapter`, `MockWearableAdapter` (explicitly `is_simulated=True`, bounded 2-frame in-memory queue, zero disk persistence, cancellation & reconnect support).
