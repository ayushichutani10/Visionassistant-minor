# VisionAssistant — Native Mobile Wrapper Blueprint (Phase K17)

`frontend/` is a zero-build static ES-module PWA, which makes it directly compatible with **Capacitor** for optional native iOS (iPhone 16) and Android packaging without rewriting the UI or breaking the existing browser PWA.

## Why This Directory Contains Configuration Only (No SDK Installs)
- Building an `.ipa` or `.apk` requires Xcode (macOS App Store + Apple signing) or Android Studio / SDKs, which are intentionally not installed automatically.
- The configuration in [`capacitor.config.json`](./capacitor.config.json) keeps `cleartext: false` and `allowMixedContent: false` to enforce HTTPS transport privacy.

## Recommended Native Plugin Upgrade Path (Future Milestone)
1. **Native TTS:** `@capacitor-community/text-to-speech` → `AVSpeechSynthesizer` (iOS) / `TextToSpeech` (Android) for guaranteed offline Indian English, Hindi, and Tamil voices without browser voice-list races.
2. **Native Speech Recognition:** `@capacitor-community/speech-recognition` → `SFSpeechRecognizer` / Android `SpeechRecognizer`.
3. **Native Haptics:** `@capacitor/haptics` → Taptic Engine feedback on iPhone 16 (where Safari omits Web Vibration API).
4. **System Activation:** iOS App Intents / Siri Shortcuts (`visionassistant://launch?mode=voice`) + Action Button + Back Tap.

## Setup Commands (When Xcode / Android Studio Are Available)
```sh
cd mobile
npm init -y
npm install @capacitor/core @capacitor/cli @capacitor/ios @capacitor/android
npx cap add ios
npx cap sync
npx cap open ios
```
