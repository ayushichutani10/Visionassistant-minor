# VisionAssistant — Future Engineering Roadmap (Phase L19)

This roadmap separates **completed engineering foundations** from **human-dependent verification** and **future product phases**.

---

## 1. Immediate Human-Dependent Milestones (Next Steps for Project Owner)
1. **Physical Device Acceptance (Phase L17):** Execute [HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md](HUMAN_ACCESSIBILITY_TEST_PROTOCOL.md) on physical MacBook Air M4 (camera/mic/VoiceOver), iPhone 16 Safari over local HTTPS/LAN, and Bluetooth earbuds.
2. **Self-Captured Currency Dataset Review (Phase A2.4–A2.6):** Complete human verification of the `171` self-captured Indian banknote photos in `~/Desktop/Currency-Self-Captured` using the assisted review UI on `feat/currency-recognition`, then train MobileNetV3-Small on verified labels and pass independent camera evaluation before ever setting `CURRENCY_ENABLED=true`.
3. **Branch Review & Merge Decision:** Review `feat/full-integration` alongside contributor branches (`feat/ai-agent-development`, `feat/frontend-development`, `feat/currency-recognition`) before any human-approved merge into `main`.

---

## 2. Near-Term Product Engineering (Post-Academic Prototype)
1. **True Offline Speech-to-Text (`LOCAL_WHISPER` provider):** Implement a local `whisper.cpp` / `faster-whisper` endpoint matching the `SPEECH_PROVIDER_KINDS.LOCAL_WHISPER` contract in `frontend/speech-input.mjs` to remove reliance on browser vendor speech services.
2. **Streaming TTS Playback End-to-End:** Expose `vlm_provider.answer_visual_question_stream()` over Server-Sent Events (SSE) so the frontend speaks the first validated sentence immediately (profiling shows `~2.8 s` earlier speech start on cold turns).
3. **Improved Small-Object & Multilingual VLM Tuning:** Evaluate newer quantized 3B–4B Apple Silicon VLMs (e.g., MLX-VLM / Qwen2.5-VL / Qwen3-VL variants) specifically on Tamil/Tanglish and cluttered handheld objects while preserving `< 4 GB` footprint and `<= 5%` trap hallucination.
4. **Capacitor / Native Swift Companion App:** Wrap the verified PWA or build a SwiftUI companion using `AVAudioSession`, CoreHaptics, App Intents (iPhone 16 Action Button / Siri), and local mDNS discovery of the Mac backend.

---

## 3. Long-Term Assistive Companion Vision
1. **Open-Source Local Wake Word (`openWakeWord`):** Integrate local ONNX wake-word detection in the native companion foreground audio session.
2. **Smart Glasses Hardware Integration:** Replace `MockWearableAdapter` (`backend/app/services/wearable_adapter.py`) with a physical BLE + Wi-Fi Direct wearable driver enforcing hardware privacy LEDs and open-ear directional audio.
3. **Supervised Low-Vision & Blind User Studies:** Conduct formal IRB/ethics-approved supervised usability studies with assistive-technology users before making any real-world deployment claims.
