# VisionAssistant — Engineering Portfolio Summary (Phase L19)

**VisionAssistant** is a privacy-first, voice-first, multilingual conversational visual accessibility companion engineered for low-vision and blind users, running locally on Apple Silicon (MacBook Air M4).

---

## Core Engineering Highlights

1. **Hybrid Local Visual Intelligence (`YOLO11n + Tesseract OCR + OpenCV + Qwen2.5-VL 3B`):**
   - Fast-path object detection (`~61 ms`), multilingual OCR (`~91 ms`, EN/HI/TA), and measurable image-quality/framing diagnostics (`~6.5 ms`).
   - General-purpose local Vision-Language reasoning via loopback-only Ollama (`qwen2.5vl:3b`, `3.2 GB`, `~780 ms` warm follow-up, `~10.7 ms` duplicate-frame cache hit, `0%` cloud image egress).
   - Hand-aware foreground localization (`MediaPipe` / skin-geometry fallback) so holding an object like eyeglasses identifies the object rather than only reporting "a person".
2. **Bounded Conversational Visual Memory & Grounding:**
   - Deterministic LangGraph agent with bounded 6-turn visual memory (`frame_id`, `captured_at`, `evidence_source`, `active_subject`, `scene_change`), multi-object reference resolution, and fresh-frame vs earlier-image routing.
   - Zero silent failures: every valid voice question produces a spoken answer, clarification, camera guidance, or honest uncertainty statement.
3. **Voice-First Multilingual Accessibility & Security:**
   - Supports natural English, Hindi, Tamil, Hinglish, and Tanglish queries without relying on rigid command memorization.
   - Three awareness modes (`quiet`, `conversational`, `awareness`), natural speech interruption (`stop`, `repeat`, `speak slower/faster`), and two-column transparent Live Camera Workspace with honest model provenance.
   - Hardened against visual prompt injection, non-loopback VLM exfiltration, unsafe medical/road-crossing guarantees, cross-session token access, and oversized/corrupted uploads.
4. **Hardware-Ready Extensibility & Reproducible Verification:**
   - Modular `SpeechInputProvider`, `CameraInputProvider`, `HapticProvider`, launch deep-link (`/?launch=voice`), experimental foreground wake-phrase detector, and simulated `MockWearableAdapter` with privacy LED enforcement and battery-aware scheduling.
   - Multi-layer verification: 1,240+ backend/agent tests, 295 core backend tests, 120 frontend tests, 31 currency ML tests, real-model 104-case L2 baseline + 200-case independent L9 evaluation, and headless Chrome desktop/iPhone 16 verification.

---

## Contributor Attribution
- **Ayushi Chutani:** Backend architecture, ML/VLM pipeline, LangGraph conversational agent, multilingual routing, security hardening, evaluation suites, and full-stack integration.
- **Vedant:** Frontend PWA foundation, accessibility modes (Voice First, Low Vision, Camera First), multilingual command aliases, and camera/microphone recovery flows.
