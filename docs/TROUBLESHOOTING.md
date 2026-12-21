# VisionAssistant — Developer & Accessibility Troubleshooting Guide (Phase L35)

---

## 1. Assistant Stays in Observing Mode / Ignores Spoken Questions
- **Expected Behavior (L20–L21):** In default **Conversational** mode, clicking **Start Assistance** starts the camera and immediately enters **Listening** mode while suppressing unsolicited background YOLO chatter.
- **Checks:**
  1. Verify browser microphone permission is granted for `http://127.0.0.1:5500` (or `localhost:5500`; non-localhost origins require HTTPS).
  2. Open **Developer & Interaction Diagnostics** inside the right-hand Live Camera Workspace to check **Microphone**, **Source** (`Conversational Answer` vs `Passive Awareness Observation`), **Intent**, and **Latency**.
  3. Confirm **Awareness Mode** is set to **Conversational** (or **Quiet**) rather than **Awareness** if you do not want proactive scene-change announcements.
  4. Inspect `window.__VISION_DIAGNOSTICS__` in browser DevTools for the privacy-preserving last-30-events interaction trace (contains zero raw images and zero bearer tokens).

---

## 2. Bottle / Product Labels Are Hard to Read
- **How Targeted Reading Works (L24):** Reading questions (*"Read the bottle"*, *"What is written on it?"*, *"What are the ingredients?"*, *"Can you read the smaller text?"*) capture a higher-quality frame (`jpegQuality: 0.94`), crop to the detected bottle/hand region, run autocontrast/sharpening + 90°/270° rotated OCR retries, extract requested sections verbatim, and fuse with local `qwen2.5vl:3b` (`evidence_source: "vlm_label_reading"`) when curved/glossy bottles defeat Tesseract alone.
- **Physical Fixes:** Hold the bottle 20–35 cm from the camera, rotate the printed side directly toward the lens, and tilt slightly away from overhead glare.

---

## 3. Local VLM (`qwen2.5vl:3b`) Offline or Slow First Turn
- Run the reproducible health check:
  ```bash
  ~/.venvs/visionassistant-agent/bin/python -B scripts/health_check.py --require-vlm
  ```
- If `ollama_vlm` reports unreachable: start Ollama (`ollama serve`) and ensure `qwen2.5vl:3b` is installed (`ollama pull qwen2.5vl:3b`).
- To eliminate the ~15–22 s cold-load penalty on the very first visual question, launch with:
  ```bash
  ./scripts/run_full_app_local.sh --mode full
  ```
- On memory-constrained runs, use `./scripts/run_full_app_local.sh --mode lightweight` (YOLO + OCR only).

---

## 4. Browser Speech Recognition Offline / iPhone Safari Constraints
- Browser `SpeechRecognition` is transparently marked `isOfflineCapable: false, usesVendorService: true` and requires internet connectivity.
- Check local offline STT status at `GET http://127.0.0.1:8000/api/v1/companion/stt/status`. To enable true offline Whisper STT without browser vendor dependency, install `whisper-cpp` (`brew install whisper-cpp`) + `ggml-base.bin` (~142 MB) and export `WHISPER_MODEL_PATH=/path/to/ggml-base.bin`.
- On **iPhone 16 Safari** over LAN, `getUserMedia` requires **HTTPS** (e.g., local TLS cert via `mkcert`); iOS Safari also requires an explicit tap/gesture to unlock audio and does not support `navigator.vibrate` (gracefully degraded to no-op).

---

## 5. Port Conflicts or Stale Service Worker Assets
- Override default ports cleanly if `8000` or `5500` are busy:
  ```bash
  BACKEND_PORT=8005 FRONTEND_PORT=5505 ./scripts/run_full_app_local.sh --mode full
  ```
- If browser caches stale JS modules, hard-reload (`Cmd+Shift+R`) or unregister the Service Worker in DevTools → Application → Service Workers.
