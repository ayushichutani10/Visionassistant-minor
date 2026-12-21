# VisionAssistant — Accessibility User Guide (Phase L19)

VisionAssistant is a voice-first visual companion built for low-vision and blind users, running locally on your computer with private in-memory camera analysis.

> **Important Safety Notice:** VisionAssistant is an academic assistive prototype. **Never** rely on it for crossing streets, navigating stairs or traffic, medical/dosage decisions, or confirming whether food or medicine is safe to consume.

---

## 1. Quick Start
1. Launch the local servers:
   ```bash
   ./scripts/run_full_app_local.sh --mode full
   ```
2. Open `http://127.0.0.1:5500` (or `http://127.0.0.1:5500/?launch=voice` for immediate Voice First focus).
3. Select **Start Assistance** (or press `Space` / `Enter`). Allow camera and microphone permissions when your browser asks.
4. Wait for the spoken confirmation, then ask naturally—no memorized command codes required.

---

## 2. Everyday Questions You Can Ask
Speak naturally in **English, Hindi, Tamil, Hinglish, or Tanglish**:
- **Held objects:** *"What am I holding?"*, *"What is in my hand?"*, *"Mere haath mein kya hai?"*, *"En kaiyil enna irukku?"*
- **Follow-ups in context:** *"What colour is it?"*, *"Is it damaged?"*, *"Can you see it better now?"*, *"What is written on its side?"*
- **Text & Expiry:** *"Read this label"*, *"When does this expire?"*, *"Is packet par kya likha hai?"*
- **Scene & Location:** *"What is in front of me?"*, *"Where is the bottle?"*, *"What changed?"*
- **Multiple objects:** *"What are these?"* → *"What colour is the smaller one?"*

---

## 3. Direct Voice Controls (Instant Response)
Say any of these at any time (also supported in Hindi and Tamil):
- **Stop / Cancel / Wait** — stops speech immediately.
- **Repeat** — repeats the last spoken answer.
- **Speak slower / Speak faster** — adjusts speech rate.
- **Pause / Resume** — pauses or resumes camera observation.
- **Quiet mode** — speaks only when you ask a direct question.
- **Conversational mode** *(default)* — answers questions with short session context.
- **Awareness mode** — announces meaningful scene changes calmly without spamming repeats.
- **Stop assistance** — turns off camera, microphone, and clears temporary visual memory.

---

## 4. Camera Positioning Tips
- Hold small objects (glasses, keys, pens, medicine packets) about **20–35 cm** from the camera in good light.
- If the image is too dark, blurry, glared, or cut off at the edge, VisionAssistant will tell you specifically how to adjust rather than guessing.
- Sighted helpers can inspect the right-hand **Live Camera Workspace** to see the live feed, exact analysed frame, active model, detected boxes, and evidence provenance (`fresh_frame`, `earlier_image`, `memory_only`).

---

## 5. Privacy & Offline Honesty
- **Camera frames:** Processed locally in memory (`YOLO11n + Tesseract OCR + OpenCV + Ollama Qwen2.5-VL 3B`). Never uploaded to external servers or saved to disk by default.
- **Voice input (Browser Web Speech):** Browser speech recognition may send audio through your browser vendor's speech service and requires internet access; local visual analysis remains functional offline when typing or using Manual/Advanced controls.
- **Currency recognition:** Currently disabled until human verification of the self-captured Indian banknote dataset and independent model validation are complete.
