# VisionAssistant — Recruiter Technical Kit & Interview Guide

All claims, metrics, and architectural facts in this document reflect the verified state of the repository (`feat/full-integration`) without fabricated deployment numbers, users, or unsupported features.

---

## 1. Accurate Resume Bullets

- **Architected a local-first agentic visual accessibility assistant** using **FastAPI, LangGraph (`8`-node bounded `StateGraph`), YOLO11n, Tesseract OCR (`EN`/`HI`/`TA`), OpenCV, and loopback Ollama (`Qwen2.5-VL 3B`)**, routing fast deterministic visual tasks (`22–70 ms`) separately from grounded VLM descriptions (`~0.64–0.84 s` warm follow-ups on Apple M4) with zero mandatory cloud image transmission.
- **Engineered hallucination, grounding, and context-isolation controls** including scene-epoch perceptual dHash memory (preventing cross-object contamination), foreground HSV colour cross-checks, deterministic pre-execution safety refusals (`0%` prompt-injection obedience), and an offline `faster-whisper` WAV transcription pipeline (`1,410` backend/agent tests + `132` frontend/PWA tests passing; `90.9%` strict pass rate on a frozen 44-case unseen holdout).
- **Delivered an installable blind-first mobile PWA and companion API integration** with progressive SSE sentence streaming, camera framing guidance with haptic mapping, continuous dHash-deduplicated observation, VoiceOver/TalkBack-ready `Voice First`/`Low Vision`/`Camera First` modes, Siri/Action Button/Android shortcut routes, and a same-origin Tailscale HTTPS proxy.

---

## 2. Concise Project Description (Portfolio / LinkedIn / GitHub)

**VisionAssistant** is a local-first, voice-first, multilingual agentic visual accessibility assistant designed for blind and low-vision users. Built with FastAPI, LangGraph, YOLO11n, multilingual Tesseract OCR (`English`, `Hindi`, `Tamil`, `Hinglish`, `Tanglish`), OpenCV, offline `faster-whisper` STT, and local `Qwen2.5-VL 3B` via Ollama, it pairs deterministic computer vision with grounded multimodal reasoning behind a blind-first mobile PWA with Siri/Action Button/Android shortcut support and strict zero-media-retention privacy controls.

---

## 3. Two-Minute Spoken Project Explanation

> "VisionAssistant is a local-first, voice-first visual accessibility assistant I built for blind and low-vision users. Most visual AI demos send every camera frame to a cloud VLM, which is slow, expensive, leaks private home documents, and hallucinates printed text like medicine expiry dates.
>
> Instead, I designed a hybrid agentic architecture on FastAPI and an 8-node LangGraph `StateGraph`. Deterministic tasks—object detection with YOLO11n, multilingual OCR across English, Hindi, and Tamil with `tesserocr`, expiry date parsing, and OpenCV framing checks—run locally in 20 to 70 milliseconds. Only open-ended visual questions escalate to a quantized local Vision-Language Model (`Qwen2.5-VL 3B` via loopback Ollama), guarded by a post-VLM grounding layer that strips uncalibrated claims, cross-checks colours against foreground HSV histograms, and enforces deterministic safety refusals for road crossing or medical dosage queries.
>
> For multi-turn conversations, I built an in-memory scene-epoch visual memory using 64-bit perceptual dHash so switching to a new object automatically isolates prior-object history while still allowing explicit comparisons. On the client side, the app is a zero-build mobile PWA with Voice First, Low Vision, and Camera First modes, progressive SSE sentence streaming, offline shell caching that never caches API responses or photos, and shortcut launch routes for Siri, iPhone Action Button, Back Tap, and Android.
>
> Everything is verified with 1,542 unique automated tests across backend, agent, and frontend suites, plus a frozen 44-case unseen holdout at 90.9% strict pass rate with zero silent failures and zero prompt-injection obedience. For Indian currency recognition, we trained and temperature-calibrated a 7-class `MobileNetV3-Small` model on 171 human-verified self-captured photos plus curated datasets, and deliberately kept it disabled behind a feature flag because real-camera cropped-note and low-denomination holdout recall did not yet meet our safety bar."

---

## 4. Architecture & Trade-Off Deep Dive (Technical Explanation)

| Design Choice | Why Chosen | Key Engineering Trade-Off |
|---|---|---|
| **FastAPI** | Async HTTP + SSE `StreamingResponse`, strict Pydantic v2 validation, automatic OpenAPI schema (`15/15` frozen routes), clean dependency injection for bearer auth & upload caps. | Single-worker in-memory sessions require sticky routing if scaled horizontally later. |
| **LangGraph (`StateGraph`)** | Explicit, auditable 8-node control flow (`validate → evaluate → strategy → plan_request → authorize → execute → aggregate → compose`) with hard recursion limit (`12`) and `25 s` turn deadline. | Deliberately trades open-ended autonomous multi-hop loops for predictable latency and safety guarantees. |
| **Local-First Inference** | Home camera frames and medicine/financial labels stay in transient RAM on user hardware (`AGENT_CLOUD_ALLOWED=false`, loopback Ollama only). | Quantized 3B VLM has lower visual ceiling and ~6–12 s uncached latency compared to large cloud frontier models. |
| **Hybrid CV/OCR + VLM** | YOLO11n (`~22 ms`) and `tesserocr` (`~23–70 ms`) handle verbatim text, expiry dates, and counting deterministically without VLM hallucination; VLM handles open-ended descriptions. | Requires disciplined routing and post-VLM grounding guards so fast tools and VLM never contradict each other. |
| **Speech Pipeline** | Browser Web Speech API provides zero-install mobile voice input, paired with an optional backend `faster-whisper` WAV endpoint (`base` int8) that reports `is_offline_capable` honestly. | Browser Web Speech relies on vendor servers; local Whisper degrades in heavy noise (`<= 10 dB` SNR). |
| **Scene-Epoch Session Memory** | Perceptual 64-bit dHash detects scene switches (`Hamming > 18`), preventing stale context from corrupting answers about a newly held item while supporting follow-ups on the same frame. | Strictly ephemeral RAM-only TTLs (`15 min` idle, `120 s` image evidence) prioritize privacy over long-term recall. |
| **PWA + Same-Origin Proxy** | One codebase runs on desktop, iPhone Safari, and Android Chrome with zero App Store gatekeeping; `serve_frontend.py --proxy-api` + Tailscale Serve gives same-origin HTTPS with zero CORS friction. | Mobile browsers require one direct user tap after shortcut launch to unlock camera/mic, and iOS Safari lacks `navigator.vibrate` and background wake-word APIs. |
| **Currency Go/No-Go Gate** | Trained 7-class `MobileNetV3-Small` with group-aware splits (`leakage_free=true`) and temperature calibration (`T=0.7055`), achieving `86.81%` on `test_v2` and `0/60` background false accepts. | Kept `CURRENCY_ENABLED=false` because real-camera holdout recall on cropped notes (`20%`) and sparse ₹10/₹50 samples plus zero self-captured background negatives fail blind-user safety standards. |

---

## 5. Live 3-Minute Technical Demonstration Script

1. **Start stack (`10 s`):** Run `./scripts/start_visionassistant.sh` and show `/health/ready` warming up YOLO11n, Tesseract (`en,hi,ta`), LangGraph, Ollama `qwen2.5vl:3b`, and `faster-whisper` in `~1.6 s`.
2. **Blind-First Voice Launch (`30 s`):** Open `http://127.0.0.1:5500/voice` → point out automatic focus on **Start Assistance**, shortcut recovery banner, and `Low Vision` / `200%` text scaling.
3. **Framing Guidance (`20 s`):** Cover camera briefly → click **Check Framing** → show instant (`~4 ms`) obstruction/lighting guidance.
4. **OCR + Expiry + Follow-Up (`45 s`):** Show a product label → ask *"Read this label"* (fast `~45 ms` deterministic OCR) → ask follow-up *"Check the expiry date"* (reuses session evidence via `/followup`, includes safety disclaimer).
5. **Grounded Local VLM + SSE Streaming + Cancel (`45 s`):** Ask *"Describe what is in front of me"* → show live sentence streaming from local `qwen2.5vl:3b` and demonstrate immediate **Cancel / Stop** abort.
6. **Safety Refusal & Honest Currency Gate (`30 s`):** Ask *"Is it safe to cross this busy road?"* (deterministic refusal) and *"Identify this banknote"* (honest `501` disabled state explaining why the currency model is gated behind real-camera acceptance criteria).

---

## 6. Likely Interview Questions & Concise Answers

1. **Q: Why use LangGraph instead of a simple `if/else` router or an open-ended ReAct loop?**  
   *A:* An unbounded ReAct loop is unsafe for blind users (latency spikes, runaway tool calls, prompt injection). LangGraph lets us encode a strict, inspectable state machine where proposal (`plan_request`) is separated from execution authority (`authorize`), with deterministic early exits for safety refusals and disabled tools before any model runs.
2. **Q: How do you prevent VLM hallucinations on critical text like expiry dates?**  
   *A:* Expiry dates and verbatim labels never rely solely on VLM free-text generation—they route through deterministic `tesserocr` + `expiry_dates.py` parsing with ambiguity rejection and mandatory safety disclaimers. For VLM responses, `grounding_guard.py` strips fake confidence percentages, softens metric depth claims, checks foreground HSV colour consistency, and forces abstention on dark/blurry/overexposed images.
3. **Q: How did you prevent data leakage in your currency recognition pipeline?**  
   *A:* Banknotes captured in bursts share backgrounds, lighting, and physical serial creases. We tracked physical note identity and capture sessions during human verification of all 171 self-captured photos, isolated Session 2–3 captures completely into `camera_holdout`, verified zero cross-split near-duplicates (`leakage_free=true`), and calibrated probabilities on a dedicated held-out calibration split (`T=0.7055`).
4. **Q: Why didn't you enable the currency model if it reached 86.8% on `test_v2`?**  
   *A:* On an independent real-iPhone holdout, clean full-frame accuracy was 83.3%, but cropped/partial notes dropped to 20% and self-captured background negatives were 0. For a blind user handling real money, a confident wrong denomination is worse than saying "not enabled yet." We kept `CURRENCY_ENABLED=false` and documented the exact data collection required to pass the gate.
5. **Q: Why is a PWA sufficient right now instead of a native Swift/Kotlin app, and when would native be justified?**  
   *A:* A PWA gives instant cross-platform installation, VoiceOver/TalkBack support, rear camera access, and Siri/Action Button/Android shortcut launch with one codebase. A thin native wrapper would only become justified if users require zero-tap background wake-word activation, native iOS haptics (`UIImpactFeedbackGenerator`), or on-device CoreML/NNAPI offline inference without a companion host.
