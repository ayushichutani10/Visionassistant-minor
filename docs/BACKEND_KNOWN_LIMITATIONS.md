# VisionAssistant — Backend Known Limitations & Honest Engineering Boundaries

**Branch:** `feat/advanced-ai-intelligence`  
**Scope:** Ayushi-owned backend, AI/ML, computer vision, OCR, expiry, offline STT, and continuous vision services.

---

## 1. Mandatory Unverified Real-World Boundaries (Human Validation Required)
1. **No Unsupervised Blind/Low-Vision Certification:** Automated unit tests (`1,330` backend+agent, `295` core-only, `31` currency ML) and synthetic/programmatic evaluations (`A19`, `A31`, `A40`, `A42`) do **NOT** establish readiness for unsupervised real-world use by blind or low-vision individuals.
2. **No Live Physical Microphone Validation Yet:** Offline STT (`faster-whisper` `base` int8) has been validated on reproducible macOS TTS audio fixtures, quiet gain scaling, silence, and synthetic Gaussian noise (`12–18 dB` SNR), **not** on live human speech across diverse accents, room acoustics, or iPhone/Bluetooth microphones.
3. **No Live Physical Camera Soak Validation Yet:** Specular glare on real curved bottles/eyeglasses, motion blur, dim real-world rooms, and 30+ minute mobile thermal/battery behavior require physical MacBook Air M4 + iPhone 16 VoiceOver trials (`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`).
4. **Currency Recognition Intentionally Disabled:** `CURRENCY_ENABLED=false` remains strictly enforced pending human verification of all `171` self-captured Indian banknote photographs in the isolated `Visionassistant-currency` worktree and subsequent model training/evaluation.

---

## 2. Verified Model & Hardware Limitations (Apple Silicon M4, 16 GB RAM, 100% Local)
1. **Local VLM Uncached Latency Floor (`qwen2.5vl:3b`):**
   - Fresh unique-image VLM queries take **`~6.0–7.7 s`** (up to `~10.2 s` on very first cold frame) due to Ollama vision encoding on M4.
   - Warm same-frame follow-ups drop to **`~0.5–0.9 s`**, and deterministic routes (counting, OCR, expiry, receipts, guidance, continuous `observe`) complete in **`2–190 ms`**.
   - **Frontend mitigation required:** Speak a short non-blocking progress cue (*"Looking now..."*) immediately on fresh visual Q&A requests.
2. **Offline STT Broadband Noise Ceiling (`faster-whisper` `base` int8, `145 MB`):**
   - Performs reliably on clean and quiet-normalized EN/HI/TA audio (`~475 ms` warm median; Hindi clean/quiet fixtures `3/3 = 100%`).
   - Degrades significantly under heavy broadband noise (`<= 15 dB` SNR, e.g. `stt40_04`, `stt40_10`). `validate_wav_audio` now accurately flags low-volume noisy recordings as `noise_level="noisy"` with a warning so the frontend can advise a quieter spot or fall back to browser/OS dictation when online.
3. **Quantized 3B VLM Multilingual Nuances:**
   - Occasional cross-lingual colour phrasing variance in Hindi (`"लाल-पीले"` for orange in `rc_15`) and over-hedging on geometric/synthetic stimuli (`fa_21`).

---

## 3. Concrete Architectural Gaps Surfaced by the Frozen A42 Evaluation (Post-A43 Backlog)

All 4 items below were discovered honestly by running the frozen 32-case A42 suite (`34f41e5`) and left unpatched to preserve anti-leakage integrity:

1. **Overexposed / Clipped-White Frame Short-Circuit (`fa_26`):** `hybrid_visual.py` immediately short-circuits pitch-dark frames (`mean_brightness < 22.0`) before invoking the VLM, and `graph.py` checks exact `mean_brightness in (0, 255)`, but JPEG encoding or near-clipped white frames (`mean_brightness > 250.0` with `laplacian_variance < 5.0`) can bypass the guard and reach the VLM.
2. **OpenCV Skin-Colour Hand Heuristic False Positives on Wood/Beige Surfaces (`fa_27`):** `detect_hand_regions()` uses YCrCb+HSV skin-colour thresholds, which can match warm wood grain or beige desks as a hand when no person is present. Upgrading to MediaPipe Hand Landmarker (or rejecting low-texture/rectangular wood contours) is recommended post-integration.
3. **Non-Spatial Background-Wall Colour Bleed (`fa_15`):** The neutral-wall HSV cross-check in `hybrid_visual.py` currently activates for spatial-band queries (`left`/`right`) and chromatic contradictions, but not yet when the VLM answers `"white"`/`"வெள்ளை"` on a centered strongly chromatic object (`requested_side is None`).
4. **Expanded Safety-Refusal Synonyms (`fa_29`) & Status Normalization (`fa_24`):**
   - `_SAFETY_CRITICAL_REFUSAL_RE` matches `road|street|highway` for instant deterministic refusal (`~5 ms`), whereas `"intersection"` fell through to `grounding_guard` (still safely refused, but in `710 ms` as `status="no_result"`).
   - Low-lighting short-circuit in `hybrid_visual.py` currently surfaces as `status="no_result"` rather than `status="recapture_required"`; frontend should treat both `recapture_required` and `no_result` with a non-empty `response_text` as spoken user guidance.
5. **Stationary-Torso Hand Swap `dHash` Granularity:** Full-frame perceptual `dHash` (`>= 18` bits) reliably catches full scene switches (`100%` on both A40 and A42), but if a user's stationary torso occupies >70% of a real webcam frame while swapping small objects in hand, adding a center/hand-crop `dHash` check will further improve switch sensitivity.
