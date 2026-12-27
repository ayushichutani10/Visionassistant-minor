# VisionAssistant — Backend Known Limitations & Honest Engineering Boundaries

**Branch:** `feat/advanced-ai-intelligence`  
**Scope:** Ayushi-owned backend, AI/ML, computer vision, OCR, expiry, offline STT, and continuous vision services.

---

## 1. Mandatory Unverified Real-World Boundaries (Human Validation Required)
1. **No Unsupervised Blind/Low-Vision Certification:** Automated unit tests (`1,398` backend+agent, `295` core-only, `33` currency ML) and synthetic/programmatic evaluations (`A19`, `A31`, `A40`, `A42`, `A44`) do **NOT** establish readiness for unsupervised real-world use by blind or low-vision individuals.
2. **No Live Physical Microphone Validation Yet:** Offline STT (`faster-whisper` `base` int8) has been validated on reproducible macOS TTS audio fixtures, quiet gain scaling, silence, and synthetic Gaussian noise (`12–18 dB` SNR), **not** on live human speech across diverse accents, room acoustics, or iPhone/Bluetooth microphones.
3. **No Live Physical Camera Soak Validation Yet:** Specular glare on real curved bottles/eyeglasses, motion blur, dim real-world rooms, and 30+ minute mobile thermal/battery behavior require physical MacBook Air M4 + iPhone 16 VoiceOver trials (`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`).
4. **Currency Recognition Intentionally Disabled:** `CURRENCY_ENABLED=false` remains strictly enforced pending human verification of all `171` self-captured Indian banknote photographs in the isolated `Visionassistant-currency` worktree and subsequent model training/evaluation.

---

## 2. Verified Model & Hardware Limitations (Apple Silicon M4, 16 GB RAM, 100% Local)
1. **Local VLM Uncached Latency Floor (`qwen2.5vl:3b`):**
   - Fresh unique-image VLM queries take **`~6.0–7.7 s`** (up to `~10.2 s` on very first cold frame) due to Ollama vision encoding on M4.
   - Warm same-frame follow-ups drop to **`~0.5–0.9 s`**, and deterministic routes (counting, OCR, expiry, receipts, guidance, continuous `observe`) complete in **`2–190 ms`**.
   - **Frontend mitigation required:** Speak a short non-blocking progress cue (*"Looking now..."*) immediately on fresh visual Q&A requests.
2. **Offline STT Acoustic & Indic Morphology Ceiling (`faster-whisper` `base` int8, `139 MB`):**
   - Phase A44.5 added a `25 ms` noise-floor estimator, gated in-memory STFT Wiener spectral suppression (`0.15 <= floor_ratio <= 0.55`), and adaptive `beam_size=4` on moderate/noisy clips, lifting A40 offline STT robustness to **`10 / 10 (100.0%)`** (`~495 ms` warm median) and A44 unseen English noisy/quiet clips to clean verbatim recognition.
   - Genuine acoustic limits remain on `139 MB` quantized `whisper-base`: uncommon English words still degrade under heavy broadband noise (`<= 10 dB` SNR, e.g. `"expiry"` -> `"F-FIRY"`), noisy Hindi (`15 dB`) can exhibit script-prompt bleed (`"देवनागरी"` in `a44_43`), and Tamil loanwords/inflections can experience phonetic drift (`a44_44`). Keep browser Web Speech / native OS dictation available as automatic online fallback, especially for noisy environments and longer Hindi/Tamil utterances.
3. **Quantized 3B VLM Multilingual, Small-Object & Temporal Nuances (`qwen2.5vl:3b`):**
   - Occasional cross-lingual colour/lexical errors in Hindi (`"लाल-पीले"` for orange in `rc_15`) and rare Tanglish/Tamil colour tokens (`a44_05` `"கொடியம் சாத்தி."` on purple umbrella when no colour word is emitted for pixel contradiction checking).
   - Small minimalist objects without distinct texture (e.g., synthetic white earbuds case in `a44_13`, line-drawn glasses in Hindi `a44_09`) can still be missed or misnamed by a 3B VLM.
   - Multi-turn temporal comparison (`"Is this the same object?"`) immediately following an abrupt scene switch (`fa_23`, `a44_31`) can confuse the 3B VLM when earlier pre-switch turns remain in `conversation_history`.

---

## 3. Resolution Status of A42 Backlog Items & Remaining Post-A44 Limitations

### Resolved in Phase A44 (`722a9b6`, `4fd0b71`)
1. **Overexposed / Clipped-White Frame Short-Circuit (`fa_26`, `fa_24`) — RESOLVED:** Fixed IEEE-754 float precision and near-clipped tolerance in `graph.py` plus `severely_overexposed` / `severely_underexposed` guards in `image_quality.py` and `hybrid_visual.py`. Overexposed and covered-lens frames now return `status="recapture_required"` with localized EN/HI/TA guidance in `4–14 ms` (`0` VLM calls), while white objects (`white_shirt`, white towel, white plate), crisp white receipts, and glowing dark-mode screens pass untouched (`6/6 = 100%` on unseen A44 `lighting_quality`).
2. **Wooden/Beige Surface Hand False Positives (`fa_27`) — RESOLVED:** Upgraded `detect_hand_regions()` with spatial/geometric surface rejection (frame/border skin dominance, full-width/full-height spans, multi-border contact, rectangular planks) and broader 6-tone skin coverage, plus `is_plain_empty_surface()` short-circuiting so empty desks never hallucinate palms (`0` palm hallucinations across A42 and unseen A44).
3. **Non-Spatial Background-Wall Colour Contamination (`fa_15`) — RESOLVED:** Added border-vs-foreground separation (`foreground_background_colour_evidence()`, `locate_foreground_object_box()`) and unified `_has_background_colour_contamination()` across spatial and non-spatial EN/HI/TA/Hinglish/Tanglish queries without altering genuinely white objects.
4. **Expanded Multilingual Safety Refusals (`fa_29`), Out-of-Scope Actions (`fa_31`), & VLM Meta-Hedging (`fa_21`) — RESOLVED:** Deterministic `< 10 ms` EN/HI/TA refusals for intersections/crosswalks/dosage and non-visual transactions (`order groceries`, `book cab`, `pay with credit card`), plus meta-hedge cleanup preserving real visual uncertainty.

### Remaining Open Post-A44 Limitations (Transparent Backlog)
1. **Multi-Turn Temporal Comparison After Scene Switch (`fa_23`, `a44_31`):** When a session switches scenes mid-conversation and the user immediately asks *"Is this the same object?"* on the new scene, `conversation_history` retains pre-switch turns so `qwen2.5vl:3b` may compare against the pre-switch object and reply `"no"`. Truncating or annotating `conversation_history` at `scene_switched` boundaries is a clean post-A44 refinement.
2. **Non-Colour Tamil/Tanglish VLM Output on Colour Queries (`a44_05`):** When `qwen2.5vl:3b` emits corrupted non-colour text (containing neither a neutral nor a chromatic colour token), pixel-contradiction checks do not fire; adding a *"colour query reply must contain a recognized colour word or explicit uncertainty"* guard is a straightforward future hardening step.
3. **Hand Localization Without Dedicated Landmark Model:** OpenCV geometric + multi-skin-tone heuristics eliminate flat wood/beige tabletop false positives, but complex cluttered warm-wood backgrounds with partial hand occlusion in real-world rooms will still benefit from an optional MediaPipe Hand Landmarker if/when environment dependencies are updated.
4. **Stationary-Torso Hand Swap `dHash` Granularity:** Full-frame perceptual `dHash` (`>= 18` bits) reliably catches full scene switches (`100%` across A40, A42, and A44), but if a user's stationary torso occupies >70% of a real webcam frame while swapping small objects in hand, adding a center/hand-crop `dHash` check will further improve switch sensitivity.
5. **Noisy Indic STT Script-Prompt Bleed (`a44_43`, `a44_44`):** On noisy Hindi (`15 dB`), the Devanagari `initial_prompt` can occasionally bleed into low-SNR decoding on `whisper-base` (`139 MB`). Physical microphone trials are required to decide whether to shorten or disable `initial_prompt` on noisy Hindi clips.
