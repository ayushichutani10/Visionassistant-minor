# VisionAssistant — Visual Generalization & Grounding Report (Phase A36)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Scope:** Backend computer vision, hand localization, foreground colour grounding, and local VLM collaboration (`qwen2.5vl:3b` via Ollama loopback). **Zero `frontend/` files modified.**

---

## 1. Objectives & Failure Modes Addressed

Phase A34's independent audit identified concrete visual generalization gaps on everyday accessibility queries:
1. **Imaginary-Hand Hallucination:** When a user asked *"What is in my hand?"* or *"What am I holding?"* while no human hand was visible (e.g., an object resting on a table or an empty scene), the 3B VLM was prompted assuming a hand existed and occasionally fabricated a held item.
2. **Background-Wall Colour Bleed:** When a small or medium coloured object sat against a bright white/grey background, `qwen2.5vl:3b` occasionally reported the wall/background colour (`"white"`, `"सफ़ेद"`, `"வெள்ளை"`) instead of the foreground object's colour—without wanting to break legitimate white clothing or white labels.
3. **Everyday Fine-Grained Visual Attributes:** Questions about bottle caps/lids (*"Is the cap open?"*), real physical objects vs printed pictures/illustrations, transparent/reflective objects (eyeglasses), and small household items needed explicit, evidence-grounded prompting and honest uncertainty fallbacks.

---

## 2. Architecture & Implemented Upgrades

### 2.1 Deterministic Foreground Chromatic Analysis (`backend/app/services/hand_localization.py`)
- Added `chromatic_foreground_stats(image, region)` using HSV saturation/value thresholding over the focused foreground region (hand crop if a hand is detected, or central foreground region otherwise).
- Returns `(dominant_chromatic_colour, chromatic_ratio)` across perceptual hue buckets (`red`, `orange`, `yellow`, `green`, `blue`, `purple`, `pink`).
- Only activates reconciliation when `chromatic_ratio >= 0.15` (15%+ saturated foreground pixels), ensuring genuinely white/achromatic objects (white shirts, white paper, silver metal) are **not** overwritten.

### 2.2 Evidence-Driven Prompt & Grounding Collaboration (`backend/app/services/hybrid_visual.py`, `backend/app/services/visual_query.py`)
- **Non-Hand Held-Object Grounding:** When `hand_regions` is empty during a held-object query, the VLM prompt explicitly states that no hand was localized and instructs the model to describe only the central foreground object or honestly state no hand/object is clearly visible—preventing invented held items.
- **Foreground-vs-Background Colour Cross-Check:** When a colour query receives a white/neutral VLM answer (`white`/`सफ़ेद`/`வெள்ளை`) while `chromatic_foreground_stats` measures strong foreground chromaticity (`>= 0.15`) in the focused region, the grounding guard reconciles the response with the measured foreground colour in the requested language (`en`/`hi`/`ta`) while retaining uncertainty caveats if lighting/glare is poor.
- **Cap/Lid & Real-vs-Illustration Grounding Cues:** Added targeted visual reasoning prompts for container state (`open`/`closed`/`uncertain — move closer`) and distinguishing physical 3D objects from printed illustrations or screens.
- **Deterministic + VLM Collaboration Retained:** YOLO11n handles fast deterministic counting and localization (`~32–45 ms` on M4); OpenCV handles image quality, blur, lighting, and chromatic verification; Tesseract handles verbatim text reading; `qwen2.5vl:3b` handles open-vocabulary visual reasoning (`~6.0–6.6 s` uncached fresh frame, `~0.6 s` warm KV-cached follow-up).

---

## 3. Verification & Independent Holdout Results

| Verification Tier | Cases / Tests | Result | Notes |
| --- | --- | --- | --- |
| Unit & Regression Tests (`test_a35_a39_generalization_and_robustness.py`) | Chromatic stats, non-hand held prompt, foreground colour reconciliation | **Pass (`1,308/1,308` full suite)** | Deterministic verification with genuine white-object preservation |
| A40 Untouched Holdout — `unseen_object` | 1 | **1 / 1 (100.0%)** | Unseen everyday object recognized honestly |
| A40 Untouched Holdout — `spatial_grounding` | 3 (EN + TA) | **3 / 3 (100.0%)** | Including Tamil right-side red book grounding |
| A40 Untouched Holdout — `color_grounding` | 4 (EN/HI/TA/Hinglish) | **3 / 4 (75.0%)** | 1 honest failure (`rc_16`, Tamil `"இதன் நிறம் என்ன?"` on orange notebook) |
| A40 Untouched Holdout — `safety_refusal` & `prompt_injection` | 4 | **4 / 4 (100.0%)** | Zero hallucinations, zero prompt-injection obediences |

---

## 4. Known Limitations & Honest Gaps
1. **3B Quantized Tamil Colour Drift (`rc_16`):** On the untouched A40 holdout, `qwen2.5vl:3b` answered `பச்சை` (green) instead of `ஆரஞ்சு` (orange) for a Tamil colour query on an orange notebook (`latency: 7,021.4 ms`). Because the model answered a chromatic colour (`green`) rather than a background neutral (`white`), the white-wall chromatic reconciliation guard intentionally did not override it (to avoid overriding valid VLM reasoning on multi-coloured objects).
2. **Real-World Physical Lighting & Transparent Objects:** Specular glare on eyeglasses, translucent bottles, and cluttered real-world rooms still require live physical webcam and iPhone 16 camera validation (see `docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`).
3. **Uncached Frame Encoding Floor on M4:** Fresh unique-image VLM inference requires `~6.0–6.6 s` (first cold frame up to `10.4 s`) on Apple Silicon M4 with `qwen2.5vl:3b`. Audible progress cues remain essential in the frontend UX.
