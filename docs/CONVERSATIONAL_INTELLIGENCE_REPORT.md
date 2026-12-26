# VisionAssistant — Conversational Visual Intelligence Report (Phase A37)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Scope:** Multi-turn visual memory, object-reference resolution, perceptual frame freshness, context switching, and multilingual follow-ups (EN, HI, Hinglish, TA, Tanglish). **Zero `frontend/` files modified.**

---

## 1. Objectives & Problem Statement

In multi-turn visual assistance (e.g., *"What am I holding?"* → *"What colour is it?"* → *"What is written on it?"* → *"Is its cap open?"* → *"What is beside it?"* → *"Can you read the label again?"*), two opposite failure modes must both be prevented:
1. **Lost Context on Same-Object Follow-Ups:** Repeating pronouns (*"it"*, *"its"*, *"यह"*, *"इसका"*, *"ispe"*, *"இது"*, *"idhu"*) without maintaining the referenced object forces blind users to re-explain every turn.
2. **Stale Context Contamination on Scene Switches:** If the user puts down a purple jar and holds up a brand-new orange notebook while asking *"What colour is it?"*, carrying forward prior turn text (`"purple jar"`) biases a small 3B VLM into repeating the stale object or colour.

---

## 2. Implemented Upgrades

### 2.1 Perceptual `frame_dhash` Context-Switch Detection (`backend/app/services/visual_memory.py`)
- Extended `VisualMemory` session records to store a 64-bit perceptual difference hash (`frame_dhash`) alongside each analyzed frame's bounded metadata (objects, OCR summary, primary subject, timestamp).
- Added `is_context_switched(previous_dhash, current_dhash, threshold=18)` computing Hamming distance across consecutive visual turns.
- When `hamming_distance >= 18` bits on a fresh image in `hybrid_visual.py` and `visual_query.py`, prior-object `conversation_history` is automatically cleared before constructing the VLM prompt—preventing stale prior-scene contamination while still allowing explicit comparison questions (*"What changed since the previous image?"*) to inspect bounded prior-scene summaries safely.

### 2.2 Expanded Multilingual Follow-Up & Reference Resolution (`backend/app/agent/followups.py`, `backend/app/services/visual_query.py`)
- Expanded natural pronoun, attribute, and repeat-reading resolution across English, Hindi, Hinglish, Tamil, and Tanglish:
  - Container state: *"Is its cap open?"*, *"क्या इसका ढक्कन खुला है?"*, *"iska dhakkan khula hai kya?"*, *"இதன் மூடி திறந்திருக்கிறதா?"*, *"idhu cap open aa?"*
  - Spatial neighbor: *"What is beside it?"*, *"इसके पास क्या है?"*, *"iske bagal mein kya hai?"*, *"இதன் பக்கத்தில் என்ன இருக்கிறது?"*
  - Re-reading label: *"Can you read the label again?"*, *"लेबल फिर से पढ़ो"*, *"label phir se padho"*, *"லேபிளை மீண்டும் படி"*
  - Temporal diff: *"What changed since the previous image?"*, *"पहले से क्या बदला है?"*, *"munnadi vida enna maarirukku?"*
- Preserved strict session isolation (`session_id` + bearer token + `X-Expected-Revision` optimistic locking) and bounded memory eviction (`MAX_MEMORY_TURNS`, zero raw image retention on disk).

---

## 3. Verification & Independent Holdout Evidence

| Verification Check | Scenario | Result | Observed Latency |
| --- | --- | --- | --- |
| Unit & Regression (`test_a35_a39_generalization_and_robustness.py`) | `VisualMemory.is_context_switched()` Hamming threshold (`< 18` same scene vs `>= 18` new scene), multilingual follow-up routing | **Pass (`1,308/1,308` full suite)** | `< 10 ms` |
| A40 Untouched Holdout (`rc_29` — `multi_turn_memory`) | Turn 1: `"What am I holding?"` on unseen purple jar | **Pass (1 / 1)** | `6,305.5 ms` (uncached fresh VLM) |
| A40 Untouched Holdout (`rc_30` — `multi_turn_scene_switch`) | Turn 2 (same session, new frame — orange notebook): `"What colour is it?"` | **Pass (1 / 1)** — reported orange, zero purple carryover! | **`537.9 ms`** |
| Warm Same-Frame Follow-Up VLM (M4 Benchmark) | Follow-up questions on cached visual frame (`n=10`) | **Verified** | Median **`618.5 ms`** |

---

## 4. Remaining Limitations
- **Physical Hand-Swapping in Real Video Streams:** On a real webcam where a user's torso/background remains largely stationary (70%+ of frame pixels unchanged) while a small object in their hand changes, a global full-frame `dHash` may register `< 18` bits of change. Future work (post-RC) should additionally compute a hand/center-crop `dHash` for finer-grained held-object switch detection.
- **No Unsupervised Validation Claim:** Multi-turn conversational coherence with real spoken follow-ups and screen readers requires human physical trials (`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`).
