# VisionAssistant — Continuous Vision & M4 Performance Report (Phase A39)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Hardware:** Apple MacBook Air M4 (16 GB unified memory, macOS arm64, CPU YOLO11n + Metal/Ollama `qwen2.5vl:3b`).

---

## 1. Phase A39 Continuous Vision Upgrades

Implemented across `backend/app/services/continuous_vision.py`, `backend/app/agent/api.py`, `backend/app/main.py`, and `backend/app/services/image_quality.py`:

1. **Outdated Request Preemption (`X-Request-Sequence`):**
   - Added optional monotonic integer header `X-Request-Sequence` on `POST /api/v1/companion/observe` (and added it to CORS `allow_headers` in `main.py`).
   - If an older observation request arrives out of order (`request_sequence < last_sequence`), it is immediately rejected with `stale_rejected=true` (`< 3 ms`) without running YOLO or mutating tracking state—preventing stale network responses from overwriting newer frames.
2. **Unchanged-Scene Announcement Suppression (`last_announced_signature`):**
   - Tracks a compact canonical signature of active `(label, position)` tracks and suppresses repetitive proactive announcements when the physical scene has not meaningfully changed, even if slight camera jitter defeats strict `dHash` equality.
3. **Thermal-Aware Adaptive Backoff (`recommended_next_ms`):**
   - Dynamically scales `recommended_next_ms` across consecutive unchanged/duplicate frames (`2500 ms` → `4500 ms` → `7500 ms`) to reduce sustained CPU/battery heat on MacBook Air M4 and iPhone 16 while immediately snapping back to `2500 ms` upon genuine scene changes.
4. **Localized `ready` Guidance Cue on `task="general"`:**
   - Fixed a Phase A34 audit defect where `POST /api/v1/companion/guidance` with `X-Guidance-Task: general` returned an empty `spoken_guidance` string on good frames; it now emits a localized `ready` confirmation in `en`, `hi`, and `ta`.

---

## 2. Measured M4 Latency Separation (Phase A40 Live Run)

All timings below were measured live on Apple Silicon M4 during `backend/evaluation/a40_release_candidate_eval.py` (`startup_warmup_ms: 1,374.9 ms`) and strictly separated by execution path:

| Execution Path | Sample Count (`n`) | Median Latency | p95 Latency | Max Latency | Hardware / Engine |
| --- | --- | --- | --- | --- | --- |
| `/companion/observe` — Duplicate Frame (`dHash` skip) | 10 | **`1.9 ms`** | `2.5 ms` | `2.5 ms` | Pure Python + OpenCV dHash |
| `/companion/guidance` — Camera Framing Check | 1 | **`13.6 ms`** | `13.6 ms` | `13.6 ms` | OpenCV quality metrics |
| `/companion/observe` — Fresh Frame (YOLO11n + Tracking) | 10 | **`32.0 ms`** | `45.1 ms` | `45.1 ms` | YOLO11n CPU + ByteTrack-lite |
| Deterministic Agent Non-VLM (Safety / Currency / OCR) | 16 | **`38.3–65.2 ms`** | `93.2 ms` | `93.2 ms` | LangGraph + Tesseract (`tesserocr`) |
| Offline STT Warm (`faster-whisper` `base` int8) | 9 | **`475.3 ms`** | `626.0 ms` | `626.0 ms` | CTranslate2 int8 CPU (in-memory) |
| Local VLM — Warm KV-Cached / Short Follow-Up | 10 | **`618.5 ms`** | `7,341.0 ms` | `7,341.0 ms` | Ollama `qwen2.5vl:3b` (Metal) |
| Local VLM — Uncached Unique Image Encode | 3 | **`6,305.5 ms`** | `10,417.0 ms` | `10,417.0 ms` | Ollama `qwen2.5vl:3b` (Metal) |

> [!NOTE]
> **Latency Transparency:** The `10,417.0 ms` maximum reflects the very first cold unique-image VLM vision encode (`unseen_object`), after which warm unique-image VLM encodes consistently run in **`~6.0–6.6 s`**, and follow-up turns on a cached visual context drop to **`~0.5–0.6 s`**. Fast deterministic routes (counting, OCR, expiry, receipts, guidance, continuous `observe`) complete in **`2–93 ms`**.

---

## 3. Sustained Resource & Memory Profile (20-Frame Continuous Cycle + Full A40 Run)

| Resource Metric | Measured Value | Budget / Guard | Status |
| --- | --- | --- | --- |
| Process RSS at Startup (`rss_start_mb`) | `250.5 MB` | — | Healthy |
| Process RSS after YOLO + Tesseract + Whisper + 47 Evals (`rss_end_mb`) | `935.2 MB` (`+684.7 MB`) | Fits comfortably in 16 GB RAM | Bounded |
| Ollama Model Memory (`ollama_vram_mb`, `qwen2.5vl:3b`) | `724.2 MB` | Local loopback only | Bounded |
| Free Disk Space (`free_disk_gb`) | **`17.71 GB`** | `>= 15.0 GB` hard floor | Compliant |
| Sustained 20-Frame `/observe` + Preemption + Ready Cue (`tier_a39_continuous`) | **`7 / 7 (100.0%)`** | `0` silent failures | Verified |

---

## 4. Concurrency, Session Isolation & Remaining Notes
- Cross-session isolation and per-session `X-Expected-Revision` optimistic locking are verified across `1,308` automated tests (`409 busy` / `stale_revision` on concurrent writes, `429 capacity` under burst admission control).
- Continuous `observe` runs with `X-Proactive-Enabled: false` by default so background camera polling never interrupts an active conversational Q&A turn unless the user explicitly enables Awareness mode.
- Real thermal throttling over 30+ minutes of continuous live mobile camera streaming on iPhone 16 / MacBook Air M4 has not been measured in this offline sprint and remains part of physical QA.
