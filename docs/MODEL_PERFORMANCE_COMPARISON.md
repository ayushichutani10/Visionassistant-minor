# VisionAssistant — Local Model Performance & Apple Silicon M4 Comparison (Phases A26 & A27)

- **Hardware Platform:** MacBook Air M4 (Apple Silicon), 16 GB unified memory, macOS arm64, Python 3.11.18
- **Disk Floor Enforced:** `>= 15.0 GB` free storage (`17.63 GB` free after all sprint work — **preserved**)
- **Privacy / Cost Invariant:** 100% local-only execution (`AGENT_CLOUD_ALLOWED=false`, loopback Ollama `127.0.0.1:11434`, zero external APIs)

---

## 1. Empirical Apple Silicon M4 Profiling of Ollama `qwen2.5vl:3b`

Before optimizing image resolution, we directly profiled `qwen2.5vl:3b` (`fb90415cde1e`, `3.2 GB` on disk, `759 MB` VRAM, `100% GPU` Metal via Ollama `llamacpp`) on real photo `zidane.jpg` across four resolutions:

| Input Resolution Cap | Encoded Image Size | `prompt_eval_count` | `prompt_eval_duration` | `eval_duration` (`tokens`) | Total Latency |
| --- | --- | --- | --- | --- | --- |
| `448 × 448` | `448 × 252` | `1,064` tokens | `5,845 ms` | `329 ms` (`16` tok, ~49 tok/s) | `6,214 ms` |
| `336 × 336` | `336 × 189` | `1,064` tokens | `5,898 ms` | `372 ms` (`17` tok, ~46 tok/s) | `6,282 ms` |
| `280 × 280` | `280 × 158` | `1,107` tokens | `6,207 ms` | `201 ms` (`10` tok, ~50 tok/s) | `6,421 ms` |
| `224 × 224` | `224 × 126` | `1,064` tokens | `6,119 ms` | `345 ms` (`16` tok, ~46 tok/s) | `6,480 ms` |

### Key Empirical M4 Findings
1. **Fixed Vision-Grid Floor in Ollama `llamacpp`:** Downscaling below `448 px` yields **zero speedup** (`~5.85–6.2 s` per fresh unique frame) because Ollama's Qwen2.5-VL vision preprocessor expands smaller frames to a ~1,064-token vision grid anyway. Keeping a uniform **`448 × 448` (`quality=85`)** cap preserves fine small-object/text sharpness without latency penalty.
2. **Vision KV-Cache Reuse (`15×` Speedup on Follow-Ups):** When consecutive queries share the same frame and uniform `448 px` encoding (without arbitrary spatial cropping that busts the cache), Ollama skips vision prefill and responds in **`340–637 ms`** (~45–50 tok/s on Metal GPU!).
3. **Deterministic-First Routing Impact:** Moving multilingual counting (`EN/HI/Hinglish/TA/Tanglish` → `YOLO11n`, `~42 ms`) and structured receipt/medicine/document OCR (`Tesseract + document_understanding`, `~55 ms`) ahead of VLM reduced VLM calls on A19 from `19 → 13`, cutting overall median latency from **`366.6 ms → 63.1 ms`** and VLM median latency from **`6,820.0 ms → 637.1 ms`** (`456.8 ms` warm across A31).
4. **Sampler & Prompt Optimization:** Compressing the system prompt by ~50%, setting dynamic `num_ctx` (`1024` single-turn / `1536` multi-turn or OCR), bounding `num_predict` (`72` concise / `140` detailed), and setting **`repeat_penalty: 1.18`** eliminated degenerate Tamil token loops at the sampler level while reducing tail generation latency.

---

## 2. Candidate Local Vision-Language Models Evaluated (Decision Matrix)

| Candidate Model | License | Disk Size | M4 Compatibility | Disk Floor Check (`17.63 GB` free, floor `15 GB`) | Decision |
| --- | --- | --- | --- | --- | --- |
| **`qwen2.5vl:3b` (Selected Production VLM)** | Apache-2.0 (Qwen2.5-VL) | `3.2 GB` (already installed) | `100% GPU` Metal via Ollama (`724–759 MB` VRAM) | **PASS** (`0 GB` additional disk) | **KEEP & OPTIMIZE** — `97.2%` A19 strict, `81.2%` unseen holdout, `0.46–0.64 s` warm median |
| `moondream` (1.8B) | Apache-2.0 | `~1.7 GB` | Metal via Ollama | Previously benchmarked in Phase L2 | **REJECTED in L2** — weaker multilingual (HI/TA), weaker OCR/reasoning than `qwen2.5vl:3b` |
| `gemma3:4b` | Gemma Terms of Use | `~3.3 GB` | Metal via Ollama | **BLOCKED BY DISK FLOOR** (would drop free space to `~14.3 GB < 15.0 GB`) | **DEFERRED** — incompatible with strict `15 GB` free-storage invariant |
| `qwen2.5vl:7b` | Apache-2.0 | `~6.0 GB` | Metal via Ollama | **BLOCKED BY DISK FLOOR** (would drop free space to `~11.6 GB < 15.0 GB`) | **DEFERRED** — exceeds M4 local disk budget |
| `nemotron-3-super:cloud` | Cloud hosted | Remote | Cloud only | Forbidden (`AGENT_CLOUD_ALLOWED=false`) | **STRICTLY EXCLUDED** — violates local-only privacy & zero-paid-API rules |

---

## 3. Lightweight Local Hand-Landmark Evaluation (Phase A25)
- **MediaPipe Hand Landmarker:** Not pre-installed (`mediapipe` not present in `~/.venvs/visionassistant-agent`); installing adds heavy binary/protobuf dependencies and risks breaking pinned `requirements-lock-macos-arm64-py311.txt`.
- **Selected Production Approach:** Fast local OpenCV YCrCb+HSV skin-contour localization with upper-face masking (`hand_localization.py`, `< 5 ms`, zero extra dependencies), skipped automatically on non-hand queries (Phase A14), paired with chromatic foreground HSV prioritization (wood/tan fix) and `qwen2.5vl:3b` open-vocabulary visual grounding.

---

## 4. Offline Speech Recognition Engine Evaluation (Phase A27)

| Engine | License | Disk Impact | Warm M4 Latency | Offline Privacy | Fixture Validation Result (`a31_comprehensive_eval.py`) |
| --- | --- | --- | --- | --- | --- |
| **`faster-whisper 1.2.1` (`base` int8 CTranslate2)** — **INSTALLED & ACTIVE** | MIT | `~0.35 GB` total (wheels + `145 MB` int8 weights; **`17.63 GB` free maintained**) | **`303–380 ms`** warm (`cpu_threads=4`, NEON int8) | **100% Offline** (`io.BytesIO` in-memory decoding; zero raw-audio disk writes) | **`19/20 (95.0%)`** on synthetic macOS TTS fixtures (`en` 8/8, `hi` 2/3, `ta` 3/3, validation/503 6/6) |
| `whisper.cpp` CLI | MIT | `~150 MB` (`ggml-base.bin`) | Similar | Supported via `WHISPER_MODEL_PATH` | Supported as optional fallback if user installs `whisper-cpp` via Homebrew |
| `faster-whisper` (`small`/`medium`) | MIT | `~480 MB – 1.5 GB` | Slower (`1.2–3.5 s`) | Local | Deferred to preserve M4 storage/RAM headroom; configurable via `FASTER_WHISPER_MODEL` env var |
