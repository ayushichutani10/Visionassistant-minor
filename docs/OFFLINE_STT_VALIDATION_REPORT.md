# VisionAssistant — Offline Speech Recognition Validation Report (Phase A38)

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai`  
**Branch:** `feat/advanced-ai-intelligence`  
**Engine:** `faster-whisper 1.2.1` (`base`, int8 CTranslate2, `~145 MB`, 100% offline, strictly in-memory `io.BytesIO` PCM decoding with zero disk writes).

> [!IMPORTANT]
> **Physical Microphone Status:** Live human microphone testing in real rooms with varied voices, accents, and ambient acoustics has **NOT** been performed during this autonomous sprint. All measured metrics below come from reproducible macOS TTS audio fixtures, synthetic Gaussian noise mixing (`12 dB`, `15 dB`, `18 dB` SNR), quiet-gain scaling (`0.25×`), pure silence, and malformed-payload stress tests.

---

## 1. Phase A38 Engineering Upgrades (`backend/app/services/local_stt.py`)

1. **In-Memory Quiet-Audio Peak Normalization (`_normalize_pcm_wav_if_quiet`):**
   - Automatically detects low-amplitude non-silent 16-bit PCM WAV captures (above silence floor but below peak threshold) and normalizes peak amplitude to `-3 dBFS` purely in memory (`zero` temporary files written to disk).
   - Preserves pure silence detection (`is_silence=true` returns immediately without amplifying background hiss into Whisper hallucinations).
2. **Multilingual Indic Decoding Improvements:**
   - Increased decoding beam width to `beam_size=2` for `hi` and `ta` requests while keeping `en` fast (`beam_size=1`).
   - Refined domain-neutral Devanagari (`hi`) and Tamil (`ta`) initial script prompts to stabilize native-script output without biasing toward specific benchmark sentences.
   - **Direct Impact:** Fixed Phase A31's Hindi STT failure (`stt_11`, `"तस्वीर में कितने लोग हैं?"`), bringing clean + quiet Hindi fixture accuracy to **`3 / 3 (100.0%)`** on A40.
3. **Physical Microphone Testing Utility (`scripts/test_physical_mic_stt.py`):**
   - Built a standalone developer CLI tool supporting `--status`, `--wav <file.wav>`, and `--record <seconds>` (using `sounddevice`/`arecord`/`sox` when installed, or external WAV recording) against `LocalSpeechService` or a live backend URL, plus an interactive prompt checklist for EN/HI/Hinglish/TA/Tanglish manual verification.
   - Verified CLI status execution (`--status`): confirmed `backend=faster_whisper`, `model=base`, `is_offline_capable=True`, `supported_languages=['en', 'hi', 'ta', 'auto']`.

---

## 2. Reproducible A40 Offline STT Robustness Evaluation (`tier_a38_offline_stt`)

Executed against live `faster-whisper` `base` (int8) on Apple Silicon M4 via `backend/evaluation/a40_release_candidate_eval.py`:

| Metric | Measured Result |
| --- | --- |
| Total A38 Robustness Cases | **10** |
| Passed | **8 / 10 (80.0%)** |
| Silent / Crash Failures | **0** |
| Warm Transcription Latency (`n=9` non-silence) | Median **`475.3 ms`**, p95 **`626.0 ms`**, max **`626.0 ms`** |
| All 10 Cases (incl. silence short-circuit) | Median **`482.9 ms`**, p95 **`638.7 ms`** |

### Condition Breakdown
- **Clean English, Quiet English (`0.25×` gain normalized), `18 dB` SNR Noisy English:** **Pass**
- **Clean Hindi, Quiet Hindi (`0.25×`), & previously failing `"तस्वीर में कितने लोग हैं?"`:** **Pass (`3 / 3 = 100.0%`)**
- **Clean Tamil & Pure Silence (`is_silence=true`):** **Pass**
- **Malformed Audio / Oversized (`> 5 MB` / `> 30 s`) / Unsupported MIME / Concurrency & `503` Fallback:** Covered and passing in automated regression suite (`1,308/1,308` tests).

### Transparent Failure Analysis (2 Honest Failures under Heavy Synthetic Noise)
| Case ID | Condition | Ground Truth | Whisper `base` Output | Root Cause |
| --- | --- | --- | --- | --- |
| `stt40_04` | `en`, `15.0 dB` SNR white noise, `1.0×` scale (`626.0 ms`) | *"Read the expiry date."* | `"Read the X-Fiery date"` | Phonetic confusion on `"expiry"` under moderate-heavy broadband noise on quantized `whisper-base` (`145 MB`). |
| `stt40_10` | `en`, `12.0 dB` SNR white noise, `0.25×` quiet scale (`375.9 ms`) | *"Is this bottle open?"* | `"If you've got a weapon"` | Combined quiet capture + heavy `12 dB` SNR broadband noise exceeds `whisper-base` int8 acoustic floor. |

---

## 3. Browser Fallback & Operational Recommendations
1. **Online Environments:** Keep browser Web Speech API / native OS dictation (iOS Siri / macOS Dictation) available as primary or automatic fallback in noisy environments (`< 18 dB` SNR) and for long Tamil/Hindi utterances.
2. **Offline / Restricted Environments:** `POST /api/v1/companion/stt/transcribe` delivers sub-second (`~475 ms` median) 100% offline transcription in quiet and lightly noisy environments.
3. **Graceful Degradation:** Setting `LOCAL_STT_ENABLED=false` or running in core-only mode cleanly returns `HTTP 503` (`code: "local_stt_unavailable"`, `fallback: "browser_web_speech"`).

---

## 4. Physical Microphone Validation Procedure (Pending Human Execution)

Run the included CLI utility in a real quiet room and a noisy room (fan/traffic/TV):
```bash
cd /Users/ayushichutani/Desktop/ayushicodes/Visionassistant-backend-ai
/Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B scripts/test_physical_mic_stt.py --status
/Users/ayushichutani/.venvs/visionassistant-agent/bin/python -B scripts/test_physical_mic_stt.py --wav /path/to/recorded_clip.wav --lang auto
```
Complete Section 3 of [`docs/PHYSICAL_ACCESSIBILITY_TEST_PLAN.md`](PHYSICAL_ACCESSIBILITY_TEST_PLAN.md) with real EN, HI, Hinglish, TA, and Tanglish speakers before signing off on live microphone accuracy.
