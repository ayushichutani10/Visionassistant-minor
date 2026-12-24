# VisionAssistant — Backend Security & Privacy Audit (Phase A17)

**Audited Branch:** `feat/advanced-ai-intelligence`
**Scope:** FastAPI application, LangGraph agent, visual/OCR/STT/continuous-vision services, model endpoints, and dependency hygiene.

---

## 1. Verified Security Controls

| Domain | Enforced Control | Verified By |
| --- | --- | --- |
| **Session Authentication** | 43-char URL-safe bearer tokens (`HTTPBearer`, constant-time compare); all `/api/v1/agent/*` (except `/capabilities`, `/sessions`) and `/api/v1/companion/*` (except `/stt/status`) return `401` without valid token | `test_api.py`, `test_a1_a17_advanced_backend.py` |
| **Session Isolation & Revocation** | Cross-session token access returns `401`; `DELETE /sessions/{id}` revokes token and clears `VisualMemory` + `ContinuousVisionManager` state immediately | `test_l11_security_and_failures.py`, `test_a1_a17_advanced_backend.py` |
| **Image Upload Limits** | Hard `<= 10 MB` stream cap (`limited()`), strict `JPEG/PNG/WebP` magic-byte check, `<= 4096×4096` dimension cap, Pillow decompression-bomb guard, `max_fields=7` multipart cap | `test_preprocessing.py`, `test_api.py`, `test_l11_security_and_failures.py` |
| **Audio Upload Limits (A8)** | Hard `<= 5 MB` stream cap, strict `RIFF/WAVE` 16-bit PCM 8–48 kHz validation, `<= 30 s` duration cap, corrupted/non-WAV rejected with `415`/`422` | `test_a1_a17_advanced_backend.py` |
| **Loopback-Only Local VLM** | `VLM_OLLAMA_HOST` restricted strictly to `http://127.0.0.1:...` or `http://localhost:...`; non-loopback hosts rejected; `AGENT_CLOUD_ALLOWED=false` by default | `test_l11_security_and_failures.py` |
| **Zero Raw Media Persistence** | Camera frames and audio clips are processed strictly in memory (or auto-deleted `NamedTemporaryFile` inside Whisper CLI call only); `VisualMemory` stores bounded text metadata (max 6 turns, 2,048 chars) | `test_l3_l8_memory_multilingual.py`, code audit |
| **Prompt-Injection & Safety Guard** | Deterministic `is_safety_critical_refusal()` executes *before* OCR/VLM on road-crossing, medical-dosage, and food-safety guarantees; `sanitize_vlm_text()` + `grounding_guard.py` treat printed text as untrusted data and strip unsafe guarantees & fake `%` | `test_l11_security_and_failures.py`, `test_l22_l32_targeted_ocr_sse_safety.py`, `test_a1_a17_advanced_backend.py` |
| **CORS & Query-String Hardening** | Explicit `allow_origins` (no wildcard `*`), explicit `allow_headers` allowlist, `AgentQueryGuard` blocks query strings on `/api/v1/agent/*`, `Cache-Control: no-store` on all agent/companion responses | `test_b7_integration_contract.py`, `test_api.py` |
| **Rate / Concurrency Bounding** | Ingress concurrency cap (`<= 8` concurrent requests -> `429`), single-flight `_VLM_SEMAPHORE(1)` protecting M4 unified memory, per-session active turn lock (`409 busy`), bounded `ContinuousVisionManager` (max 64 sessions, 900 s TTL) | `test_api.py`, `test_l11_security_and_failures.py` |
| **Currency Safety Gate** | `CURRENCY_ENABLED=false` hard-enforced (`501` on legacy route, `unsupported` on agent) until human verification of `171` self-captured photos & independent camera evaluation pass | `test_api.py`, `scripts/health_check.py` |
| **Dependency & Secret Hygiene** | `pip check` clean in both `~/.venvs/visionassistant-agent` and `.venv`; zero API keys, `.env` secrets, private photos, or large weights committed | `pip check`, `git status` |

---

## 2. Security Assumptions & Remaining Limitations
- **Local Loopback / Trusted LAN Assumption:** The backend runs over plain HTTP on `127.0.0.1` for local development. Any mobile LAN testing (e.g., iPhone 16 Safari) MUST wrap the backend/frontend behind local TLS (`mkcert` / reverse proxy) so bearer tokens, camera frames, and audio clips are encrypted in transit.
- **No Multi-Tenant User Accounts:** Sessions are ephemeral bearer-token isolated per browser client, not backed by persistent user accounts or OAuth.
- **3B VLM Residual Hallucination Risk:** Prompt-injection obedience is `0%` in automated benchmarks, but small local VLMs can still misread ambiguous/poorly lit items; VisionAssistant must never be used for safety-critical navigation or medical decisions.


---

## Addendum (Phases A24, A27 & A32 Security & Privacy Verification)
- **Zero-Disk Audio Processing (A27):** `faster-whisper` decodes uploaded PCM WAV clips strictly from in-memory `io.BytesIO` buffers — raw user voice audio is never written to temporary files on disk.
- **Medicine & Multilingual Safety Hardening (A23/A24):** Fixed `responses.py` so structured medicine-name readings always preserve localized pharmacist/doctor safety caveats; added multilingual unsafe road-crossing / medical-dosage blocks, sliding-window repetitive n-gram collapse detection, and cross-script leak guards (`20/20` adversarial guard tests passing; `0` prompt-injection obediences across `218` A31 cases).
- **Verified Concurrency & Isolation Stress Testing (A32):** `backend/tests/agent/test_a27_a32_stt_reliability.py` verified cross-session delete isolation (`401`), bounded `ContinuousVisionManager` cap (`<= 64` sessions), concurrent 12-request burst admission control (`200`/`429`, zero `500`s), malformed SVG/corrupt-JPEG rejection (`415`/`422`), `LOCAL_STT_ENABLED=false` graceful `503` degradation, and immediate post-delete token revocation (`204` → `401`).
