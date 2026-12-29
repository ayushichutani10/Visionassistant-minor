import { validateBackendBaseUrl } from "./api-client.mjs";
import { documentSpeech } from "./ocr.mjs";

export const DEFAULT_RUNTIME_API_BASE_URL = "http://127.0.0.1:8000";
export const BACKEND_URL_STORAGE_KEY = "visionassistant.backendUrl";
export const DEFAULT_AGENT_TIMEOUT_MS = 45_000;
export const DEFAULT_READY_TIMEOUT_MS = 5_000;
export const MAX_FALLBACK_UPLOAD_BYTES = 10 * 1024 * 1024;

const ALLOWED_MODES = new Set(["auto", "object", "ocr", "expiry"]);
const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const SPEECH_LOCALES = { en: "en-IN", hi: "hi-IN", ta: "ta-IN" };
const RESULT_STATUSES = new Set([
  "completed", "partial", "no_result", "recapture_required",
  "clarification_required", "image_required",
  "unsupported", "unavailable", "error", "timeout"
]);

const MAX_STT_AUDIO_BYTES = 5 * 1024 * 1024;
const ALLOWED_GUIDANCE_TASKS = new Set(["general", "ocr", "object"]);

const ERROR_MESSAGES = {
  invalid_request: "The assistant request has invalid options.",
  no_session: "No assistant session is active.",
  busy: "An assistant request is already in progress.",
  cancelled: "The assistant request was cancelled.",
  timeout: "The assistant request timed out. You can retry the last request within 30 seconds.",
  network: "Could not reach the backend service. Check that the server is running and try again.",
  malformed_response: "The backend returned an unexpected assistant response.",
  session_expired: "Your assistant session expired. Starting a fresh session is required.",
  revision_conflict: "The session context changed. Please review the latest response before trying again.",
  retry_unavailable: "The previous request can no longer be retried. Please send a new request.",
  agent_disabled: "The conversational assistant is disabled on this backend. Quick single-photo tools remain available.",
  capacity: "The assistant is busy right now. Please wait a moment and try again.",
  too_large: "The selected photo is too large. Choose an image under 10 MB.",
  unsupported_image: "Only JPEG, PNG, and WebP images are supported.",
  origin_denied: "Could not connect securely to the visual assistant for this address. Restart the server with this HTTPS address allowed.",
  stream_timeout: "I'm taking longer than expected. You can ask me to try again.",
  stream_incomplete: "The connection was interrupted before the answer finished. You can ask me to try again.",
  stt_unavailable: "Local offline speech recognition is unavailable on this server. Browser speech input remains available.",
  unsupported_audio: "Only 16-bit PCM WAV audio clips up to 5 MB are supported.",
  http: "The assistant backend rejected the request."
};

export class AgentClientError extends Error {
  constructor(code, {
    status = null,
    body = null,
    serverCode = null,
    revision = null,
    retryable = false,
    message = null
  } = {}) {
    super(message || body?.message || ERROR_MESSAGES[code] || ERROR_MESSAGES.http);
    this.name = "AgentClientError";
    this.code = code;
    this.status = status;
    this.body = body;
    this.serverCode = serverCode ?? (typeof body?.code === "string" ? body.code : null);
    this.revision = Number.isInteger(revision) ? revision
      : Number.isInteger(body?.revision) ? body.revision : null;
    this.retryable = Boolean(retryable);
  }
}

const isObject = value => value !== null && typeof value === "object" && !Array.isArray(value);

function normalizeLanguage(value) {
  if (value == null || value === "") return null;
  if (typeof value !== "string") {
    throw new AgentClientError("invalid_request", { message: "Language must be a string." });
  }
  const trimmed = value.trim().toLowerCase();
  if (trimmed === "hinglish") return "hi";
  const match = /^(en|hi|ta)(?:[-_][a-z]{2})?$/i.exec(trimmed);
  if (!match) {
    throw new AgentClientError("invalid_request", { message: "Use en, hi, or ta (optionally with a region suffix)." });
  }
  return match[1].toLowerCase();
}

function acceptLanguageHeader(language) {
  const normalized = normalizeLanguage(language);
  if (!normalized) return null;
  return SPEECH_LOCALES[normalized] ?? "en-IN";
}

function normalizeOcrLanguages(ocrLanguages) {
  if (ocrLanguages == null || ocrLanguages === "") return null;
  const values = typeof ocrLanguages === "string"
    ? ocrLanguages.split(",")
    : Array.isArray(ocrLanguages) ? [...ocrLanguages] : null;
  if (!values || !values.length) {
    throw new AgentClientError("invalid_request", { message: "OCR languages must be a non-empty list or comma-separated string." });
  }
  return [...new Set(values.map(item => normalizeLanguage(item)).filter(Boolean))].join(",");
}

function checkTimeout(timeoutMs) {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2_147_483_647) {
    throw new AgentClientError("invalid_request", { message: "Timeout must be a positive integer in milliseconds." });
  }
}

function checkQuery(query) {
  if (typeof query !== "string" || !query.trim() || query.includes("\0") || query.length > 2000) {
    throw new AgentClientError("invalid_request", { message: "Enter a question or instruction (1 to 2000 characters)." });
  }
  return query.trim();
}

function generateUuidV4(uuidFn) {
  if (typeof uuidFn === "function") return String(uuidFn()).toLowerCase();
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID().toLowerCase();
  }
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto?.getRandomValues === "function") {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map(b => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function resolveConfiguredBackendUrl({
  search = globalThis.location?.search ?? "",
  storage = globalThis.localStorage,
  runtimeConfig = globalThis.__VISIONASSISTANT_CONFIG__ ?? null,
  documentObj = globalThis.document ?? null,
  locationObj = globalThis.location ?? null,
  fallback = null
} = {}) {
  try {
    const params = new URLSearchParams(search);
    const fromQuery = params.get("api");
    if (fromQuery) return validateBackendBaseUrl(fromQuery);
  } catch {
    // Ignore invalid query override and fall back cleanly.
  }
  try {
    const saved = storage?.getItem?.(BACKEND_URL_STORAGE_KEY);
    if (saved) return validateBackendBaseUrl(saved);
  } catch {
    // Storage may be unavailable or hold an invalid value.
  }
  try {
    const fromRuntime = runtimeConfig?.apiBaseUrl;
    if (fromRuntime) return validateBackendBaseUrl(fromRuntime);
  } catch {
    // Ignore invalid runtime config.
  }
  try {
    const fromMeta = documentObj?.querySelector?.('meta[name="visionassistant-api-base"]')?.getAttribute?.("content")?.trim();
    if (fromMeta) return validateBackendBaseUrl(fromMeta);
  } catch {
    // Ignore invalid meta tag.
  }
  if (fallback) {
    return validateBackendBaseUrl(fallback);
  }
  // When served over HTTPS (e.g., Tailscale Serve / Caddy reverse proxy), default to
  // same-origin HTTPS to avoid mixed-content blocks on iOS Safari and Android Chrome.
  if (locationObj?.protocol === "https:" && locationObj?.origin && locationObj.origin !== "null") {
    return validateBackendBaseUrl(locationObj.origin);
  }
  return validateBackendBaseUrl(DEFAULT_RUNTIME_API_BASE_URL);
}

/**
 * Converts backend typed `speech_segments` into browser TTS segments.
 * Verbatim OCR segments (`kind === "source"`) are routed through `documentSpeech`
 * so script pronunciation switches cleanly without altering or translating characters.
 */
export function buildAgentSpeechSegments(result, ocrLanguages = ["en", "hi", "ta"]) {
  const defaultLocale = SPEECH_LOCALES[result?.language] ?? "en-IN";
  const segments = Array.isArray(result?.speech_segments) ? result.speech_segments : [];
  const profile = typeof ocrLanguages === "string"
    ? ocrLanguages.split(",").map(s => s.trim()).filter(Boolean)
    : Array.isArray(ocrLanguages) && ocrLanguages.length ? ocrLanguages : ["en", "hi", "ta"];

  const out = [];
  for (const segment of segments) {
    if (!isObject(segment) || typeof segment.text !== "string" || !segment.text) continue;
    if (segment.kind === "source") {
      const runs = documentSpeech(segment.text, profile);
      if (runs.length) {
        out.push(...runs.map(run => ({ ...run, kind: "source" })));
      } else {
        out.push({ text: segment.text, lang: null, document: true, kind: "source" });
      }
    } else {
      const lang = SPEECH_LOCALES[segment.language] ?? defaultLocale;
      out.push({ text: segment.text, lang, document: false, kind: segment.kind ?? "guidance" });
    }
  }
  if (!out.length && typeof result?.response_text === "string" && result.response_text.trim()) {
    out.push({ text: result.response_text, lang: defaultLocale, document: false, kind: "guidance" });
  }
  return out;
}

function isResultEnvelope(body) {
  return isObject(body) &&
    body.schema_version === "1" &&
    typeof body.request_id === "string" &&
    typeof body.session_id === "string" &&
    Number.isInteger(body.revision) &&
    RESULT_STATUSES.has(body.status) &&
    typeof body.response_text === "string" &&
    Array.isArray(body.speech_segments);
}

function isPublicError(body) {
  return isObject(body) && body.status === "error" && typeof body.code === "string" && typeof body.message === "string";
}

/**
 * In-memory conversational agent client aligned with the B7/B8 backend contract.
 * Session bearer tokens are kept strictly in closure memory (never persisted to storage or URLs).
 */
export function createAgentClient({
  baseUrl = DEFAULT_RUNTIME_API_BASE_URL,
  timeoutMs = DEFAULT_AGENT_TIMEOUT_MS,
  readyTimeoutMs = DEFAULT_READY_TIMEOUT_MS,
  fetchImpl = (...args) => globalThis.fetch(...args),
  now = () => Date.now(),
  uuid
} = {}) {
  let root = validateBackendBaseUrl(baseUrl);
  checkTimeout(timeoutMs);
  checkTimeout(readyTimeoutMs);

  let session = null; // { id, token, revision, idleSeconds, lifetimeSeconds, evidenceSeconds, retrySeconds }
  let maxUploadBytes = MAX_FALLBACK_UPLOAD_BYTES;
  let activeController = null;
  let lastTurn = null; // { kind: "analyze"|"followup", sessionId, requestId, expectedRevision, payload, createdAt }

  function clearMemorySession() {
    session = null;
    lastTurn = null;
  }

  function updateRevision(nextRevision) {
    if (session && Number.isInteger(nextRevision) && nextRevision >= session.revision) {
      session.revision = nextRevision;
    }
  }

  function canRetryTurn(turn = lastTurn) {
    if (!turn || !session || turn.sessionId !== session.id) return false;
    const ageMs = now() - turn.createdAt;
    return ageMs >= 0 && ageMs < session.retrySeconds * 1000;
  }

  async function request(path, init, { signal, requestTimeoutMs, controller = new AbortController(), expectNoContent = false }) {
    checkTimeout(requestTimeoutMs);
    if (signal?.aborted) throw new AgentClientError("cancelled");

    const cancel = () => controller.abort("cancelled");
    let handleAbort;
    const aborted = new Promise((_, reject) => {
      handleAbort = () => {
        const reason = controller.signal.reason === "timeout" ? "timeout" : "cancelled";
        reject(new AgentClientError(reason, { retryable: reason === "timeout" || reason === "cancelled" }));
      };
      controller.signal.addEventListener("abort", handleAbort, { once: true });
    });
    signal?.addEventListener("abort", cancel, { once: true });

    const timer = setTimeout(() => controller.abort("timeout"), requestTimeoutMs);
    try {
      const operation = async () => {
        let response;
        try {
          response = await fetchImpl(`${root}${path}`, {
            ...init,
            credentials: "omit",
            cache: "no-store",
            redirect: "error",
            signal: controller.signal
          });
        } catch {
          throw new AgentClientError("network", { retryable: true });
        }
        if (controller.signal.aborted) {
          const reason = controller.signal.reason === "timeout" ? "timeout" : "cancelled";
          throw new AgentClientError(reason, { retryable: true });
        }
        if (expectNoContent && response.status === 204) {
          return { response, body: null };
        }
        try {
          return { response, body: await response.json() };
        } catch (error) {
          throw new AgentClientError(error?.name === "SyntaxError" ? "malformed_response" : "network", {
            status: response.status,
            retryable: error?.name !== "SyntaxError"
          });
        }
      };
      const result = await Promise.race([aborted, operation()]);
      if (controller.signal.aborted) {
        const reason = controller.signal.reason === "timeout" ? "timeout" : "cancelled";
        throw new AgentClientError(reason, { retryable: true });
      }
      return result;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      controller.signal.removeEventListener("abort", handleAbort);
    }
  }

  function mapPublicError(status, body) {
    const serverCode = isPublicError(body)
      ? body.code
      : (isObject(body) && typeof body.code === "string" ? body.code : null);
    if (status === 401) {
      clearMemorySession();
      return new AgentClientError("session_expired", { status, body, serverCode });
    }
    if (status === 403 && serverCode === "origin_denied") {
      return new AgentClientError("origin_denied", { status, body, serverCode, retryable: false });
    }
    if (status === 409) {
      if (serverCode === "stale_revision" && Number.isInteger(body?.revision)) {
        updateRevision(body.revision);
        lastTurn = null;
      } else if (serverCode === "request_conflict" || serverCode === "retry_unavailable") {
        lastTurn = null;
      }
      return new AgentClientError(
        serverCode === "busy" ? "busy"
          : serverCode === "retry_unavailable" ? "retry_unavailable"
          : "revision_conflict",
        { status, body, serverCode, revision: body?.revision, retryable: serverCode === "busy" }
      );
    }
    if (status === 413) return new AgentClientError("too_large", { status, body, serverCode });
    if (status === 415) {
      return new AgentClientError(
        serverCode === "unsupported_audio" ? "unsupported_audio" : "unsupported_image",
        { status, body, serverCode }
      );
    }
    if (status === 429) return new AgentClientError("capacity", { status, body, serverCode, retryable: true });
    if (status === 503 && serverCode === "local_stt_unavailable") {
      return new AgentClientError("stt_unavailable", { status, body, serverCode });
    }
    if (status === 503 && serverCode === "agent_disabled") {
      clearMemorySession();
      return new AgentClientError("agent_disabled", { status, body, serverCode });
    }
    if (status === 504) return new AgentClientError("timeout", { status, body, serverCode, retryable: true });
    return new AgentClientError("http", { status, body, serverCode, retryable: status >= 500 });
  }

  async function executeTurn(turnRecord, { signal, requestTimeoutMs }) {
    if (activeController) throw new AgentClientError("busy");
    if (!session || session.id !== turnRecord.sessionId) {
      throw new AgentClientError("no_session");
    }

    const controller = new AbortController();
    activeController = controller;
    lastTurn = turnRecord;

    const headers = { Authorization: `Bearer ${session.token}` };
    const acceptLang = acceptLanguageHeader(turnRecord.payload.acceptLanguage ?? turnRecord.payload.language);
    if (acceptLang) headers["Accept-Language"] = acceptLang;

    let path;
    let body;
    if (turnRecord.kind === "analyze") {
      path = "/api/v1/agent/analyze";
      const form = new FormData();
      const { image, query, mode, language, ocrLanguages, mirrored } = turnRecord.payload;
      const ext = image.type === "image/png" ? "png" : image.type === "image/webp" ? "webp" : "jpg";
      form.append("image", image, image.name || `capture.${ext}`);
      form.set("session_id", turnRecord.sessionId);
      form.set("request_id", turnRecord.requestId);
      form.set("expected_revision", String(turnRecord.expectedRevision));
      form.set("query", query);
      form.set("mode", mode);
      if (language) form.set("language", language);
      if (ocrLanguages) form.set("ocr_languages", ocrLanguages);
      if (typeof mirrored === "boolean") headers["X-Camera-Mirrored"] = String(mirrored);
      body = form;
    } else {
      path = "/api/v1/agent/followup";
      headers["Content-Type"] = "application/json";
      const jsonPayload = {
        session_id: turnRecord.sessionId,
        request_id: turnRecord.requestId,
        expected_revision: turnRecord.expectedRevision,
        query: turnRecord.payload.query,
        mode: turnRecord.payload.mode
      };
      if (turnRecord.payload.language) jsonPayload.language = turnRecord.payload.language;
      if (turnRecord.payload.ocrLanguages) jsonPayload.ocr_languages = turnRecord.payload.ocrLanguages;
      body = JSON.stringify(jsonPayload);
    }

    try {
      const { response, body: responseBody } = await request(
        path,
        { method: "POST", headers, body },
        { signal, requestTimeoutMs, controller }
      );

      // Agent turn endpoints can return a full Result envelope on 200, 500, 503, or 504.
      if ([200, 500, 503, 504].includes(response.status) && isResultEnvelope(responseBody)) {
        updateRevision(responseBody.revision);
        if (response.status === 200) {
          lastTurn = null;
        }
        return {
          status: response.status,
          result: responseBody,
          speechLocale: SPEECH_LOCALES[responseBody.language] ?? "en-IN",
          speechSegments: buildAgentSpeechSegments(responseBody, turnRecord.payload.ocrLanguages)
        };
      }
      if (!response.ok) {
        throw mapPublicError(response.status, responseBody);
      }
      throw new AgentClientError("malformed_response", { status: response.status });
    } finally {
      if (activeController === controller) activeController = null;
    }
  }

  return {
    getBaseUrl() {
      return root;
    },

    setBaseUrl(nextBaseUrl) {
      const validated = validateBackendBaseUrl(nextBaseUrl);
      if (validated !== root) {
        root = validated;
        clearMemorySession();
      }
      return root;
    },

    getSessionInfo() {
      return {
        active: Boolean(session),
        sessionId: session?.id ?? null,
        revision: session?.revision ?? null,
        idleSeconds: session?.idleSeconds ?? null,
        lifetimeSeconds: session?.lifetimeSeconds ?? null,
        evidenceSeconds: session?.evidenceSeconds ?? null,
        retrySeconds: session?.retrySeconds ?? null,
        maxUploadBytes,
        hasPendingRetry: canRetryTurn()
      };
    },

    async ready({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs } = {}) {
      const { response, body } = await request(
        "/health/ready",
        { method: "GET" },
        { signal, requestTimeoutMs }
      );
      if (![200, 503].includes(response.status)) {
        throw new AgentClientError("http", { status: response.status, body });
      }
      if (!isObject(body) || typeof body.ready !== "boolean" || typeof body.warmup_status !== "string") {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      return { status: response.status, body };
    },

    async capabilities({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs, language } = {}) {
      const headers = {};
      const acceptLang = acceptLanguageHeader(language);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        "/api/v1/agent/capabilities",
        { method: "GET", headers },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || typeof body.enabled !== "boolean" || !Array.isArray(body.languages)) {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      if (Number.isInteger(body.max_upload_bytes) && body.max_upload_bytes > 0) {
        maxUploadBytes = body.max_upload_bytes;
      }
      return body;
    },

    async startSession({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs, language } = {}) {
      const headers = {};
      const acceptLang = acceptLanguageHeader(language);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        "/api/v1/agent/sessions",
        { method: "POST", headers },
        { signal, requestTimeoutMs }
      );
      if (response.status !== 201) throw mapPublicError(response.status, body);
      if (!isObject(body) || typeof body.session_id !== "string" || typeof body.token !== "string" || !Number.isInteger(body.revision)) {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      session = {
        id: body.session_id,
        token: body.token,
        revision: body.revision,
        idleSeconds: body.idle_seconds ?? 900,
        lifetimeSeconds: body.lifetime_seconds ?? 3600,
        evidenceSeconds: body.evidence_seconds ?? 120,
        retrySeconds: body.retry_seconds ?? 30
      };
      lastTurn = null;
      return this.getSessionInfo();
    },

    async analyze({ image, query, mode = "auto", language, acceptLanguage, ocrLanguages, mirrored, signal, timeoutMs: requestTimeoutMs = timeoutMs } = {}) {
      if (!(image instanceof Blob) || image.size === 0) {
        throw new AgentClientError("invalid_request", { message: "Capture or upload a photo before asking about it." });
      }
      if (image.type && !ALLOWED_MIME_TYPES.has(image.type)) {
        throw new AgentClientError("unsupported_image");
      }
      if (image.size > maxUploadBytes) {
        throw new AgentClientError("too_large");
      }
      if (!ALLOWED_MODES.has(mode)) {
        throw new AgentClientError("invalid_request", { message: "Use auto, object, ocr, or expiry mode." });
      }
      const cleanQuery = checkQuery(query);
      const cleanLang = normalizeLanguage(language);
      const cleanAccept = normalizeLanguage(acceptLanguage ?? language);
      const cleanOcr = normalizeOcrLanguages(ocrLanguages);
      if (!session) {
        await this.startSession({ signal, language: cleanAccept });
      }
      const turnRecord = {
        kind: "analyze",
        sessionId: session.id,
        requestId: generateUuidV4(uuid),
        expectedRevision: session.revision,
        payload: { image, query: cleanQuery, mode, language: cleanLang, acceptLanguage: cleanAccept, ocrLanguages: cleanOcr, mirrored },
        createdAt: now()
      };
      return executeTurn(turnRecord, { signal, requestTimeoutMs });
    },

    async analyzeStream({
      image,
      query,
      mode = "auto",
      language,
      acceptLanguage,
      ocrLanguages,
      mirrored,
      onSentence,
      onStatus,
      signal,
      timeoutMs: requestTimeoutMs = timeoutMs,
      firstEventTimeoutMs = 12_000,
      inactivityTimeoutMs = 16_000
    } = {}) {
      if (activeController) throw new AgentClientError("busy");
      if (!(image instanceof Blob) || image.size === 0) {
        throw new AgentClientError("invalid_request", { message: "Capture or upload a photo before asking about it." });
      }
      if (image.type && !ALLOWED_MIME_TYPES.has(image.type)) {
        throw new AgentClientError("unsupported_image");
      }
      if (image.size > maxUploadBytes) throw new AgentClientError("too_large");
      if (!ALLOWED_MODES.has(mode)) {
        throw new AgentClientError("invalid_request", { message: "Use auto, object, ocr, or expiry mode." });
      }
      checkTimeout(requestTimeoutMs);
      if (signal?.aborted) throw new AgentClientError("cancelled");
      const cleanQuery = checkQuery(query);
      const cleanLang = normalizeLanguage(language);
      const cleanAccept = normalizeLanguage(acceptLanguage ?? language);
      const cleanOcr = normalizeOcrLanguages(ocrLanguages);
      if (!session) {
        await this.startSession({ signal, language: cleanAccept });
      }
      const form = new FormData();
      const ext = image.type === "image/png" ? "png" : image.type === "image/webp" ? "webp" : "jpg";
      form.append("image", image, image.name || `capture.${ext}`);
      form.set("session_id", session.id);
      form.set("request_id", generateUuidV4(uuid));
      form.set("expected_revision", String(session.revision));
      form.set("query", cleanQuery);
      form.set("mode", mode);
      if (cleanLang) form.set("language", cleanLang);
      if (cleanOcr) form.set("ocr_languages", cleanOcr);

      const headers = { Authorization: `Bearer ${session.token}`, Accept: "text/event-stream" };
      if (typeof mirrored === "boolean") headers["X-Camera-Mirrored"] = String(mirrored);
      const acceptLang = acceptLanguageHeader(cleanAccept);
      if (acceptLang) headers["Accept-Language"] = acceptLang;

      const controller = new AbortController();
      activeController = controller;
      const timer = setTimeout(() => controller.abort("timeout"), requestTimeoutMs);
      let idleTimer = setTimeout(() => controller.abort("stream_timeout"), Math.min(firstEventTimeoutMs, requestTimeoutMs));
      const bumpIdleTimer = () => {
        clearTimeout(idleTimer);
        idleTimer = setTimeout(() => controller.abort("stream_timeout"), Math.min(inactivityTimeoutMs, requestTimeoutMs));
      };
      const onAbort = () => controller.abort("cancelled");
      signal?.addEventListener("abort", onAbort, { once: true });
      try {
        let response;
        try {
          response = await fetchImpl(`${root}/api/v1/companion/analyze/stream`, {
            method: "POST",
            headers,
            body: form,
            credentials: "omit",
            cache: "no-store",
            redirect: "error",
            signal: controller.signal
          });
        } catch {
          if (controller.signal.aborted) {
            const reason = controller.signal.reason === "cancelled" ? "cancelled"
              : controller.signal.reason === "stream_timeout" ? "stream_timeout" : "timeout";
            throw new AgentClientError(reason, { retryable: true });
          }
          throw new AgentClientError("network", { retryable: true });
        }
        if (controller.signal.aborted) {
          const reason = controller.signal.reason === "cancelled" ? "cancelled"
            : controller.signal.reason === "stream_timeout" ? "stream_timeout" : "timeout";
          throw new AgentClientError(reason, { retryable: true });
        }
        if (!response.ok || !response.body || typeof response.body.getReader !== "function") {
          const fallbackBody = await response.json().catch(() => null);
          const err = mapPublicError(response.status, fallbackBody);
          // Only allow fallback to /api/v1/agent/analyze when streaming endpoint is unsupported
          // (404/405/501) or response has no readable stream — NEVER duplicate inference on 401/403/409/429/504!
          if ([404, 405, 501].includes(response.status) || (response.ok && (!response.body || typeof response.body.getReader !== "function"))) {
            err.canFallbackToAnalyze = true;
          }
          throw err;
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let finalPayload = null;
        let streamErrorPayload = null;
        let onStreamAbort;
        const streamAborted = new Promise((_, reject) => {
          onStreamAbort = () => {
            try { void reader.cancel(); } catch { /* ignore */ }
            const reason = controller.signal.reason === "cancelled" ? "cancelled"
              : controller.signal.reason === "stream_timeout" ? "stream_timeout" : "timeout";
            reject(new AgentClientError(reason, { retryable: true }));
          };
          if (controller.signal.aborted) {
            onStreamAbort();
          } else {
            controller.signal.addEventListener("abort", onStreamAbort, { once: true });
          }
        });
        try {
          while (true) {
            const { value, done } = await Promise.race([reader.read(), streamAborted]);
            if (controller.signal.aborted) {
              const reason = controller.signal.reason === "cancelled" ? "cancelled"
                : controller.signal.reason === "stream_timeout" ? "stream_timeout" : "timeout";
              throw new AgentClientError(reason, { retryable: true });
            }
            if (done) break;
            bumpIdleTimer();
            buffer += decoder.decode(value, { stream: true });
            const frames = buffer.split("\n\n");
            buffer = frames.pop() ?? "";
            for (const frame of frames) {
              if (!frame.trim() || frame.trim().startsWith(":")) continue;
              const eventMatch = /^event:\s*(\S+)/m.exec(frame);
              const dataLine = frame.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trim()).join("\n");
              if (!dataLine) continue;
              let parsed;
              try { parsed = JSON.parse(dataLine); } catch { continue; }
              const kind = eventMatch?.[1] ?? "message";
              if (kind === "status") onStatus?.(parsed);
              else if (kind === "sentence" && parsed?.text) onSentence?.(parsed);
              else if (kind === "final") finalPayload = parsed;
              else if (kind === "error") streamErrorPayload = parsed;
            }
          }
        } catch (err) {
          if (err instanceof AgentClientError) throw err;
          if (controller.signal.aborted) {
            const reason = controller.signal.reason === "cancelled" ? "cancelled"
              : controller.signal.reason === "stream_timeout" ? "stream_timeout" : "timeout";
            throw new AgentClientError(reason, { retryable: true });
          }
          throw new AgentClientError("network", { retryable: true });
        } finally {
          controller.signal.removeEventListener("abort", onStreamAbort);
        }
        if (streamErrorPayload) {
          throw new AgentClientError(
            streamErrorPayload.code === "turn_timeout" ? "timeout" : "http",
            { status: 500, body: streamErrorPayload, serverCode: streamErrorPayload.code ?? "service_error", retryable: true }
          );
        }
        if (!finalPayload || !isResultEnvelope(finalPayload)) {
          throw new AgentClientError("stream_incomplete", { status: response.status, retryable: true });
        }
        updateRevision(finalPayload.revision);
        lastTurn = null;
        return {
          status: response.status,
          result: finalPayload,
          speechLocale: SPEECH_LOCALES[finalPayload.language] ?? "en-IN",
          speechSegments: buildAgentSpeechSegments(finalPayload, cleanOcr)
        };
      } finally {
        clearTimeout(timer);
        clearTimeout(idleTimer);
        signal?.removeEventListener("abort", onAbort);
        if (activeController === controller) activeController = null;
      }
    },

    async guidance({
      image,
      task = "general",
      includeObjects = false,
      mirrored = false,
      language,
      signal,
      timeoutMs: requestTimeoutMs = timeoutMs
    } = {}) {
      if (!(image instanceof Blob) || image.size === 0) {
        throw new AgentClientError("invalid_request", { message: "Capture a frame before checking camera framing." });
      }
      if (image.type && !ALLOWED_MIME_TYPES.has(image.type)) {
        throw new AgentClientError("unsupported_image");
      }
      if (image.size > maxUploadBytes) {
        throw new AgentClientError("too_large");
      }
      const cleanTask = ALLOWED_GUIDANCE_TASKS.has(task) ? task : "general";
      const cleanLang = normalizeLanguage(language);
      if (!session) {
        await this.startSession({ signal, language: cleanLang });
      }
      const headers = {
        Authorization: `Bearer ${session.token}`,
        "Content-Type": image.type || "image/jpeg",
        "X-Guidance-Task": cleanTask,
        "X-Include-Objects": String(Boolean(includeObjects)),
        "X-Camera-Mirrored": String(Boolean(mirrored))
      };
      const acceptLang = acceptLanguageHeader(cleanLang);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        "/api/v1/companion/guidance",
        { method: "POST", headers, body: image },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || !isObject(body.guidance) || typeof body.guidance.capture_ready !== "boolean") {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      return { status: response.status, ...body };
    },

    async observe({
      image,
      timestampMs = now(),
      sequence = null,
      proactiveEnabled = false,
      watchObject = null,
      mirrored = false,
      language,
      signal,
      timeoutMs: requestTimeoutMs = timeoutMs
    } = {}) {
      if (!(image instanceof Blob) || image.size === 0) {
        throw new AgentClientError("invalid_request", { message: "A non-empty frame is required for observation." });
      }
      if (image.type && !ALLOWED_MIME_TYPES.has(image.type)) {
        throw new AgentClientError("unsupported_image");
      }
      if (image.size > maxUploadBytes) {
        throw new AgentClientError("too_large");
      }
      const cleanLang = normalizeLanguage(language);
      if (!session) {
        await this.startSession({ signal, language: cleanLang });
      }
      const headers = {
        Authorization: `Bearer ${session.token}`,
        "Content-Type": image.type || "image/jpeg",
        "X-Proactive-Enabled": String(Boolean(proactiveEnabled)),
        "X-Camera-Mirrored": String(Boolean(mirrored))
      };
      if (Number.isInteger(timestampMs) && timestampMs >= 0) {
        headers["X-Frame-Timestamp-Ms"] = String(timestampMs);
      }
      if (Number.isInteger(sequence) && sequence >= 0) {
        headers["X-Request-Sequence"] = String(sequence);
      }
      if (typeof watchObject === "string" && watchObject.trim()) {
        headers["X-Watch-Object"] = watchObject.trim().slice(0, 40);
      }
      const acceptLang = acceptLanguageHeader(cleanLang);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        "/api/v1/companion/observe",
        { method: "POST", headers, body: image },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || body.status !== "completed") {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      return { status: response.status, ...body };
    },

    async sttStatus({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs } = {}) {
      const { response, body } = await request(
        "/api/v1/companion/stt/status",
        { method: "GET" },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || typeof body.available !== "boolean") {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      return body;
    },

    async transcribeAudio({ audio, language, signal, timeoutMs: requestTimeoutMs = timeoutMs } = {}) {
      if (!(audio instanceof Blob) || audio.size === 0) {
        throw new AgentClientError("invalid_request", { message: "Record audio before requesting transcription." });
      }
      if (audio.size > MAX_STT_AUDIO_BYTES) {
        throw new AgentClientError("too_large", { message: "Audio clip exceeds the 5 MB limit." });
      }
      const cleanLang = normalizeLanguage(language);
      if (!session) {
        await this.startSession({ signal, language: cleanLang });
      }
      const headers = {
        Authorization: `Bearer ${session.token}`,
        "Content-Type": audio.type && /^audio\/(?:x-)?wav/i.test(audio.type) ? audio.type : "audio/wav"
      };
      const acceptLang = acceptLanguageHeader(cleanLang);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        "/api/v1/companion/stt/transcribe",
        { method: "POST", headers, body: audio },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || typeof body.transcript !== "string") {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      return { status: response.status, ...body };
    },

    async followup({ query, mode = "auto", language, acceptLanguage, ocrLanguages, signal, timeoutMs: requestTimeoutMs = timeoutMs } = {}) {
      if (!ALLOWED_MODES.has(mode)) {
        throw new AgentClientError("invalid_request", { message: "Use auto, object, ocr, or expiry mode." });
      }
      const cleanQuery = checkQuery(query);
      const cleanLang = normalizeLanguage(language);
      const cleanAccept = normalizeLanguage(acceptLanguage ?? language);
      const cleanOcr = normalizeOcrLanguages(ocrLanguages);
      if (!session) {
        await this.startSession({ signal, language: cleanAccept });
      }
      const turnRecord = {
        kind: "followup",
        sessionId: session.id,
        requestId: generateUuidV4(uuid),
        expectedRevision: session.revision,
        payload: { query: cleanQuery, mode, language: cleanLang, acceptLanguage: cleanAccept, ocrLanguages: cleanOcr },
        createdAt: now()
      };
      return executeTurn(turnRecord, { signal, requestTimeoutMs });
    },

    async retryLast({ signal, timeoutMs: requestTimeoutMs = timeoutMs } = {}) {
      if (!canRetryTurn()) {
        lastTurn = null;
        throw new AgentClientError("retry_unavailable");
      }
      return executeTurn(lastTurn, { signal, requestTimeoutMs });
    },

    async clearSession({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs, language } = {}) {
      if (!session) throw new AgentClientError("no_session");
      const headers = {
        Authorization: `Bearer ${session.token}`,
        "X-Expected-Revision": String(session.revision)
      };
      const acceptLang = acceptLanguageHeader(language);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      const { response, body } = await request(
        `/api/v1/agent/sessions/${encodeURIComponent(session.id)}/clear`,
        { method: "POST", headers },
        { signal, requestTimeoutMs }
      );
      if (!response.ok) throw mapPublicError(response.status, body);
      if (!isObject(body) || !Number.isInteger(body.revision)) {
        throw new AgentClientError("malformed_response", { status: response.status });
      }
      updateRevision(body.revision);
      lastTurn = null;
      return this.getSessionInfo();
    },

    async deleteSession({ signal, timeoutMs: requestTimeoutMs = readyTimeoutMs, language } = {}) {
      if (!session) return { deleted: false };
      const currentSession = session;
      const headers = {
        Authorization: `Bearer ${currentSession.token}`,
        "X-Expected-Revision": String(currentSession.revision)
      };
      const acceptLang = acceptLanguageHeader(language);
      if (acceptLang) headers["Accept-Language"] = acceptLang;
      try {
        const { response, body } = await request(
          `/api/v1/agent/sessions/${encodeURIComponent(currentSession.id)}`,
          { method: "DELETE", headers },
          { signal, requestTimeoutMs, expectNoContent: true }
        );
        if (response.status === 204) {
          clearMemorySession();
          return { deleted: true };
        }
        throw mapPublicError(response.status, body);
      } catch (error) {
        if (error instanceof AgentClientError && error.code === "session_expired") {
          clearMemorySession();
          return { deleted: true };
        }
        throw error;
      }
    },

    cancel() {
      if (!activeController) return false;
      const controller = activeController;
      activeController = null;
      controller.abort("cancelled");
      return true;
    },

    resetLocalSession() {
      clearMemorySession();
    }
  };
}

export const agentClient = createAgentClient();
