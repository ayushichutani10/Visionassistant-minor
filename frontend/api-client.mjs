export const DEFAULT_API_BASE_URL = "http://127.0.0.1:8001";
// The observed 14.14 s cold YOLO request leaves too little margin at 15 s.
// Allow 45 s for model startup, upload, inference and response parsing on slower devices.
export const DEFAULT_ANALYSIS_TIMEOUT_MS = 45_000;
export const DEFAULT_HEALTH_TIMEOUT_MS = 5_000;

const modes = new Set(["auto", "object", "ocr", "expiry", "currency"]);
const services = new Set(["detection", "ocr", "expiry", "currency"]);
const responseStatuses = new Map([
  ["ok", 200], ["clarification_required", 200], ["error", 500], ["not_implemented", 501]
]);
const speechLocales = new Map([["en", "en-IN"], ["hi", "hi-IN"], ["ta", "ta-IN"]]);
const errorMessages = {
  invalid_request: "The API request has invalid options.",
  busy: "An analysis request is already in progress.",
  cancelled: "The API request was cancelled.",
  timeout: "The API request timed out.",
  network: "The backend could not be reached or the connection was interrupted.",
  malformed_response: "The backend returned an unexpected response.",
  http: "The backend rejected the request.",
  currency_disabled: "Currency recognition is disabled."
};

export class ApiClientError extends Error {
  constructor(code, { status = null, body = null, message = errorMessages[code] } = {}) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
    this.body = body;
  }
}

function invalid(message) {
  return new ApiClientError("invalid_request", { message });
}

function endpointRoot(baseUrl) {
  let url;
  try {
    // A browser caller can use a relative path for a same-origin reverse proxy.
    const origin = globalThis.location?.origin;
    url = new URL(baseUrl, origin === "null" ? undefined : origin);
  } catch {
    throw invalid("Use an HTTP(S) backend base URL.");
  }
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw invalid("Use an HTTP(S) backend base URL without credentials, a query, or a fragment.");
  }
  return url.href.replace(/\/+$/, "");
}

function checkTimeout(timeoutMs) {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2_147_483_647) {
    throw invalid("The request timeout must be a positive integer in milliseconds.");
  }
}

function normalizeLanguage(value) {
  const match = typeof value === "string" && /^(en|hi|ta)(?:[-_]in)?$/i.exec(value.trim());
  if (!match) {
    throw invalid("Use en, hi, or ta, optionally with an -IN locale suffix.");
  }
  return match[1].toLowerCase();
}

function analysisForm({ image, mode = "auto", query, language, ocrLanguages }, currencyEnabled) {
  if (!modes.has(mode)) throw invalid("Use auto, object, ocr, expiry, or currency mode.");
  if (mode === "currency" && !currencyEnabled) throw new ApiClientError("currency_disabled");
  if (query != null && typeof query !== "string") throw invalid("The query must be text.");
  if (image == null && mode !== "auto") throw invalid("This analysis mode requires an image.");
  if (image != null && (!(image instanceof Blob) || image.size === 0)) {
    throw invalid("The image must be a nonempty Blob or File.");
  }

  const form = new FormData();
  if (image != null) {
    const extension = image.type === "image/png" ? "png" : image.type === "image/webp" ? "webp" : "jpg";
    form.append("image", image, image.name || `capture.${extension}`);
  }
  form.set("mode", mode);
  if (query?.trim()) form.set("query", query.trim());
  if (language != null) form.set("language", normalizeLanguage(language));
  if (ocrLanguages != null) {
    if (!["auto", "ocr", "expiry"].includes(mode)) {
      throw invalid("An OCR profile applies only to OCR or expiry. For auto mode, the backend validates the routed service.");
    }
    if (typeof ocrLanguages !== "string" && !Array.isArray(ocrLanguages)) {
      throw invalid("Use a comma-separated OCR profile or an array of language codes.");
    }
    const values = typeof ocrLanguages === "string" ? ocrLanguages.split(",") : [...ocrLanguages];
    if (!values.length) throw invalid("An OCR profile must contain at least one language.");
    form.set("ocr_languages", [...new Set(values.map(normalizeLanguage))].join(","));
  }
  return form;
}

const isObject = value => value !== null && typeof value === "object" && !Array.isArray(value);
const isDimensions = value => isObject(value) &&
  Number.isInteger(value.width) && value.width > 0 && Number.isInteger(value.height) && value.height > 0;
const isWarning = value => isObject(value) && typeof value.code === "string" && typeof value.message === "string";
const isConfidence = value => value == null || (Number.isFinite(value) && value >= 0 && value <= 1);

function isAnalysisBody(body, { status, mode }) {
  if (!isObject(body) || responseStatuses.get(body.status) !== status ||
      body.mode !== mode || typeof body.message !== "string" || typeof body.spoken_response !== "string") {
    return false;
  }
  if (body.language != null && (!isObject(body.language) || !speechLocales.has(body.language.response))) return false;
  if (body.routing != null && (!isObject(body.routing) || typeof body.routing.reason !== "string")) return false;

  const guidance = body.status === "clarification_required" && mode === "auto" && body.image === null;
  if (guidance) {
    if (body.processed_size !== null || body.quality !== null) return false;
  } else if (!isDimensions(body.image) || !["JPEG", "PNG", "WEBP"].includes(body.image.format) ||
      !isDimensions(body.processed_size) || !isObject(body.quality) ||
      !Number.isFinite(body.quality.laplacian_variance) || !Number.isFinite(body.quality.mean_brightness) ||
      !Array.isArray(body.quality.warnings) || !body.quality.warnings.every(isWarning)) {
    return false;
  }

  if (body.status === "clarification_required") {
    return body.service_result == null && isObject(body.clarification) &&
      body.clarification.status === "clarification_required" && typeof body.clarification.reason === "string" &&
      typeof body.clarification.spoken_response === "string";
  }
  const service = body.service_result;
  return body.clarification == null && isObject(service) && services.has(service.service_name) &&
    service.status === body.status && typeof service.spoken_response === "string" &&
    Array.isArray(service.warnings) && service.warnings.every(isWarning) &&
    Number.isFinite(service.processing_time_ms) && service.processing_time_ms >= 0 &&
    (service.status === "ok" ? isConfidence(service.confidence)
      : service.result === null && service.confidence === null);
}

function parseAnalysis(body, response, mode, currencyEnabled) {
  const { status } = response;
  const validEnvelope = isAnalysisBody(body, { status, mode });
  if (!response.ok && ![500, 501].includes(status) &&
      isObject(body) && body.status === "error" && typeof body.detail === "string") {
    throw new ApiClientError("http", { status, body });
  }
  if (!validEnvelope) throw new ApiClientError("malformed_response", { status });

  const currency = body.service_result?.service_name === "currency" || body.routing?.selected_service === "currency";
  if (!response.ok) {
    throw new ApiClientError(status === 501 && currency ? "currency_disabled" : "http", { status, body });
  }
  if (body.status === "ok" && currency && !currencyEnabled) {
    throw new ApiClientError("currency_disabled", { status });
  }
  return { status, body, speechLocale: speechLocales.get(body.language?.response) ?? null };
}

/**
 * Use one client per app for a single analysis slot. Both methods accept a caller
 * AbortSignal and a timeoutMs override. Analysis returns the untouched backend
 * JSON as body, plus the HTTP status and locale for the backend's spoken response.
 * ApiClientError exposes code, HTTP status and, for contract errors, the body.
 * Only opt into currency when the backend deployment has confirmed support.
 * Cancellation ends the client request. Server inference may continue.
 */
export function validateBackendBaseUrl(baseUrl) {
  return endpointRoot(baseUrl);
}

export function createApiClient({
  baseUrl = DEFAULT_API_BASE_URL,
  analysisTimeoutMs = DEFAULT_ANALYSIS_TIMEOUT_MS,
  healthTimeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  currencyEnabled = false,
  fetchImpl = (...args) => globalThis.fetch(...args)
} = {}) {
  let root = endpointRoot(baseUrl);
  checkTimeout(analysisTimeoutMs);
  checkTimeout(healthTimeoutMs);
  let activeAnalysis = null;

  async function request(path, init, { signal, timeoutMs, controller = new AbortController(), onAbort }) {
    checkTimeout(timeoutMs);
    if (signal?.aborted) throw new ApiClientError("cancelled");

    const cancel = () => controller.abort("cancelled");
    let handleAbort;
    const aborted = new Promise((_, reject) => {
      handleAbort = () => {
        onAbort?.();
        reject(new ApiClientError(controller.signal.reason));
      };
      controller.signal.addEventListener("abort", handleAbort, { once: true });
    });
    signal?.addEventListener("abort", cancel, { once: true });

    const timer = setTimeout(() => controller.abort("timeout"), timeoutMs);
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
          throw new ApiClientError("network");
        }
        if (controller.signal.aborted) throw new ApiClientError(controller.signal.reason);

        try {
          return { response, body: await response.json() };
        } catch (error) {
          throw new ApiClientError(error?.name === "SyntaxError" ? "malformed_response" : "network", {
            status: response.status
          });
        }
      };
      const result = await Promise.race([aborted, operation()]);
      if (controller.signal.aborted) throw new ApiClientError(controller.signal.reason);
      return result;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      controller.signal.removeEventListener("abort", handleAbort);
    }
  }

  return {
    getBaseUrl() {
      return root;
    },

    setBaseUrl(nextBaseUrl) {
      root = endpointRoot(nextBaseUrl);
      return root;
    },

    async health({ signal, timeoutMs = healthTimeoutMs } = {}) {
      const { response, body } = await request("/health", { method: "GET" }, { signal, timeoutMs });
      if (signal?.aborted) throw new ApiClientError("cancelled");
      if (!response.ok) {
        throw new ApiClientError("http", { status: response.status, body });
      }
      if (!isObject(body) || body.status !== "ok" || typeof body.version !== "string") {
        throw new ApiClientError("malformed_response", { status: response.status });
      }
      return body;
    },

    async ready({ signal, timeoutMs = healthTimeoutMs } = {}) {
      const { response, body } = await request("/health/ready", { method: "GET" }, { signal, timeoutMs });
      if (signal?.aborted) throw new ApiClientError("cancelled");
      if (![200, 503].includes(response.status)) {
        throw new ApiClientError("http", { status: response.status, body });
      }
      if (!isObject(body) || typeof body.ready !== "boolean" || typeof body.warmup_status !== "string") {
        throw new ApiClientError("malformed_response", { status: response.status });
      }
      return { status: response.status, body };
    },

    async analyze(options = {}) {
      if (activeAnalysis) throw new ApiClientError("busy");
      const { signal, timeoutMs = analysisTimeoutMs, mode = "auto" } = options;
      if (signal?.aborted) throw new ApiClientError("cancelled");
      // An explicit UI action can reach the availability response without
      // changing server settings or allowing incidental auto-mode predictions.
      const currencyAllowed = currencyEnabled === true || (mode === "currency" && options.submitCurrency === true);
      const form = analysisForm(options, currencyAllowed);
      const controller = new AbortController();
      activeAnalysis = controller;
      const release = () => {
        if (activeAnalysis === controller) activeAnalysis = null;
      };
      try {
        const { response, body } = await request("/api/v1/analyze", { method: "POST", body: form }, {
          signal, timeoutMs, controller, onAbort: release
        });
        if (controller.signal.aborted) throw new ApiClientError(controller.signal.reason);
        if (signal?.aborted) throw new ApiClientError("cancelled");
        return parseAnalysis(body, response, mode, currencyAllowed);
      } finally {
        release();
      }
    },

    cancelAnalysis() {
      if (!activeAnalysis) return false;
      const controller = activeAnalysis;
      activeAnalysis = null;
      controller.abort("cancelled");
      return true;
    }
  };
}

export const apiClient = createApiClient();
