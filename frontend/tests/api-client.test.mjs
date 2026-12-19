import assert from "node:assert/strict";
import test from "node:test";
import { ApiClientError, createApiClient, DEFAULT_API_BASE_URL } from "../api-client.mjs";

const image = new Blob(["jpeg fixture"], { type: "image/jpeg" });
const size = { width: 640, height: 480 };
const photoWarning = { code: "too_dark", message: "Add more light." };
const json = (value, status = 200) => Response.json(value, { status });
const health = { status: "ok", version: "0.1.0" };
const errorCode = (code, status = null) => error =>
  error instanceof ApiClientError && error.code === code && error.status === status;

function analysis({ mode = "object", service = "detection", status = "ok", locale = "en" } = {}) {
  return {
    status, mode, image: { ...size, format: "JPEG" }, processed_size: size,
    message: "Backend message", spoken_response: "Backend narration",
    quality: { laplacian_variance: 91, mean_brightness: 31, warnings: [photoWarning] },
    service_result: {
      service_name: service, status, result: status === "ok" ? { objects: [] } : null,
      confidence: null, warnings: [], spoken_response: "Service narration", processing_time_ms: 14.5
    },
    clarification: null,
    language: { requested: locale, detected_query: "unknown", response: locale, ocr_languages: null },
    routing: {
      intent: "object_detection", selected_service: service, language: "unknown", reason: "explicit_mode",
      ambiguous: false, availability: status === "not_implemented" ? "disabled" : "enabled"
    }
  };
}

test("health uses the configured base URL and omits credentials and cache", async () => {
  assert.equal(DEFAULT_API_BASE_URL, "http://127.0.0.1:8001");
  const client = createApiClient({
    baseUrl: "https://example.test/proxy/",
    fetchImpl(url, options) {
      assert.equal(url, "https://example.test/proxy/health");
      assert.equal(options.method, "GET");
      assert.equal(options.cache, "no-store");
      assert.equal(options.credentials, "omit");
      assert.ok(options.signal instanceof AbortSignal);
      return json(health);
    }
  });
  assert.deepEqual(await client.health(), health);
});

test("analysis sends the camera Blob as multipart and preserves the complete envelope", async () => {
  const envelope = { ...analysis(), future_field: { confidence_explanation: "Backend-owned data" } };
  const client = createApiClient({
    async fetchImpl(url, options) {
      assert.equal(url, `${DEFAULT_API_BASE_URL}/api/v1/analyze`);
      assert.equal(options.method, "POST");
      assert.equal(options.headers, undefined);
      const request = new Request(url, options);
      assert.match(request.headers.get("Content-Type"), /^multipart\/form-data; boundary=/);
      const form = await request.formData();
      assert.deepEqual([...form.keys()], ["image", "mode"]);
      assert.equal(form.get("image").name, "capture.jpg");
      assert.equal(form.get("image").type, "image/jpeg");
      assert.equal(await form.get("image").text(), await image.text());
      assert.equal(form.get("mode"), "object");
      return json(envelope);
    }
  });
  assert.deepEqual(await client.analyze({ image, mode: "object" }), {
    status: 200, body: envelope, speechLocale: "en-IN"
  });
});

test("File name, Unicode query, response language and ordered OCR profile stay independent", async () => {
  const file = new File(["png fixture"], "label.png", { type: "image/png" });
  const ocr = analysis({ mode: "ocr", service: "ocr", locale: "ta" });
  ocr.service_result.result = { text: "Library\nनमस्ते\nவணக்கம்\u200c" };
  ocr.language.ocr_languages = ["ta", "en", "hi"];
  const client = createApiClient({
    fetchImpl(_, { body }) {
      assert.equal(body.get("image").name, "label.png");
      assert.equal(body.get("query"), "தமிழ் எழுத்தைப் படி");
      assert.equal(body.get("language"), "hi");
      assert.equal(body.get("ocr_languages"), "ta,en,hi");
      return json(ocr);
    }
  });
  const result = await client.analyze({
    image: file, mode: "ocr", query: "  தமிழ் எழுத்தைப் படி  ",
    language: "HI_IN", ocrLanguages: ["ta-IN", "en", "hi", "ta"]
  });
  assert.equal(result.speechLocale, "ta-IN");
  assert.equal(result.body.service_result.result.text, ocr.service_result.result.text);
});

test("auto mode can ask for guidance without an image, preserving clarification", async () => {
  const clarification = {
    ...analysis({ mode: "auto", locale: "hi" }), status: "clarification_required",
    image: null, processed_size: null, quality: null, service_result: null,
    clarification: { status: "clarification_required", reason: "missing_query", spoken_response: "एक काम चुनें।" }
  };
  const client = createApiClient({
    fetchImpl(_, { body }) {
      assert.deepEqual([...body], [["mode", "auto"], ["query", "help"], ["language", "hi"]]);
      return json(clarification);
    }
  });
  const response = await client.analyze({ query: "help", language: "hi-IN" });
  assert.equal(response.speechLocale, "hi-IN");
  assert.deepEqual(response.body, clarification);
});

test("expiry and auto OCR profiles are forwarded; invalid selections are rejected before fetch", async () => {
  const client = createApiClient({
    fetchImpl(_, { body }) {
      assert.equal(body.get("ocr_languages"), "en,ta");
      return json(analysis({ mode: body.get("mode"), service: "expiry" }));
    }
  });
  await client.analyze({ image, mode: "expiry", ocrLanguages: "en-IN, ta" });
  await client.analyze({ image, mode: "auto", query: "check expiry date", ocrLanguages: "en,ta" });
  for (const invalid of [
    { image, mode: "detection" }, { image, language: "en-US" }, { image, ocrLanguages: "eng" },
    { image, mode: "object", ocrLanguages: "en" }, { image, ocrLanguages: [] },
    { mode: "ocr" }, { image: new Blob() }
  ]) {
    await assert.rejects(client.analyze(invalid), errorCode("invalid_request"));
  }
});

test("one analysis is active while health runs independently; concurrent submissions are rejected", async () => {
  let finish;
  let posts = 0;
  const client = createApiClient({
    fetchImpl(_, { method }) {
      if (method === "GET") return json(health);
      posts++;
      return new Promise(resolve => { finish = resolve; });
    }
  });
  const first = client.analyze({ image, mode: "object" });
  await assert.rejects(client.analyze({ image }), errorCode("busy"));
  assert.deepEqual(await client.health(), health);
  assert.equal(posts, 1);
  finish(json(analysis()));
  await first;
  assert.equal(client.cancelAnalysis(), false);
});

test("explicit cancellation releases the slot even if the transport ignores abort", async () => {
  const pending = [];
  const client = createApiClient({
    fetchImpl(_, { signal }) {
      return new Promise(resolve => pending.push({ resolve, signal }));
    }
  });
  const first = client.analyze({ image, mode: "object" });
  const rejected = assert.rejects(first, errorCode("cancelled"));
  assert.equal(client.cancelAnalysis(), true);
  assert.equal(pending[0].signal.aborted, true);
  const newer = client.analyze({ image, mode: "object" });
  pending[0].resolve(json({ ...analysis(), message: "Stale" }));
  await rejected;
  await assert.rejects(client.analyze({ image }), errorCode("busy"));
  pending[1].resolve(json({ ...analysis(), message: "Current" }));
  assert.equal((await newer).body.message, "Current");
});

test("caller AbortSignal can cancel active and pre-aborted requests", async () => {
  let calls = 0;
  const controller = new AbortController();
  const client = createApiClient({ fetchImpl() { calls++; return new Promise(() => {}); } });
  const active = client.analyze({ image, signal: controller.signal });
  controller.abort();
  await assert.rejects(active, errorCode("cancelled"));
  await assert.rejects(client.analyze({ image, signal: controller.signal }), errorCode("cancelled"));
  await assert.rejects(client.health({ signal: controller.signal }), errorCode("cancelled"));
  assert.equal(calls, 1);
});

test("timeout covers body parsing and stale body data cannot replace a newer result", async () => {
  let finishBody;
  let calls = 0;
  const client = createApiClient({
    fetchImpl() {
      calls++;
      if (calls === 1) {
        return { status: 200, ok: true, json: () => new Promise(resolve => { finishBody = resolve; }) };
      }
      return json({ ...analysis(), message: "After timeout" });
    }
  });
  await assert.rejects(client.analyze({ image, mode: "object", timeoutMs: 12 }), errorCode("timeout"));
  const current = await client.analyze({ image, mode: "object" });
  finishBody({ ...analysis(), message: "Obsolete" });
  assert.equal(current.body.message, "After timeout");
  assert.equal(calls, 2);
  const healthClient = createApiClient({ healthTimeoutMs: 8, fetchImpl: () => new Promise(() => {}) });
  await assert.rejects(healthClient.health(), errorCode("timeout"));
});

test("network failures are distinct and are never silently retried", async () => {
  let calls = 0;
  const client = createApiClient({
    fetchImpl() {
      calls++;
      throw new TypeError("connection failed");
    }
  });
  await assert.rejects(client.analyze({ image }), errorCode("network"));
  assert.equal(calls, 1);
});

test("non-JSON and unexpected JSON responses produce malformed-response errors", async () => {
  for (const [reply, status] of [
    [new Response("<html>bad gateway</html>", { status: 502 }), 502],
    [json({ status: "ok" }), 200],
    [json({ ...analysis(), mode: "ocr" }), 200],
    [json(analysis(), 500), 500]
  ]) {
    const client = createApiClient({ fetchImpl: () => reply });
    await assert.rejects(client.analyze({ image, mode: "object" }), errorCode("malformed_response", status));
  }
});

test("HTTP validation errors and 500 service failures preserve structured backend fields", async () => {
  const invalid = { status: "error", detail: "Image content is invalid or corrupted" };
  const failure = analysis({ status: "error" });
  failure.service_result.warnings = [{ code: "service_error", message: "Backend warning" }];
  const client = createApiClient({
    fetchImpl: async () => json(invalid, 422)
  });
  await assert.rejects(client.analyze({ image }), error => {
    assert.ok(errorCode("http", 422)(error));
    assert.deepEqual(error.body, invalid);
    return true;
  });
  const service = createApiClient({ fetchImpl: async () => json(failure, 500) });
  await assert.rejects(service.analyze({ image, mode: "object" }), error => {
    assert.ok(errorCode("http", 500)(error));
    assert.deepEqual(error.body, failure);
    return true;
  });
});

test("currency is disabled by default and HTTP 501 preserves safe backend diagnostics", async () => {
  const disabled = analysis({ mode: "auto", service: "currency", status: "not_implemented" });
  const unexpected = analysis({ mode: "auto", service: "currency" });
  const enabled = analysis({ mode: "currency", service: "currency" });
  const replies = [json(disabled, 501), json(unexpected)];
  let calls = 0;
  const client = createApiClient({ fetchImpl: () => replies[calls++] });
  await assert.rejects(client.analyze({ image, mode: "currency" }), errorCode("currency_disabled"));
  assert.equal(calls, 0);
  await assert.rejects(client.analyze({ image, query: "identify currency" }), error => {
    assert.ok(errorCode("currency_disabled", 501)(error));
    assert.deepEqual(error.body, disabled);
    return true;
  });
  await assert.rejects(client.analyze({ image }), error => {
    assert.ok(errorCode("currency_disabled", 200)(error));
    assert.equal(error.body, null);
    return true;
  });
  const explicitlyEnabled = createApiClient({ currencyEnabled: true, fetchImpl: () => json(enabled) });
  assert.equal((await explicitlyEnabled.analyze({ image, mode: "currency" })).body.service_result.service_name, "currency");
});

test("invalid base URLs and timeouts are rejected", async () => {
  for (const baseUrl of ["ftp://example.test", "http://user:pass@example.test", "https://example.test/?secret=1"]) {
    assert.throws(() => createApiClient({ baseUrl }), errorCode("invalid_request"));
  }
  assert.throws(() => createApiClient({ analysisTimeoutMs: 0 }), errorCode("invalid_request"));
  await assert.rejects(createApiClient().health({ timeoutMs: Infinity }), errorCode("invalid_request"));
});

test("requests reject redirects so images and query text stay at the configured endpoint", async () => {
  const client = createApiClient({
    fetchImpl(_, options) {
      assert.equal(options.redirect, "error");
      return json(options.method === "GET" ? health : analysis());
    }
  });
  await client.health();
  await client.analyze({ image, mode: "object", query: "identify objects" });
});

test("analysis rejects successful responses with confidence outside the backend schema", async () => {
  for (const confidence of [-0.1, 1.1, "0.9"]) {
    const envelope = analysis();
    envelope.service_result.confidence = confidence;
    const client = createApiClient({ fetchImpl: () => json(envelope) });
    await assert.rejects(client.analyze({ image, mode: "object" }), errorCode("malformed_response", 200));
  }
});
