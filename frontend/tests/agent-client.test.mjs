import assert from "node:assert/strict";
import test from "node:test";
import { createApiClient } from "../api-client.mjs";
import {
  AgentClientError,
  BACKEND_URL_STORAGE_KEY,
  buildAgentSpeechSegments,
  createAgentClient,
  DEFAULT_RUNTIME_API_BASE_URL,
  resolveConfiguredBackendUrl
} from "../agent-client.mjs";

const SESSION_ID = "A".repeat(43);
const SESSION_TOKEN = "B".repeat(43);
const JPEG_BLOB = new Blob(["fake-jpeg-bytes"], { type: "image/jpeg" });

const json = (value, status = 200) => Response.json(value, { status });

function createdSession(revision = 0) {
  return {
    session_id: SESSION_ID,
    token: SESSION_TOKEN,
    revision,
    idle_seconds: 900,
    lifetime_seconds: 3600,
    evidence_seconds: 120,
    retry_seconds: 30
  };
}

function resultEnvelope({
  requestId = "550e8400-e29b-41d4-a716-446655440000",
  revision = 1,
  status = "completed",
  language = "en",
  responseText = "Text detected.\nEXP 31 DEC 2030",
  speechSegments = [
    { kind: "observation", language: "en", text: "Text detected." },
    { kind: "source", language: null, text: "EXP 31 DEC 2030" }
  ],
  replayed = false
} = {}) {
  return {
    schema_version: "1",
    request_id: requestId,
    session_id: SESSION_ID,
    revision,
    image_revision: 1,
    status,
    language,
    response_text: responseText,
    speech_segments: speechSegments,
    observations: [],
    warnings: [],
    clarification: null,
    recapture: null,
    earlier_photo: false,
    replayed,
    processing_time_ms: 21.5
  };
}

test("resolveConfiguredBackendUrl prioritizes ?api=, then storage, then default 8000", () => {
  const store = new Map([[BACKEND_URL_STORAGE_KEY, "http://127.0.0.1:8001/"]]);
  const storage = { getItem: key => store.get(key) ?? null };

  assert.equal(
    resolveConfiguredBackendUrl({ search: "?api=http://localhost:9000/", storage }),
    "http://localhost:9000"
  );
  assert.equal(
    resolveConfiguredBackendUrl({ search: "", storage }),
    "http://127.0.0.1:8001"
  );
  assert.equal(
    resolveConfiguredBackendUrl({ search: "?api=http://user:pass@bad.test", storage: { getItem: () => null } }),
    DEFAULT_RUNTIME_API_BASE_URL
  );
});

test("apiClient supports setBaseUrl, getBaseUrl, and /health/ready (200 and 503)", async () => {
  const calls = [];
  let status = 503;
  const client = createApiClient({
    fetchImpl(url) {
      calls.push(url);
      return json({
        status: status === 200 ? "ready" : "not_ready",
        ready: status === 200,
        warmup_status: status === 200 ? "ready" : "warming"
      }, status);
    }
  });
  assert.equal(client.getBaseUrl(), "http://127.0.0.1:8001");
  assert.equal(client.setBaseUrl("http://127.0.0.1:8000/"), "http://127.0.0.1:8000");

  const warming = await client.ready();
  assert.equal(warming.status, 503);
  assert.equal(warming.body.ready, false);

  status = 200;
  const ready = await client.ready();
  assert.equal(ready.status, 200);
  assert.equal(ready.body.ready, true);
  assert.deepEqual(calls, ["http://127.0.0.1:8000/health/ready", "http://127.0.0.1:8000/health/ready"]);
});

test("agentClient fetches capabilities, updates upload cap, and keeps bearer token private in memory", async () => {
  const client = createAgentClient({
    fetchImpl(url, options) {
      if (url.endsWith("/capabilities")) {
        assert.equal(options.headers["Accept-Language"], "hi-IN");
        return json({
          enabled: true,
          languages: ["en", "hi", "ta"],
          ocr_languages_available: ["en", "hi", "ta"],
          detection_weights_available: true,
          ocr_reader_loaded: true,
          detector_loaded: true,
          detector_warmed: true,
          expiry_configured: true,
          currency: false,
          cloud_planning: false,
          max_upload_bytes: 5 * 1024 * 1024
        });
      }
      if (url.endsWith("/sessions")) {
        assert.equal(options.method, "POST");
        assert.equal(options.credentials, "omit");
        assert.equal(options.cache, "no-store");
        assert.equal(options.redirect, "error");
        return json(createdSession(0), 201);
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const caps = await client.capabilities({ language: "hi-IN" });
  assert.equal(caps.currency, false);
  assert.equal(caps.enabled, true);

  const info = await client.startSession({ language: "hi" });
  assert.equal(info.active, true);
  assert.equal(info.sessionId, SESSION_ID);
  assert.equal(info.revision, 0);
  assert.equal(info.maxUploadBytes, 5 * 1024 * 1024);
  assert.equal("token" in info, false);

  const huge = new Blob([new Uint8Array(5 * 1024 * 1024 + 1)], { type: "image/jpeg" });
  await assert.rejects(
    client.analyze({ image: huge, query: "Read text" }),
    err => err instanceof AgentClientError && err.code === "too_large"
  );
});

test("analyze and followup advance revision monotonically and route verbatim source segments", async () => {
  const uuids = [
    "11111111-1111-4111-8111-111111111111",
    "22222222-2222-4222-8222-222222222222"
  ];
  let idx = 0;
  const seen = [];

  const client = createAgentClient({
    uuid: () => uuids[idx++],
    async fetchImpl(url, options) {
      seen.push({ url, method: options.method, headers: options.headers });
      if (url.endsWith("/sessions")) return json(createdSession(0), 201);
      if (url.endsWith("/analyze")) {
        assert.equal(options.headers.Authorization, `Bearer ${SESSION_TOKEN}`);
        assert.equal(options.headers["Accept-Language"], "ta-IN");
        const form = options.body;
        assert.equal(form.get("session_id"), SESSION_ID);
        assert.equal(form.get("request_id"), uuids[0]);
        assert.equal(form.get("expected_revision"), "0");
        assert.equal(form.get("language"), "ta");
        assert.equal(form.get("ocr_languages"), "en,hi,ta");
        return json(resultEnvelope({
          requestId: uuids[0],
          revision: 1,
          language: "ta",
          responseText: "உரை கண்டறியப்பட்டது.\nMilk\nनमस्ते\nவணக்கம்",
          speechSegments: [
            { kind: "observation", language: "ta", text: "உரை கண்டறியப்பட்டது." },
            { kind: "source", language: null, text: "Milk\nनमस्ते\nவணக்கம்" }
          ]
        }));
      }
      if (url.endsWith("/followup")) {
        assert.equal(options.headers["Content-Type"], "application/json");
        const payload = JSON.parse(options.body);
        assert.equal(payload.request_id, uuids[1]);
        assert.equal(payload.expected_revision, 1);
        assert.equal(payload.query, "Is it expired?");
        return json(resultEnvelope({
          requestId: uuids[1],
          revision: 2,
          language: "en",
          responseText: "No expiry date was found on the label.",
          speechSegments: [{ kind: "guidance", language: "en", text: "No expiry date was found on the label." }]
        }));
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const first = await client.analyze({
    image: JPEG_BLOB,
    query: "Read this label",
    language: "ta-IN",
    ocrLanguages: ["en", "hi", "ta"]
  });
  assert.equal(first.status, 200);
  assert.equal(client.getSessionInfo().revision, 1);
  assert.equal(first.speechLocale, "ta-IN");
  // Verbatim mixed-script source segments preserve exact characters and script lang tags.
  const sourceSegs = first.speechSegments.filter(seg => seg.kind === "source");
  assert.equal(sourceSegs.map(s => s.text).join(""), "Milk\nनमस्ते\nவணக்கம்");
  assert.deepEqual(sourceSegs.map(s => s.lang), ["en-IN", "hi-IN", "ta-IN"]);

  const second = await client.followup({ query: "Is it expired?", language: "en" });
  assert.equal(second.status, 200);
  assert.equal(client.getSessionInfo().revision, 2);
  assert.equal(seen.length, 3);
});

test("explicit retryLast reuses exact request_id and expected_revision within 30s and expires afterward", async () => {
  let clock = 1_000_000;
  let attempts = 0;
  const fixedId = "33333333-3333-4333-8333-333333333333";

  const client = createAgentClient({
    now: () => clock,
    uuid: () => fixedId,
    fetchImpl(url, options) {
      if (url.endsWith("/sessions")) return json(createdSession(0), 201);
      if (url.endsWith("/followup")) {
        attempts += 1;
        const payload = JSON.parse(options.body);
        assert.equal(payload.request_id, fixedId);
        assert.equal(payload.expected_revision, 0);
        if (attempts === 1) return Promise.reject(new TypeError("network down"));
        return json(resultEnvelope({ requestId: fixedId, revision: 1, replayed: true }));
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await client.startSession();
  await assert.rejects(
    client.followup({ query: "What is in front of me?" }),
    err => err instanceof AgentClientError && err.code === "network" && err.retryable
  );
  assert.equal(client.getSessionInfo().hasPendingRetry, true);

  clock += 10_000;
  const replayed = await client.retryLast();
  assert.equal(replayed.result.replayed, true);
  assert.equal(client.getSessionInfo().revision, 1);
  assert.equal(client.getSessionInfo().hasPendingRetry, false);

  // After 30s retry window expires, retryLast must reject with retry_unavailable.
  attempts = 0;
  await assert.rejects(
    client.followup({ query: "Check again" }),
    err => err instanceof AgentClientError && err.code === "network"
  );
  clock += 31_000;
  assert.equal(client.getSessionInfo().hasPendingRetry, false);
  await assert.rejects(
    client.retryLast(),
    err => err instanceof AgentClientError && err.code === "retry_unavailable"
  );
});

test("handles 409 stale_revision, 401 expiration, 503 agent_disabled, and 503 Result envelopes", async () => {
  let step = 0;
  const client = createAgentClient({
    fetchImpl(url) {
      if (url.endsWith("/sessions") && step === 0) return json(createdSession(0), 201);
      step += 1;
      if (step === 1) {
        return json({ status: "error", code: "stale_revision", message: "Check revision.", language: "en", revision: 4 }, 409);
      }
      if (step === 2) {
        return json(resultEnvelope({ revision: 5, status: "unavailable", responseText: "Temporarily busy." }), 503);
      }
      if (step === 3) {
        return json({ status: "error", code: "inaccessible", message: "Start a new session.", language: "en" }, 401);
      }
      return json({ status: "error", code: "agent_disabled", message: "Disabled.", language: "en" }, 503);
    }
  });

  await client.startSession();
  await assert.rejects(
    client.followup({ query: "Hello" }),
    err => err instanceof AgentClientError && err.code === "revision_conflict" && err.revision === 4
  );
  assert.equal(client.getSessionInfo().revision, 4);

  const busyResult = await client.followup({ query: "Retry now" });
  assert.equal(busyResult.status, 503);
  assert.equal(busyResult.result.status, "unavailable");
  assert.equal(client.getSessionInfo().revision, 5);

  await assert.rejects(
    client.followup({ query: "Expired?" }),
    err => err instanceof AgentClientError && err.code === "session_expired"
  );
  assert.equal(client.getSessionInfo().active, false);

  await assert.rejects(
    client.startSession(),
    err => err instanceof AgentClientError && err.code === "agent_disabled"
  );
});

test("clearSession and deleteSession send X-Expected-Revision and clean up state", async () => {
  const calls = [];
  const client = createAgentClient({
    fetchImpl(url, options) {
      calls.push({ url, method: options.method, rev: options.headers?.["X-Expected-Revision"] });
      if (url.endsWith("/sessions")) return json(createdSession(2), 201);
      if (url.endsWith("/clear")) return json({ session_id: SESSION_ID, revision: 3, status: "cleared" }, 200);
      if (options.method === "DELETE") return new Response(null, { status: 204 });
      throw new Error(`Unexpected request: ${options.method} ${url}`);
    }
  });

  await client.startSession();
  const cleared = await client.clearSession({ language: "en" });
  assert.equal(cleared.revision, 3);
  const deleted = await client.deleteSession();
  assert.equal(deleted.deleted, true);
  assert.equal(client.getSessionInfo().active, false);
  assert.equal(calls[1].rev, "2");
  assert.equal(calls[2].rev, "3");
});

test("buildAgentSpeechSegments preserves verbatim Unicode joiners and falls back cleanly", () => {
  const verbatim = "வணக்கம்\u200c\nMRP ₹50";
  const segments = buildAgentSpeechSegments({
    language: "en",
    response_text: verbatim,
    speech_segments: [
      { kind: "guidance", language: "en", text: "Text on the package:" },
      { kind: "source", language: null, text: verbatim }
    ]
  }, "ta,en");
  assert.equal(segments[0].text, "Text on the package:");
  assert.equal(segments[0].lang, "en-IN");
  const joinedSource = segments.filter(s => s.kind === "source").map(s => s.text).join("");
  assert.equal(joinedSource, verbatim);
});

test("cancel aborts in-flight turn while keeping retry available, and setBaseUrl clears session", async () => {
  const client = createAgentClient({
    fetchImpl(url, { signal }) {
      if (url.endsWith("/sessions")) return json(createdSession(0), 201);
      return new Promise((_, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
      });
    }
  });
  await client.startSession();
  const pending = client.followup({ query: "Still working?" });
  await Promise.resolve();
  assert.equal(client.cancel(), true);
  await assert.rejects(pending, err => err instanceof AgentClientError && err.code === "cancelled");
  assert.equal(client.getSessionInfo().hasPendingRetry, true);

  client.setBaseUrl("http://127.0.0.1:8001");
  assert.equal(client.getSessionInfo().active, false);
  assert.equal(client.getSessionInfo().hasPendingRetry, false);
});

test("429 capacity and invalid inputs map to structured AgentClientError codes", async () => {
  const client = createAgentClient({
    fetchImpl() {
      return json({ status: "error", code: "capacity", message: "The service is busy.", language: "en" }, 429);
    }
  });
  await assert.rejects(
    client.startSession(),
    err => err instanceof AgentClientError && err.code === "capacity" && err.status === 429 && err.retryable
  );
  await assert.rejects(
    client.analyze({ image: new Blob(["x"], { type: "image/gif" }), query: "Read" }),
    err => err instanceof AgentClientError && err.code === "unsupported_image"
  );
  await assert.rejects(
    client.followup({ query: "   " }),
    err => err instanceof AgentClientError && err.code === "invalid_request"
  );
});
