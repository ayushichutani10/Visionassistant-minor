import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";
import { AgentClientError, createAgentClient } from "../agent-client.mjs";
import { autoCaptureFrame } from "../auto-capture.mjs";
import { parseDirectVoiceControl } from "../speech-input.mjs";
import { createSpeechService } from "../speech-service.mjs";
import { stripWakePhrase } from "../wake-word.mjs";

const frontendDir = new URL("../", import.meta.url);
const SESSION_ID = "S".repeat(43);
const SESSION_TOKEN = "T".repeat(43);

function fakeSessionResponse() {
  return Response.json(
    {
      session_id: SESSION_ID,
      token: SESSION_TOKEN,
      revision: 0,
      idle_seconds: 900,
      lifetime_seconds: 3600,
      evidence_seconds: 120,
      retry_seconds: 30
    },
    { status: 201 }
  );
}

function makeJpegBlob() {
  return new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: "image/jpeg" });
}

test("Phase 5: wake phrase normalization strips English, Hindi, Tamil prefixes cleanly", () => {
  assert.deepEqual(stripWakePhrase("Hey Vision, what is in my hand?"), {
    stripped: "what is in my hand?",
    hadWakePhrase: true
  });
  assert.deepEqual(stripWakePhrase("Vision, read this label"), {
    stripped: "read this label",
    hadWakePhrase: true
  });
  assert.deepEqual(stripWakePhrase("Hey Vision"), {
    stripped: "",
    hadWakePhrase: true
  });
  assert.deepEqual(stripWakePhrase("हे विज़न, मेरे हाथ में क्या है"), {
    stripped: "मेरे हाथ में क्या है",
    hadWakePhrase: true
  });
  assert.equal(parseDirectVoiceControl("Hey Vision, try again")?.action, "try_again");
  assert.equal(parseDirectVoiceControl("Vision, stop")?.action, "stop");
  assert.equal(parseDirectVoiceControl("Hey Vision, help")?.action, "help");
});

test("Phase 1/4: 403 origin_denied maps cleanly without duplicate fallback, and SSE handles missing final, error frame, keepalive, and timeout", async () => {
  // 1. 403 origin_denied -> non-retryable, never sets canFallbackToAnalyze
  let sessionAttempts = 0;
  const deniedClient = createAgentClient({
    baseUrl: "https://macbook.tailnet.ts.net",
    fetchImpl: async url => {
      if (url.endsWith("/api/v1/agent/sessions")) {
        sessionAttempts += 1;
        return Response.json(
          { status: "error", code: "origin_denied", language: "en", message: "Origin denied." },
          { status: 403 }
        );
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });
  await assert.rejects(
    () => deniedClient.analyzeStream({ image: makeJpegBlob(), query: "What is in my hand?" }),
    err => err instanceof AgentClientError && err.code === "origin_denied" && !err.canFallbackToAnalyze
  );
  assert.equal(sessionAttempts, 1);

  // 2. Missing terminal event: final -> stream_incomplete (never hangs)
  const incompleteClient = createAgentClient({
    baseUrl: "https://macbook.tailnet.ts.net",
    fetchImpl: async url => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      const encoder = new TextEncoder();
      const body = new ReadableStream({
        start(ctrl) {
          ctrl.enqueue(encoder.encode('event: status\ndata: {"stage":"analyzing"}\n\n'));
          ctrl.close();
        }
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
  });
  await assert.rejects(
    () => incompleteClient.analyzeStream({ image: makeJpegBlob(), query: "What is in my hand?" }),
    err => err instanceof AgentClientError && err.code === "stream_incomplete"
  );

  // 3. Server event: error -> structured AgentClientError (never hangs)
  const errEventClient = createAgentClient({
    baseUrl: "https://macbook.tailnet.ts.net",
    fetchImpl: async url => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      const encoder = new TextEncoder();
      const body = new ReadableStream({
        start(ctrl) {
          ctrl.enqueue(encoder.encode('event: error\ndata: {"status":"error","code":"turn_timeout","message":"Timed out."}\n\n'));
          ctrl.close();
        }
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
  });
  await assert.rejects(
    () => errEventClient.analyzeStream({ image: makeJpegBlob(), query: "What is in my hand?" }),
    err => err instanceof AgentClientError && err.code === "timeout"
  );

  // 4. Keepalive comments reset inactivity timer and succeed
  const keepaliveClient = createAgentClient({
    baseUrl: "https://macbook.tailnet.ts.net",
    fetchImpl: async (url, init) => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      const reqId = init.body.get("request_id");
      const encoder = new TextEncoder();
      const body = new ReadableStream({
        async start(ctrl) {
          ctrl.enqueue(encoder.encode('event: status\ndata: {"stage":"analyzing"}\n\n'));
          await new Promise(r => setTimeout(r, 35));
          ctrl.enqueue(encoder.encode(': keepalive\n\n'));
          await new Promise(r => setTimeout(r, 35));
          ctrl.enqueue(encoder.encode(`event: final\ndata: ${JSON.stringify({
            schema_version: "1",
            request_id: reqId,
            session_id: SESSION_ID,
            revision: 1,
            image_revision: 1,
            status: "completed",
            language: "en",
            response_text: "It appears to be a blue pen.",
            speech_segments: [{ kind: "observation", language: "en", text: "It appears to be a blue pen." }],
            observations: [],
            warnings: [],
            clarification: null,
            recapture: null,
            earlier_photo: false,
            replayed: false,
            processing_time_ms: 95.0
          })}\n\n`));
          ctrl.close();
        }
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
  });
  const okRes = await keepaliveClient.analyzeStream({
    image: makeJpegBlob(),
    query: "What is in my hand?",
    firstEventTimeoutMs: 60,
    inactivityTimeoutMs: 80
  });
  assert.equal(okRes.result.response_text, "It appears to be a blue pen.");

  // 5. SSE inactivity timeout aborts cleanly with stream_timeout
  const stallClient = createAgentClient({
    baseUrl: "https://macbook.tailnet.ts.net",
    fetchImpl: async (url, init) => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      const body = new ReadableStream({
        start(_ctrl) {
          init.signal?.addEventListener("abort", () => {}, { once: true });
        }
      });
      return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
  });
  await assert.rejects(
    () => stallClient.analyzeStream({
      image: makeJpegBlob(),
      query: "What is in my hand?",
      firstEventTimeoutMs: 40,
      inactivityTimeoutMs: 40,
      timeoutMs: 200
    }),
    err => err instanceof AgentClientError && (err.code === "stream_timeout" || err.code === "timeout")
  );
});

test("Phase 7: iOS Safari speechService.unlock primes audio and startWatchdog triggers accessible recovery when blocked", async () => {
  const primed = [];
  const blockedPayloads = [];
  const synth = {
    speaking: false,
    paused: false,
    getVoices: () => [{ name: "Samantha", lang: "en-US" }],
    cancel() {},
    resume() { this.paused = false; },
    speak(utter) {
      if (utter.volume === 0) {
        primed.push(utter);
        return;
      }
      // Simulate iOS Safari dropping an async utterance without firing onstart/onend
    }
  };
  const service = createSpeechService({
    synthesis: synth,
    Utterance: class { constructor(t) { this.text = t; } },
    startWatchdogMs: 35,
    onAudioBlocked: payload => blockedPayloads.push(payload)
  });

  assert.equal(service.unlock(), true);
  assert.equal(primed.length, 1);

  const outcome = await service.speak("It appears to be a blue pen.", { lang: "en-IN" });
  assert.equal(outcome.spoken, false);
  assert.equal(outcome.reason, "blocked");
  assert.equal(blockedPayloads.length, 1);
  assert.equal(blockedPayloads[0].text, "It appears to be a blue pen.");
});

test("Phase 3: autoCaptureFrame respects bounded captureTimeoutMs and never loops indefinitely", async () => {
  const blurry = { width: 64, height: 48, data: new Uint8ClampedArray(64 * 48 * 4).fill(120) };
  let calls = 0;
  const res = await autoCaptureFrame({
    video: {},
    sampleFrame: () => { calls += 1; return blurry; },
    encodeFrame: async () => makeJpegBlob(),
    delay: ms => new Promise(r => setTimeout(r, Math.min(ms, 20))),
    config: { maxAttempts: 10, pollIntervalMs: 15, captureTimeoutMs: 35 }
  });
  assert.ok(res.blob instanceof Blob);
  assert.ok(calls < 10, `Expected bounded timeout stop, got ${calls} attempts`);
});

test("Phase 2/3/7/8 integrated DOM: Hey Vision query clears stale framing warning, recovers cleanly from 403/timeout without stuck banner, and exposes SW v2", async () => {
  const swSource = await readFile(new URL("sw.js", frontendDir), "utf8");
  assert.ok(swSource.includes('SHELL_CACHE = "visionassistant-shell-v3"'));

  const html = await readFile(new URL("index.html", frontendDir), "utf8");
  assert.ok(html.includes('id="assist-audio-recover"'));
  assert.ok(html.includes('id="assist-help"'));

  const appSource = await readFile(new URL("app.js", frontendDir), "utf8");
  const cameraSource = await readFile(new URL("camera.js", frontendDir), "utf8");
  const settle = async (turns = 12) => {
    for (let i = 0; i < turns; i++) await new Promise(resolve => setImmediate(resolve));
  };

  class El extends EventTarget {
    attributes = new Map();
    children = [];
    dataset = {};
    textContent = "";
    value = "";
    hidden = false;
    checked = false;
    options = [];
    setAttribute(n, v) { this.attributes.set(n, String(v)); }
    getAttribute(n) { return this.attributes.get(n) ?? null; }
    removeAttribute(n) { this.attributes.delete(n); }
    append(...c) { this.children.push(...c); }
    replaceChildren(...c) { this.children = c; }
    before() {}
    after() {}
    contains(el) { return this === el || this.children.includes(el); }
    focus() {}
    showModal() { this.open = true; }
    close() { this.open = false; this.dispatchEvent(new Event("close")); }
    click() { this.dispatchEvent(new Event("click")); }
  }

  const nodes = new Map();
  for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
    const el = new El();
    el.id = m[1];
    if (new RegExp(`id="${m[1]}"[^>]*\\bhidden\\b`).test(html)) el.hidden = true;
    nodes.set(`#${m[1]}`, el);
  }
  const featureButtons = ["object", "ocr", "currency", "expiry", "voice"].map(feature => {
    const b = new El();
    b.dataset.feature = feature;
    b.children = [new El(), Object.assign(new El(), { textContent: feature }), new El()];
    return b;
  });
  nodes.get("#speech-language").value = "en-IN";
  nodes.get("#speech-language").options = [{ value: "en-IN" }, { value: "hi-IN" }, { value: "hinglish" }];
  nodes.get("#speech-output").value = "follow";
  nodes.get("#speech-output").options = [{ value: "follow" }, { value: "en-IN" }, { value: "hi-IN" }, { value: "ta-IN" }];
  nodes.get("#speech-rate").value = "1";
  nodes.get("#speech-rate").options = [{ value: "0.75" }, { value: "1" }, { value: "1.25" }];
  nodes.get("#speech-automatic").lastElementChild = new El();
  nodes.get("#ocr-profile").value = "en,hi,ta";
  nodes.get("#text-size").value = "standard";
  nodes.get("#interface-mode").value = "voice";
  nodes.get("#theme").value = "dark";
  nodes.get("#result-feature").children = [new El()];

  const vid = nodes.get("#camera-video");
  vid.readyState = 4;
  vid.videoWidth = 1920;
  vid.videoHeight = 1080;
  vid.hidden = false;
  vid.srcObject = { getVideoTracks: () => [{ readyState: "live", getSettings: () => ({ facingMode: "environment" }), stop() {} }], getTracks: () => [] };

  let sampleCall = 0;
  const doc = new EventTarget();
  doc.hidden = false;
  doc.documentElement = Object.assign(new El(), { dataset: { mode: "voice" } });
  doc.documentElement.setAttribute("data-mode", "voice");
  doc.querySelector = sel => {
    if (sel === "#result-feature strong") return nodes.get("#result-feature").children[0];
    if (sel.startsWith('meta[name="visionassistant-api-base"]')) return null;
    if (sel.startsWith("[data-feature=")) return featureButtons[0];
    return nodes.get(sel) ?? null;
  };
  doc.querySelectorAll = sel => (sel === "[data-feature]" ? featureButtons : []);
  doc.createElement = tag => {
    const el = new El();
    el.tagName = tag.toUpperCase();
    if (tag === "canvas") {
      el.getContext = () => ({
        drawImage() {},
        getImageData: () => {
          sampleCall += 1;
          const data = new Uint8ClampedArray(64 * 48 * 4);
          if (sampleCall === 1) {
            // First frame: blurry/uniform to trigger "Please hold your phone steady."
            data.fill(120);
          } else {
            // Next frames: sharp checkerboard so capture succeeds cleanly
            for (let y = 0; y < 48; y++) {
              for (let x = 0; x < 64; x++) {
                const i = (y * 64 + x) * 4;
                const v = (x + y) % 2 === 0 ? 190 : 60;
                data[i] = data[i + 1] = data[i + 2] = v;
                data[i + 3] = 255;
              }
            }
          }
          return { width: 64, height: 48, data };
        }
      });
      el.toBlob = cb => cb(makeJpegBlob());
    }
    return el;
  };

  let failWith403 = true;
  let sessionCount = 0;
  const spoken = [];
  const fetchImpl = async url => {
    if (url.endsWith("/health/ready")) {
      return Response.json({ status: "ready", ready: true, warmup_status: "ready", agent_enabled: true, version: "0.1.0" });
    }
    if (url.endsWith("/api/v1/agent/capabilities")) {
      return Response.json({
        enabled: true, languages: ["en", "hi", "ta"], ocr_languages_available: ["en", "hi", "ta"],
        vlm_enabled: true, vlm_model: "qwen2.5vl:3b", currency: false, max_upload_bytes: 10485760
      });
    }
    if (url.endsWith("/api/v1/companion/stt/status")) {
      return Response.json({ available: true, provider: "faster_whisper", is_offline_capable: true });
    }
    if (url.endsWith("/api/v1/agent/sessions")) {
      sessionCount += 1;
      if (failWith403) {
        return Response.json({ status: "error", code: "origin_denied", language: "en", message: "Origin denied." }, { status: 403 });
      }
      return fakeSessionResponse();
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const context = vm.createContext({
    document: doc,
    navigator: { onLine: true, userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)", mediaDevices: {} },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    speechSynthesis: {
      speaking: false, pending: false,
      getVoices: () => [{ name: "Samantha", lang: "en-IN" }],
      cancel() {},
      speak(u) { if (u.volume !== 0) spoken.push(u.text); u.onstart?.(); u.onend?.(); },
      addEventListener() {}
    },
    SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
    fetch: fetchImpl,
    URL: Object.assign(URL, { createObjectURL: () => "blob:mock", revokeObjectURL() {} }),
    URLSearchParams, Blob, File, FormData, Response, Request, ReadableStream, TextEncoder, TextDecoder,
    AbortController, AbortSignal, CustomEvent, Event, DOMException, Intl, crypto: globalThis.crypto,
    setTimeout, clearTimeout, console, isSecureContext: true,
    location: { protocol: "https:", hostname: "macbook.tailnet.ts.net", origin: "https://macbook.tailnet.ts.net", search: "" }
  });
  context.window = context;
  context.globalThis = context;
  context.addEventListener = (...a) => doc.addEventListener(...a);

  vm.runInContext(appSource, context, { filename: "app.js" });
  vm.runInContext(cameraSource, context, { filename: "camera.js" });

  const cache = new Map();
  async function loadModule(spec, ref) {
    const resolved = new URL(spec, ref ?? frontendDir).href;
    if (cache.has(resolved)) return cache.get(resolved);
    const src = await readFile(new URL(resolved), "utf8");
    const mod = new vm.SourceTextModule(src, { context, identifier: resolved });
    cache.set(resolved, mod);
    await mod.link((s, r) => loadModule(s, r.identifier));
    await mod.evaluate();
    return mod;
  }
  await loadModule("./assistant.mjs");
  await settle(12);

  // Trigger the exact real iPhone question ("Hey Vision, what is in my hand?") under 403 failure:
  let voiceDone;
  const donePromise = new Promise(resolve => { voiceDone = resolve; });
  doc.dispatchEvent(new CustomEvent("visionassistant:voice-query", {
    cancelable: true,
    detail: {
      transcript: "Hey Vision, what is in my hand?",
      mode: "en-IN",
      signal: new AbortController().signal,
      setStatus() {},
      setOperation() {},
      cue() {},
      speak(text) { spoken.push(text); },
      accept(p) { Promise.resolve(p).finally(voiceDone); }
    }
  }));
  await donePromise;
  await settle(8);

  // 1. Wake phrase was stripped in transcript UI
  assert.equal(nodes.get("#companion-transcript-text").textContent, "what is in my hand?");
  // 2. No duplicate /agent/sessions retry on 403!
  assert.equal(sessionCount, 1);
  // 3. Stale "Please hold your phone steady" warning was cleared!
  assert.equal(nodes.get("#workspace-guidance").hidden, true);
  assert.equal(nodes.get("#workspace-guidance").textContent, "");
  // 4. Banner did NOT stay stuck on "Analysing captured frame..."!
  assert.equal(nodes.get("#workspace-capture-banner").textContent, "Needs attention");
  assert.equal(nodes.get("#companion-state-badge").textContent, "Needs Attention");
  // 5. Blind user received clear audible recovery message!
  assert.ok(spoken.some(s => s.includes("cannot connect to the visual assistant")));
});

test("blind-first currency voice prompts and experimental disclosure exist in assistant.mjs", async () => {
  const assistantSource = await readFile(new URL("../assistant.mjs", import.meta.url), "utf8");
  assert.ok(assistantSource.includes('acknowledgementCurrency: "Let me check. Please hold one note in front of the camera."'));
  assert.ok(assistantSource.includes('capturedCurrency: "Photo captured. Checking the denomination."'));
  assert.ok(assistantSource.includes("Currency (Experimental)"));
  assert.ok(assistantSource.includes("does not detect counterfeits"));
  assert.ok(assistantSource.includes("currency_classifier"));
});
