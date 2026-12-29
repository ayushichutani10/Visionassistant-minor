import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  AgentClientError,
  createAgentClient,
  resolveConfiguredBackendUrl
} from "../agent-client.mjs";
import { ASSISTANT_STATES, createAssistantController } from "../assistant-controller.mjs";
import {
  createBrowserHapticProvider,
  createConnectivityMonitor,
  parseLaunchParams
} from "../device-providers.mjs";
import { createLiveVision } from "../live-vision.mjs";
import { encodePcm16Wav, parseDirectVoiceControl } from "../speech-input.mjs";
import { createSpeechService } from "../speech-service.mjs";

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

function makeSseResponse(events) {
  const encoder = new TextEncoder();
  const payload = events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(payload));
      controller.close();
    }
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" }
  });
}

test("F1: agentClient.guidance sends companion headers and returns structured guidance", async () => {
  const seen = [];
  const client = createAgentClient({
    baseUrl: "https://vision.example.test",
    fetchImpl: async (url, init) => {
      seen.push({ url, headers: init.headers, method: init.method });
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      if (url.endsWith("/api/v1/companion/guidance")) {
        return Response.json({
          status: "completed",
          language: "hi",
          task: "ocr",
          mirrored: true,
          guidance: {
            capture_ready: false,
            quality_score: 0.42,
            issues: ["too_dark"],
            directions: ["move_to_brighter_light"],
            spoken_guidance: "रोशनी कम है। कृपया थोड़ी अधिक रोशनी में जाएँ।",
            recommended_haptic: "adjust",
            metrics: { brightness: 28.0 }
          }
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const res = await client.guidance({
    image: makeJpegBlob(),
    task: "ocr",
    includeObjects: true,
    mirrored: true,
    language: "hi"
  });

  assert.equal(res.guidance.capture_ready, false);
  assert.equal(res.guidance.recommended_haptic, "adjust");
  const call = seen.find(c => c.url.endsWith("/api/v1/companion/guidance"));
  assert.ok(call);
  assert.equal(call.headers.Authorization, `Bearer ${SESSION_TOKEN}`);
  assert.equal(call.headers["Accept-Language"], "hi-IN");
  assert.equal(call.headers["X-Guidance-Task"], "ocr");
  assert.equal(call.headers["X-Include-Objects"], "true");
  assert.equal(call.headers["X-Camera-Mirrored"], "true");
});

test("F1: agentClient.observe sends sequence, timestamp, proactive and watch-object headers", async () => {
  const seen = [];
  const client = createAgentClient({
    baseUrl: "http://127.0.0.1:8000",
    fetchImpl: async (url, init) => {
      seen.push({ url, headers: init.headers });
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      if (url.endsWith("/api/v1/companion/observe")) {
        return Response.json({
          status: "completed",
          stale_rejected: false,
          skipped_duplicate: false,
          recommended_next_ms: 4500,
          objects: [{ label: "bottle", confidence: 0.91, position: "center" }],
          proactive_notifications: [
            { kind: "watched_object_found", spoken_text: "A bottle is visible in front of you." }
          ]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const res = await client.observe({
    image: makeJpegBlob(),
    timestampMs: 1700000000000,
    sequence: 7,
    proactiveEnabled: true,
    watchObject: "bottle",
    mirrored: false,
    language: "en"
  });

  assert.equal(res.recommended_next_ms, 4500);
  assert.equal(res.proactive_notifications.length, 1);
  const call = seen.find(c => c.url.endsWith("/api/v1/companion/observe"));
  assert.equal(call.headers["X-Request-Sequence"], "7");
  assert.equal(call.headers["X-Frame-Timestamp-Ms"], "1700000000000");
  assert.equal(call.headers["X-Proactive-Enabled"], "true");
  assert.equal(call.headers["X-Watch-Object"], "bottle");
  assert.equal(call.headers["X-Camera-Mirrored"], "false");
});

test("F1: agentClient.analyzeStream streams sentences and accepts no_result / recapture_required statuses", async () => {
  const sentences = [];
  const statuses = [];
  const client = createAgentClient({
    baseUrl: "http://127.0.0.1:8000",
    fetchImpl: async (url, init) => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      if (url.endsWith("/api/v1/companion/analyze/stream")) {
        assert.equal(init.headers["X-Camera-Mirrored"], "false");
        return makeSseResponse([
          ["status", { stage: "ready", model_used: "qwen2.5vl:3b" }],
          ["sentence", { index: 0, text: "This looks like a medicine strip.", language: "en" }],
          ["final", {
            schema_version: "1",
            request_id: init.body.get("request_id"),
            session_id: SESSION_ID,
            revision: 1,
            image_revision: 1,
            status: "recapture_required",
            language: "en",
            response_text: "The printed text is too blurry to read. Hold the strip steady and slightly closer.",
            speech_segments: [
              { kind: "guidance", language: "en", text: "The printed text is too blurry to read. Hold the strip steady and slightly closer." }
            ],
            observations: [],
            warnings: ["blurry"],
            clarification: null,
            recapture: { reason: "blurry" },
            earlier_photo: false,
            replayed: false,
            processing_time_ms: 120.4
          }]
        ]);
      }
      if (url.endsWith("/api/v1/agent/followup")) {
        const body = JSON.parse(init.body);
        return Response.json({
          schema_version: "1",
          request_id: body.request_id,
          session_id: SESSION_ID,
          revision: 2,
          image_revision: 1,
          status: "no_result",
          language: "en",
          response_text: "No printed expiry date was found on this side of the package.",
          speech_segments: [{ kind: "guidance", language: "en", text: "No printed expiry date was found on this side of the package." }],
          observations: [],
          warnings: [],
          clarification: null,
          recapture: null,
          earlier_photo: true,
          replayed: false,
          processing_time_ms: 12.1
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const streamed = await client.analyzeStream({
    image: makeJpegBlob(),
    query: "Read this medicine strip",
    mirrored: false,
    onStatus: s => statuses.push(s),
    onSentence: s => sentences.push(s.text)
  });

  assert.equal(statuses[0].model_used, "qwen2.5vl:3b");
  assert.deepEqual(sentences, ["This looks like a medicine strip."]);
  assert.equal(streamed.result.status, "recapture_required");
  assert.equal(client.getSessionInfo().revision, 1);

  const followup = await client.followup({ query: "Is there an expiry date?" });
  assert.equal(followup.result.status, "no_result");
  assert.equal(client.getSessionInfo().revision, 2);
});

test("F1: agentClient.sttStatus, transcribeAudio, and WAV encoder handle 200 and 503 fallback honestly", async () => {
  const wav = encodePcm16Wav(new Float32Array([0, 0.25, -0.25, 0.5]), 16000);
  assert.equal(wav.type, "audio/wav");
  const header = new Uint8Array(await wav.arrayBuffer());
  assert.equal(String.fromCharCode(...header.slice(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...header.slice(8, 12)), "WAVE");

  let mode = "available";
  const client = createAgentClient({
    baseUrl: "http://127.0.0.1:8000",
    fetchImpl: async url => {
      if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
      if (url.endsWith("/api/v1/companion/stt/status")) {
        return Response.json({
          available: mode === "available",
          provider: mode === "available" ? "faster-whisper" : null,
          is_offline_capable: mode === "available",
          fallback: "browser_web_speech"
        });
      }
      if (url.endsWith("/api/v1/companion/stt/transcribe")) {
        if (mode !== "available") {
          return Response.json(
            { status: "unavailable", code: "local_stt_unavailable", message: "No local STT runtime installed.", fallback: "browser_web_speech" },
            { status: 503 }
          );
        }
        return Response.json({
          status: "completed",
          transcript: "What is in front of me",
          language: "en",
          confidence: 0.92,
          is_silence: false,
          noise_level: "noisy",
          duration_seconds: 1.4,
          provider: "faster-whisper",
          is_offline: true,
          warnings: ["noisy_background"]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  const st = await client.sttStatus();
  assert.equal(st.is_offline_capable, true);

  const tx = await client.transcribeAudio({ audio: wav, language: "en" });
  assert.equal(tx.transcript, "What is in front of me");
  assert.equal(tx.noise_level, "noisy");

  mode = "unavailable";
  await assert.rejects(
    () => client.transcribeAudio({ audio: wav, language: "en" }),
    err => err instanceof AgentClientError && err.code === "stt_unavailable" && err.status === 503
  );
});

test("F1/F2: AssistantController uses /companion/observe, honors recommended_next_ms, and maps guidance haptics", async () => {
  const vibrated = [];
  const spoken = [];
  const observeCalls = [];
  let scheduledDelay = null;

  const haptics = createBrowserHapticProvider({
    navigatorObj: { vibrate: pattern => { vibrated.push(pattern); return true; } },
    enabled: true
  });

  const fakeAgent = {
    getSessionInfo: () => ({ active: true, sessionId: SESSION_ID, revision: 1 }),
    async observe(args) {
      observeCalls.push(args);
      return {
        status: "completed",
        stale_rejected: false,
        skipped_duplicate: false,
        recommended_next_ms: 4500,
        objects: [{ label: "bottle", confidence: 0.92, position: "center" }],
        proactive_notifications: [{ kind: "watched_object_found", spoken_text: "Your bottle is directly ahead." }]
      };
    },
    async guidance() {
      return {
        status: "completed",
        guidance: {
          capture_ready: false,
          quality_score: 0.45,
          spoken_guidance: "Move slightly back to fit the label.",
          recommended_haptic: "adjust"
        }
      };
    }
  };

  const speech = createSpeechService({
    synthesis: {
      speaking: false,
      pending: false,
      getVoices: () => [{ name: "Test EN", lang: "en-IN" }],
      cancel() {},
      speak(u) {
        spoken.push(u.text);
        u.onstart?.();
        u.onend?.();
      }
    },
    Utterance: class { constructor(text) { this.text = text; } }
  });

  // 64x48 sharp checkerboard frame so client-side quality gate passes
  const sharpFrame = () => {
    const data = new Uint8ClampedArray(64 * 48 * 4);
    for (let y = 0; y < 48; y++) {
      for (let x = 0; x < 64; x++) {
        const idx = (y * 64 + x) * 4;
        const v = (x + y) % 2 === 0 ? 190 : 70;
        data[idx] = data[idx + 1] = data[idx + 2] = v;
        data[idx + 3] = 255;
      }
    }
    return { width: 64, height: 48, data };
  };

  const controller = createAssistantController({
    agentClient: fakeAgent,
    legacyClient: { analyze: async () => { throw new Error("Legacy analyze should not run when companion observe succeeds"); } },
    speechService: speech,
    startCamera: async () => true,
    stopCamera: () => {},
    isCameraLive: () => true,
    sampleFrame: sharpFrame,
    encodeFrame: async () => makeJpegBlob(),
    getAwarenessMode: () => "awareness",
    getWatchObject: () => "bottle",
    isCameraMirrored: () => false,
    useCompanionObserve: () => true,
    hapticProvider: haptics,
    liveVisionConfig: {
      announcementCooldownMs: 0
    }
  });

  const guidanceRes = await controller.checkFraming({ task: "ocr" });
  assert.equal(guidanceRes.guidance.recommended_haptic, "adjust");
  assert.ok(spoken.some(s => s.includes("Move slightly back")));
  assert.deepEqual(vibrated.at(-1), [30, 45, 30]);

  await controller.startAssistance();
  try {
    await new Promise(resolve => setTimeout(resolve, 25));
    assert.equal(controller.getState(), ASSISTANT_STATES.OBSERVING);
    assert.equal(observeCalls.length, 1);
    assert.equal(observeCalls[0].sequence, 1);
    assert.equal(observeCalls[0].watchObject, "bottle");
    assert.equal(observeCalls[0].proactiveEnabled, true);
    assert.ok(spoken.some(s => s.includes("Your bottle is directly ahead.")));
  } finally {
    await controller.stopAssistance({ announce: false });
  }

  // Also test LiveVision recommended_next_ms scheduling directly
  const lv = createLiveVision({
    sampleFrame: sharpFrame,
    encodeFrame: async () => makeJpegBlob(),
    analyzeFrame: async () => ({
      objects: [],
      skippedDuplicate: true,
      recommendedNextMs: 6500
    }),
    schedule: (_fn, ms) => { scheduledDelay = ms; return 1; },
    cancelSchedule: () => {}
  });
  lv.start();
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.equal(scheduledDelay, 6500);
  lv.stop();
});

test("F2/F4: voice control parser supports framing, retake, help, watch object, and multilingual commands", () => {
  assert.equal(parseDirectVoiceControl("check framing")?.action, "check_framing");
  assert.equal(parseDirectVoiceControl("फ्रेम जाँचो")?.action, "check_framing");
  assert.equal(parseDirectVoiceControl("கேமரா நிலை")?.action, "check_framing");
  assert.equal(parseDirectVoiceControl("retake photo")?.action, "retake");
  assert.equal(parseDirectVoiceControl("नया फोटो लो")?.action, "retake");
  assert.equal(parseDirectVoiceControl("help")?.action, "help");
  assert.equal(parseDirectVoiceControl("watch for my bottle")?.action, "watch_object");
  assert.equal(parseDirectVoiceControl("watch for my bottle")?.target, "bottle");
  assert.equal(parseDirectVoiceControl("stop watching")?.action, "clear_watch");
});

test("F4/F5: launch params, connectivity monitor, and environment-based backend URL resolution", () => {
  const siriLaunch = parseLaunchParams("?launch=live&lang=ta&source=siri");
  assert.equal(siriLaunch.autoFocusVoice, true);
  assert.equal(siriLaunch.requestedAwarenessMode, "awareness");
  assert.equal(siriLaunch.requestedLanguage, "ta");
  assert.equal(siriLaunch.activationSource, "siri");

  const framingLaunch = parseLaunchParams("?launch=voice&action=framing&source=action_button");
  assert.equal(framingLaunch.requestedAction, "framing");
  assert.equal(framingLaunch.activationSource, "action_button");

  const metaDoc = {
    querySelector: sel => sel.includes("visionassistant-api-base")
      ? { getAttribute: () => "https://api.vision.example.org" }
      : null
  };
  assert.equal(
    resolveConfiguredBackendUrl({ search: "", storage: null, runtimeConfig: null, documentObj: metaDoc }),
    "https://api.vision.example.org"
  );
  assert.equal(
    resolveConfiguredBackendUrl({
      search: "",
      storage: null,
      runtimeConfig: { apiBaseUrl: "https://runtime.vision.example.org" },
      documentObj: metaDoc
    }),
    "https://runtime.vision.example.org"
  );
  // Same-origin HTTPS fallback for Tailscale Serve / Caddy mobile deployments
  assert.equal(
    resolveConfiguredBackendUrl({
      search: "",
      storage: null,
      runtimeConfig: null,
      documentObj: null,
      locationObj: { protocol: "https:", origin: "https://macbook.tailnet.ts.net" }
    }),
    "https://macbook.tailnet.ts.net"
  );

  // Honest offline connectivity status: never claims offline STT unless backend confirms it.
  const conn = createConnectivityMonitor({ navigatorObj: { onLine: false } });
  conn.updateBackendStatus({ reachable: false, vlmAvailable: false, sttAvailable: false });
  assert.match(conn.getSummary().statusMessage, /offline/i);
  assert.equal(conn.getSummary().localSttAvailable, false);
  conn.updateBackendStatus({ reachable: true, vlmAvailable: true, sttAvailable: true, sttProvider: "faster-whisper" });
  assert.match(conn.getSummary().statusMessage, /faster-whisper/);
});

test("F3: PWA manifest, PNG icons, static /voice route, index.html hooks, and sw.js privacy invariants", async () => {
  const manifest = JSON.parse(await readFile(new URL("manifest.json", frontendDir), "utf8"));
  assert.equal(manifest.display, "standalone");
  assert.ok(manifest.start_url.includes("launch=voice"));
  assert.ok(manifest.shortcuts.length >= 3);

  const iconPaths = [
    "icons/icon-192.png",
    "icons/icon-512.png",
    "icons/icon-maskable-512.png",
    "icons/apple-touch-icon-180.png"
  ];
  for (const rel of iconPaths) {
    const bytes = new Uint8Array(await readFile(new URL(rel, frontendDir)));
    assert.deepEqual([...bytes.slice(0, 4)], [0x89, 0x50, 0x4e, 0x47], `${rel} must be a valid PNG`);
  }

  const html = await readFile(new URL("index.html", frontendDir), "utf8");
  assert.ok(html.includes('href="icons/apple-touch-icon-180.png"'));
  assert.ok(html.includes('name="visionassistant-api-base"'));
  assert.ok(html.includes('id="assist-guidance"'));
  assert.ok(html.includes('id="assist-upload"'));
  assert.ok(html.includes('id="assist-cancel"'));
  assert.ok(html.includes('id="companion-connectivity-banner"'));
  assert.ok(html.includes('id="companion-shortcut-banner"'));
  assert.ok(html.includes('id="pwa-install-btn"'));

  const voiceRoute = await readFile(new URL("voice/index.html", frontendDir), "utf8");
  assert.ok(voiceRoute.includes("?launch=voice&source=direct_route"));

  const swSource = await readFile(new URL("sw.js", frontendDir), "utf8");
  assert.ok(swSource.includes('url.pathname.startsWith("/api/")'));
  assert.ok(swSource.includes('url.pathname.startsWith("/health")'));
  assert.ok(swSource.includes('request.headers?.has?.("Authorization")'));
  assert.ok(swSource.includes('request.method !== "GET"'));
});

test("F1–F4 integrated DOM: setupAssistant wires shortcut launch, streaming SSE, guidance button, offline banner, and camera denial recovery", async () => {
  const vm = await import("node:vm");
  const html = await readFile(new URL("index.html", frontendDir), "utf8");
  const appSource = await readFile(new URL("app.js", frontendDir), "utf8");
  const cameraSource = await readFile(new URL("camera.js", frontendDir), "utf8");
  const settle = async (turns = 10) => {
    for (let i = 0; i < turns; i++) await new Promise(resolve => setImmediate(resolve));
  };

  let focusedId = null;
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
    focus() { focusedId = this.id; }
    showModal() { this.open = true; }
    close() { this.open = false; this.dispatchEvent(new Event("close")); }
    click() { this.dispatchEvent(new Event("click")); }
  }

  const nodes = new Map();
  const makeNode = id => {
    const el = new El();
    el.id = id;
    nodes.set(`#${id}`, el);
    return el;
  };
  for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
    const el = makeNode(m[1]);
    if (m[1].includes("hidden") || html.includes(`id="${m[1]}"`) && new RegExp(`id="${m[1]}"[^>]*\\bhidden\\b`).test(html)) {
      el.hidden = true;
    }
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
  nodes.get("#camera-video").readyState = 4;
  nodes.get("#camera-video").videoWidth = 640;
  nodes.get("#camera-video").videoHeight = 480;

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
        getImageData: () => ({ width: 48, height: 36, data: new Uint8ClampedArray(48 * 36 * 4).fill(140) })
      });
      el.toBlob = cb => cb(makeJpegBlob());
    }
    return el;
  };

  const requests = [];
  const spoken = [];
  const swRegistrations = [];
  let online = true;
  let backendUp = true;

  const fetchImpl = async (url, init = {}) => {
    requests.push(new URL(url).pathname);
    if (!backendUp) throw new TypeError("Network offline");
    if (url.endsWith("/health/ready")) {
      return Response.json({ status: "ready", ready: true, warmup_status: "ready", agent_enabled: true, version: "0.1.0" });
    }
    if (url.endsWith("/api/v1/agent/capabilities")) {
      return Response.json({
        enabled: true,
        languages: ["en", "hi", "ta"],
        ocr_languages_available: ["en", "hi", "ta"],
        vlm_enabled: true,
        vlm_model: "qwen2.5vl:3b",
        currency: false,
        max_upload_bytes: 10 * 1024 * 1024
      });
    }
    if (url.endsWith("/api/v1/companion/stt/status")) {
      return Response.json({ available: false, provider: null, is_offline_capable: false, fallback: "browser_web_speech" });
    }
    if (url.endsWith("/api/v1/agent/sessions")) return fakeSessionResponse();
    if (url.endsWith("/api/v1/companion/guidance")) {
      return Response.json({
        status: "completed",
        language: "hi",
        task: "general",
        mirrored: false,
        guidance: {
          capture_ready: true,
          quality_score: 0.91,
          spoken_guidance: "कैमरा बिल्कुल सही स्थिति में है।",
          recommended_haptic: "ready"
        }
      });
    }
    if (url.endsWith("/api/v1/companion/analyze/stream")) {
      return makeSseResponse([
        ["status", { stage: "ready", model_used: "qwen2.5vl:3b" }],
        ["sentence", { index: 0, text: "यह एक पानी की बोतल है।", language: "hi" }],
        ["final", {
          schema_version: "1",
          request_id: init.body.get("request_id"),
          session_id: SESSION_ID,
          revision: 1,
          image_revision: 1,
          status: "completed",
          language: "hi",
          model_used: "qwen2.5vl:3b",
          response_text: "यह एक पानी की बोतल है।",
          speech_segments: [{ kind: "observation", language: "hi", text: "यह एक पानी की बोतल है।" }],
          observations: [],
          warnings: [],
          clarification: null,
          recapture: null,
          earlier_photo: false,
          replayed: false,
          processing_time_ms: 88.0
        }]
      ]);
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const nav = {
    get onLine() { return online; },
    userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/126.0 Mobile",
    vibrate: () => true,
    mediaDevices: {
      getUserMedia: async () => { throw new DOMException("Denied", "NotAllowedError"); }
    },
    serviceWorker: {
      register: async (script, opts) => { swRegistrations.push({ script, opts }); return {}; }
    }
  };

  const speechSynthesis = {
    speaking: false,
    pending: false,
    getVoices: () => [{ name: "Hindi IN", lang: "hi-IN" }, { name: "English IN", lang: "en-IN" }],
    cancel() {},
    speak(u) { spoken.push({ text: u.text, lang: u.lang }); u.onstart?.(); u.onend?.(); },
    addEventListener() {}
  };

  const context = vm.createContext({
    document: doc,
    navigator: nav,
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    speechSynthesis,
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
    fetch: fetchImpl,
    URL: Object.assign(URL, { createObjectURL: () => "blob:mock", revokeObjectURL() {} }),
    URLSearchParams, Blob, File, FormData, Response, Request, ReadableStream, TextEncoder, TextDecoder,
    AbortController, AbortSignal, CustomEvent, Event, DOMException, Intl, crypto: globalThis.crypto,
    setTimeout, clearTimeout, console, isSecureContext: true,
    location: { protocol: "https:", hostname: "vision.example.test", origin: "https://vision.example.test", search: "?launch=voice&lang=hi&source=siri" }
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
  await settle(16);

  // 1. Shortcut launch (?launch=voice&lang=hi&source=siri) sets banner, focus, Hindi language, and registers SW.
  assert.equal(focusedId, "assist-toggle");
  assert.equal(nodes.get("#companion-shortcut-banner").hidden, false);
  assert.match(nodes.get("#companion-shortcut-text").textContent, /Siri Shortcut/);
  assert.equal(nodes.get("#speech-output").value, "hi-IN");
  assert.equal(swRegistrations.length, 1);
  assert.equal(swRegistrations[0].script, "./sw.js");
  assert.ok(requests.includes("/api/v1/companion/stt/status"));

  // 2. Camera denial announces localized Hindi recovery and moves focus to #assist-upload.
  nodes.get("#camera-start").click();
  await settle(12);
  assert.equal(focusedId, "assist-upload");
  assert.ok(spoken.some(s => s.text.includes("कैमरा अनुमति नहीं मिली")));

  // 3. Upload a photo, run Check Framing (#assist-guidance), and ask via streaming SSE (#assistant-send-photo).
  const photo = makeJpegBlob();
  context.loadUploadedPhoto(photo);
  await settle(6);

  nodes.get("#assist-guidance").click();
  await settle(12);
  assert.ok(requests.includes("/api/v1/companion/guidance"));
  assert.ok(spoken.some(s => s.text.includes("कैमरा बिल्कुल सही स्थिति में है")));

  nodes.get("#assistant-query").value = "यह क्या है";
  nodes.get("#assistant-send-photo").click();
  await settle(16);
  assert.ok(requests.includes("/api/v1/companion/analyze/stream"));
  assert.ok(spoken.some(s => s.text.includes("पानी की बोतल")));

  // 4. Offline transition surfaces honest offline banner.
  online = false;
  backendUp = false;
  doc.dispatchEvent(new Event("offline"));
  nodes.get("#backend-check").click();
  await settle(12);
  assert.equal(nodes.get("#companion-connectivity-banner").hidden, false);
  assert.match(nodes.get("#companion-connectivity-text").textContent, /offline/i);
});
