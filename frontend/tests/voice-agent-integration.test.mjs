import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

const frontend = new URL("../", import.meta.url);
const html = await readFile(new URL("index.html", frontend), "utf8");
const appSource = await readFile(new URL("app.js", frontend), "utf8");
const cameraSource = await readFile(new URL("camera.js", frontend), "utf8");
const settle = async (turns = 6) => {
  for (let i = 0; i < turns; i++) await new Promise(resolve => setImmediate(resolve));
};
const finalResult = transcript => ({
  resultIndex: 0,
  results: [Object.assign([{ transcript }], { isFinal: true })]
});

const SESSION_ID = "S".repeat(43);
const SESSION_TOKEN = "T".repeat(43);

class Element extends EventTarget {
  attributes = new Map();
  children = [];
  dataset = {};
  textContent = "";
  value = "";
  hidden = false;
  checked = false;
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  before(element) { this.previousPanel = element; }
  after(element) { this.nextPanel = element; }
  contains(element) { return this === element || this.children.includes(element); }
  focus() {}
  showModal() { this.open = true; }
  close() {
    this.open = false;
    this.dispatchEvent(new Event("close"));
  }
  click() { this.dispatchEvent(new Event("click")); }
}

function mediaStream(facingMode = "environment", deviceId = "rear") {
  const track = Object.assign(new EventTarget(), {
    readyState: "live",
    getSettings: () => ({ facingMode, deviceId }),
    stop() { this.readyState = "ended"; }
  });
  return { track, getVideoTracks: () => [track], getTracks: () => [track] };
}

async function integratedDashboard({
  fetchImpl,
  getUserMediaImpl,
  voices = ["en-IN", "hi-IN", "ta-IN"]
} = {}) {
  const nodes = new Map();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) {
    nodes.set(`#${id}`, new Element());
  }
  const node = selector => nodes.get(selector);
  const features = [...html.matchAll(/data-feature="([^"]+)" aria-pressed="([^"]+)".*?<\/span><span>([^<]+)/g)]
    .map(([, feature, pressed, label]) => {
      const button = new Element();
      button.dataset.feature = feature;
      button.setAttribute("aria-pressed", pressed);
      button.append(new Element(), Object.assign(new Element(), { textContent: label }));
      nodes.set(`[data-feature="${feature}"]`, button);
      return button;
    });
  for (const selector of ["#text-size", "#speech-language", "#hinglish-locale", "#speech-rate",
    "#speech-output", "#ocr-profile", "#hands-timeout", "#tutorial-language", "#command-category", "#command-language", "#interface-mode", "#theme"]) {
    const options = [...html.split(`id="${selector.slice(1)}"`)[1].split("</select>")[0].matchAll(/option value="([^"]*)"([^>]*)>/g)];
    node(selector).options = options.map(([, value]) => ({ value }));
    node(selector).value = (options.find(([, , attrs]) => attrs.includes("selected")) ?? options[0])[1];
  }
  nodes.set("#result-feature strong", Object.assign(new Element(), { textContent: "Object Detection" }));
  Object.defineProperty(node("#result-feature"), "textContent", {
    get: () => node("#result-feature strong").textContent
  });
  node("#speech-automatic").lastElementChild = new Element();
  node("#speech-automatic").setAttribute("aria-pressed", "false");

  const document = Object.assign(new EventTarget(), {
    documentElement: new Element(),
    activeElement: null,
    hidden: false,
    querySelector: selector => selector === '[data-feature][aria-pressed="true"]'
      ? features.find(button => button.getAttribute("aria-pressed") === "true") : node(selector),
    querySelectorAll: selector => selector === "[data-feature]" ? features : [],
    createElement(tag) {
      if (tag !== "canvas") return new Element();
      return {
        getContext: () => ({ drawImage() {} }),
        toBlob(callback, type) {
          callback(new Blob(["real-jpeg-frame"], { type }));
        }
      };
    }
  });

  const video = node("#camera-video");
  video.readyState = 4;
  video.videoWidth = 640;
  video.videoHeight = 480;
  video.currentTime = 1;
  video.play = async () => {};

  const recognitions = [];
  class FakeRecognition {
    constructor() { recognitions.push(this); }
    start() { this.onstart?.(); }
    stop() { this.onend?.(); }
    abort() { this.onend?.(); }
  }

  const spoken = [];
  class FakeUtterance {
    constructor(text) { this.text = text; }
  }
  const speechSynthesis = Object.assign(new EventTarget(), {
    speaking: false,
    pending: false,
    paused: false,
    getVoices: () => voices.map(lang => ({ lang, name: `Voice ${lang}` })),
    speak(utterance) {
      spoken.push({ text: utterance.text, lang: utterance.lang, rate: utterance.rate });
      utterance.onstart?.();
      utterance.onend?.();
    },
    cancel() { this.speaking = false; }
  });

  let mediaCalls = 0;
  const navigator = {
    mediaDevices: {
      getUserMedia: async constraints => {
        mediaCalls += 1;
        if (getUserMediaImpl) return getUserMediaImpl(constraints);
        return mediaStream();
      },
      enumerateDevices: async () => []
    }
  };

  const storageMap = new Map();
  const localStorage = {
    getItem: key => storageMap.get(key) ?? null,
    setItem: (key, value) => storageMap.set(key, String(value)),
    removeItem: key => storageMap.delete(key)
  };

  const requests = [];
  const trackedFetch = async (url, options = {}) => {
    requests.push({ url, method: options.method ?? "GET", headers: options.headers, body: options.body });
    return fetchImpl(url, options);
  };

  const context = vm.createContext({
    document,
    navigator,
    localStorage,
    SpeechRecognition: FakeRecognition,
    speechSynthesis,
    SpeechSynthesisUtterance: FakeUtterance,
    fetch: trackedFetch,
    URL,
    URLSearchParams,
    Blob,
    File,
    FormData,
    Response,
    Request,
    AbortController,
    AbortSignal,
    CustomEvent,
    Event,
    DOMException,
    Intl,
    crypto: globalThis.crypto,
    setTimeout,
    clearTimeout,
    console,
    isSecureContext: true,
    location: { origin: "http://127.0.0.1:5500", search: "" }
  });
  context.window = context;
  context.globalThis = context;
  context.addEventListener = (...args) => document.addEventListener(...args);
  context.URL = Object.assign(URL, {
    createObjectURL: () => "blob:mock-frame",
    revokeObjectURL() {}
  });

  vm.runInContext(appSource, context, { filename: "app.js" });
  vm.runInContext(cameraSource, context, { filename: "camera.js" });

  const moduleCache = new Map();
  async function loadModule(specifier, referencing) {
    const resolved = new URL(specifier, referencing ?? frontend).href;
    if (moduleCache.has(resolved)) return moduleCache.get(resolved);
    const source = await readFile(new URL(resolved), "utf8");
    const mod = new vm.SourceTextModule(source, { context, identifier: resolved });
    moduleCache.set(resolved, mod);
    await mod.link((spec, ref) => loadModule(spec, ref.identifier));
    await mod.evaluate();
    return mod;
  }

  await loadModule("./voice.js");
  await loadModule("./assistant.mjs");
  await settle();

  return {
    node,
    spoken,
    requests,
    get mediaCalls() { return mediaCalls; },
    async capturePhoto() {
      node("#camera-start").click();
      await settle();
      node("#camera-capture").click();
      await settle();
    },
    async speakCommand(transcript) {
      node("#microphone").click();
      const rec = recognitions.at(-1);
      assert.ok(rec, "Expected speech recognition session to start");
      rec.onresult(finalResult(transcript));
      await settle(12);
    }
  };
}

function agentResult({
  requestId = "550e8400-e29b-41d4-a716-446655440000",
  revision = 1,
  status = "completed",
  language = "hi",
  responseText = "फोटो में एक बोतल दिख रही है।",
  speechSegments = [{ kind: "observation", language: "hi", text: "फोटो में एक बोतल दिख रही है।" }]
} = {}) {
  return Response.json({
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
    replayed: false,
    processing_time_ms: 18.2
  });
}

function defaultHealthAndCaps(url) {
  if (url.endsWith("/health/ready")) {
    return Response.json({ status: "ready", ready: true, warmup_status: "ready", agent_enabled: true, version: "0.1.0" });
  }
  if (url.endsWith("/api/v1/agent/capabilities")) {
    return Response.json({
      enabled: true, languages: ["en", "hi", "ta"], ocr_languages_available: ["en", "hi", "ta"],
      detection_weights_available: true, ocr_reader_loaded: true, detector_loaded: true,
      detector_warmed: true, expiry_configured: true, currency: false, cloud_planning: false,
      max_upload_bytes: 10 * 1024 * 1024
    });
  }
  if (url.endsWith("/api/v1/agent/sessions")) {
    return Response.json({
      session_id: SESSION_ID, token: SESSION_TOKEN, revision: 0,
      idle_seconds: 900, lifetime_seconds: 3600, evidence_seconds: 120, retry_seconds: 30
    }, { status: 201 });
  }
  return null;
}

test("voice transcript 'yah picture Mein Kya Hai' with captured photo routes to AI agent and speaks Hindi reply", async () => {
  let analyzeForm = null;
  const h = await integratedDashboard({
    fetchImpl(url, options) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      if (url.endsWith("/api/v1/agent/analyze")) {
        analyzeForm = options.body;
        return agentResult({
          requestId: analyzeForm.get("request_id"),
          revision: 1,
          language: "hi",
          responseText: "तस्वीर में बीच में एक बोतल दिखाई दे रही है।",
          speechSegments: [{ kind: "observation", language: "hi", text: "तस्वीर में बीच में एक बोतल दिखाई दे रही है।" }]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.capturePhoto();
  await h.speakCommand("yah picture Mein Kya Hai");

  assert.ok(analyzeForm, "Expected natural-language transcript to be forwarded to /api/v1/agent/analyze");
  assert.equal(analyzeForm.get("query"), "yah picture Mein Kya Hai");
  assert.equal(analyzeForm.get("mode"), "auto");
  // When speech output is set to "follow", explicit language is omitted so backend infers Hinglish -> Hindi.
  assert.equal(analyzeForm.get("language"), null);
  assert.ok(analyzeForm.get("image") instanceof Blob);
  assert.doesNotMatch(h.node("#voice-status").textContent, /Command not recognized/);
  assert.equal(h.node("#assistant-session-badge").textContent, "Session active (rev 1)");
  assert.ok(h.spoken.some(u => u.text.includes("बोतल") && u.lang === "hi-IN"));

  // Repeat Result replays the latest voice-forwarded assistant answer.
  const beforeRepeat = h.spoken.length;
  h.node("#speech-repeat").click();
  await settle();
  assert.equal(h.spoken.length, beforeRepeat + 1);
  assert.match(h.spoken.at(-1).text, /बोतल/);
});

test("known local commands stay deterministic without calling the AI agent backend", async () => {
  const h = await integratedDashboard({
    fetchImpl(url) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      throw new Error(`Local command should not hit network: ${url}`);
    }
  });

  const before = h.requests.length;
  await h.speakCommand("Open settings");
  assert.equal(h.node("#settings-dialog").open, true);
  await h.speakCommand("Close settings");
  assert.equal(h.node("#settings-dialog").open, false);
  await h.speakCommand("Increase text size");
  assert.equal(h.node("#text-size").value, "large");
  assert.equal(h.requests.length, before);
});

test("follow-up natural-language query on the same analyzed photo reuses session evidence via /followup", async () => {
  const endpoints = [];
  const h = await integratedDashboard({
    fetchImpl(url, options) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      endpoints.push(new URL(url).pathname);
      if (url.endsWith("/api/v1/agent/analyze")) {
        return agentResult({
          requestId: options.body.get("request_id"),
          revision: 1,
          language: "hi",
          responseText: "पैकेट पर EXP 31 DEC 2030 लिखा है।",
          speechSegments: [
            { kind: "observation", language: "hi", text: "पैकेट पर लिखा टेक्स्ट:" },
            { kind: "source", language: null, text: "EXP 31 DEC 2030" }
          ]
        });
      }
      if (url.endsWith("/api/v1/agent/followup")) {
        const body = JSON.parse(options.body);
        assert.equal(body.query, "ye packet expire toh nahi hua");
        return agentResult({
          requestId: body.request_id,
          revision: 2,
          language: "hi",
          responseText: "यह पैकेट अभी एक्सपायर नहीं हुआ है।",
          speechSegments: [{ kind: "observation", language: "hi", text: "यह पैकेट अभी एक्सपायर नहीं हुआ है।" }]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.capturePhoto();
  await h.speakCommand("इस पैकेट पर क्या लिखा है");
  await h.speakCommand("ye packet expire toh nahi hua");

  assert.deepEqual(endpoints, ["/api/v1/agent/analyze", "/api/v1/agent/followup"]);
  assert.equal(h.node("#assistant-session-badge").textContent, "Session active (rev 2)");
  assert.ok(h.spoken.some(u => u.text.includes("एक्सपायर नहीं हुआ")));
});

test("natural-language Tamil visual query without a photo triggers accessible camera capture then analyzes", async () => {
  const endpoints = [];
  const h = await integratedDashboard({
    fetchImpl(url, options) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      endpoints.push(new URL(url).pathname);
      if (url.endsWith("/api/v1/agent/followup")) {
        const body = JSON.parse(options.body);
        return agentResult({
          requestId: body.request_id,
          revision: 1,
          status: "image_required",
          language: "ta",
          responseText: "தயவுசெய்து ஒரு படம் எடுக்கவும்.",
          speechSegments: [{ kind: "guidance", language: "ta", text: "தயவுசெய்து ஒரு படம் எடுக்கவும்." }]
        });
      }
      if (url.endsWith("/api/v1/agent/analyze")) {
        assert.equal(options.body.get("query"), "இந்த படத்தில் என்ன இருக்கிறது");
        return agentResult({
          requestId: options.body.get("request_id"),
          revision: 2,
          status: "completed",
          language: "ta",
          responseText: "படத்தில் ஒரு நாற்காலி உள்ளது.",
          speechSegments: [{ kind: "observation", language: "ta", text: "படத்தில் ஒரு நாற்காலி உள்ளது." }]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.speakCommand("இந்த படத்தில் என்ன இருக்கிறது");

  assert.equal(h.mediaCalls, 1);
  assert.deepEqual(endpoints, ["/api/v1/agent/followup", "/api/v1/agent/analyze"]);
  assert.ok(h.spoken.some(u => u.text.includes("நாற்காலி") && u.lang === "ta-IN"));
});

test("camera denial during natural-language capture announces accessible recovery and upload fallback", async () => {
  const h = await integratedDashboard({
    getUserMediaImpl: async () => {
      throw new DOMException("Permission denied", "NotAllowedError");
    },
    fetchImpl(url, options) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      if (url.endsWith("/api/v1/agent/followup")) {
        const body = JSON.parse(options.body);
        return agentResult({
          requestId: body.request_id,
          revision: 1,
          status: "image_required",
          language: "en",
          responseText: "Please take a photo first.",
          speechSegments: [{ kind: "guidance", language: "en", text: "Please take a photo first." }]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.speakCommand("describe this image");

  assert.equal(h.mediaCalls, 1);
  assert.match(h.node("#voice-status").textContent, /Upload Photo/i);
  assert.ok(h.spoken.some(u => /Upload Photo/i.test(u.text)));
});

test("disabled currency and negated requests without a photo do not open the camera", async () => {
  const h = await integratedDashboard({
    fetchImpl(url, options) {
      const base = defaultHealthAndCaps(url);
      if (base) return base;
      if (url.endsWith("/api/v1/agent/followup")) {
        const body = JSON.parse(options.body);
        const isCurrency = body.query.includes("note");
        return agentResult({
          requestId: body.request_id,
          revision: isCurrency ? 1 : 2,
          status: isCurrency ? "unsupported" : "clarification_required",
          language: isCurrency ? "hi" : "en",
          responseText: isCurrency
            ? "मुद्रा पहचान अभी उपलब्ध नहीं है।"
            : "Please clarify what you would like me to do.",
          speechSegments: [{
            kind: "guidance",
            language: isCurrency ? "hi" : "en",
            text: isCurrency ? "मुद्रा पहचान अभी उपलब्ध नहीं है।" : "Please clarify what you would like me to do."
          }]
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.speakCommand("is note ki value kya hai");
  await h.speakCommand("Don't take a photo");

  assert.equal(h.mediaCalls, 0);
  assert.ok(h.spoken.some(u => u.text.includes("मुद्रा पहचान")));
  assert.ok(h.spoken.some(u => u.text.includes("clarify")));
});

test("falls back to legacy /api/v1/analyze when AGENT_ENABLED is false", async () => {
  let legacyForm = null;
  const h = await integratedDashboard({
    fetchImpl(url, options) {
      if (url.endsWith("/health/ready")) {
        return Response.json({ status: "ready", ready: true, warmup_status: "ready", agent_enabled: false, version: "0.1.0" });
      }
      if (url.endsWith("/api/v1/agent/capabilities")) {
        return Response.json({
          enabled: false, languages: ["en", "hi", "ta"], ocr_languages_available: ["en", "hi", "ta"],
          detection_weights_available: true, ocr_reader_loaded: true, detector_loaded: true,
          detector_warmed: true, expiry_configured: true, currency: false, cloud_planning: false,
          max_upload_bytes: 10 * 1024 * 1024
        });
      }
      if (url.endsWith("/api/v1/analyze")) {
        legacyForm = options.body;
        return Response.json({
          status: "ok",
          mode: "auto",
          image: { width: 640, height: 480, format: "JPEG" },
          processed_size: { width: 640, height: 480 },
          message: "Detected bottle.",
          spoken_response: "I see a bottle in the center of the image.",
          quality: { laplacian_variance: 120, mean_brightness: 130, warnings: [] },
          service_result: {
            service_name: "detection",
            status: "ok",
            result: { objects: [{ label: "bottle", position: "center", confidence: 0.91 }] },
            confidence: 0.91,
            warnings: [],
            spoken_response: "I see a bottle in the center of the image.",
            processing_time_ms: 19.2
          },
          clarification: null,
          language: { requested: "en", detected_query: "en", response: "en", ocr_languages: null },
          routing: { intent: "scene_description", selected_service: "detection", language: "en", reason: "matched_intent", ambiguous: false, availability: "enabled" }
        });
      }
      throw new Error(`Unexpected URL: ${url}`);
    }
  });

  await h.capturePhoto();
  await h.speakCommand("what is in this picture");

  assert.ok(legacyForm, "Expected legacy /api/v1/analyze fallback when agent is disabled");
  assert.equal(legacyForm.get("query"), "what is in this picture");
  assert.equal(legacyForm.get("mode"), "auto");
  assert.ok(h.spoken.some(u => u.text.includes("bottle")));
});
