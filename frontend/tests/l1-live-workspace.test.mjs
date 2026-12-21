import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";
import {
  clearOverlayCanvas,
  projectBoxToCanvas,
  renderEvidenceOverlay
} from "../camera-overlay.mjs";

const frontend = new URL("../", import.meta.url);
const html = await readFile(new URL("index.html", frontend), "utf8");
const css = await readFile(new URL("styles.css", frontend), "utf8");
const appSource = await readFile(new URL("app.js", frontend), "utf8");
const cameraSource = await readFile(new URL("camera.js", frontend), "utf8");

const settle = async (turns = 8) => {
  for (let i = 0; i < turns; i++) await new Promise(resolve => setImmediate(resolve));
};

test("projectBoxToCanvas scales accurately and inverts X-axis for mirrored front-facing webcam", () => {
  const imageSize = { width: 640, height: 480 };
  const canvasSize = { width: 320, height: 240 };
  const box = { x_min: 100, y_min: 60, x_max: 260, y_max: 220 };

  const normal = projectBoxToCanvas(box, imageSize, canvasSize, { mirrored: false });
  assert.deepEqual(normal, { x: 50, y: 30, width: 80, height: 80 });

  // Mirrored webcam: x_min=100..260 (scaled 50..130) flips to 320-130 = 190..270.
  const mirrored = projectBoxToCanvas(box, imageSize, canvasSize, { mirrored: true });
  assert.deepEqual(mirrored, { x: 190, y: 30, width: 80, height: 80 });

  assert.equal(projectBoxToCanvas(null, imageSize, canvasSize), null);
  assert.equal(projectBoxToCanvas(box, null, canvasSize), null);
});

test("renderEvidenceOverlay draws only model-generated detections, hand regions, and focus region", () => {
  const ops = [];
  const ctx = {
    clearRect: (...a) => ops.push(["clearRect", ...a]),
    save: () => ops.push(["save"]),
    restore: () => ops.push(["restore"]),
    setLineDash: d => ops.push(["setLineDash", d]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    fillText: (text, x, y) => ops.push(["fillText", text, x, y]),
    measureText: text => ({ width: text.length * 7 })
  };
  const canvas = { width: 640, height: 480, clientWidth: 640, clientHeight: 480, getContext: () => ctx };

  // Without imageSize, draws nothing (never fabricates overlays).
  assert.equal(renderEvidenceOverlay(canvas, { objects: [{ label: "bottle", confidence: 0.9 }] }), 0);

  const count = renderEvidenceOverlay(canvas, {
    imageSize: { width: 640, height: 480 },
    handRegions: [{ x_min: 180, y_min: 200, x_max: 320, y_max: 380 }],
    focusRegion: { x_min: 160, y_min: 120, x_max: 340, y_max: 380 },
    objects: [
      { label: "cell phone", confidence: 0.87, bounding_box: { x_min: 200, y_min: 150, x_max: 300, y_max: 310 } }
    ],
    mirrored: true
  });

  assert.equal(count, 3);
  const labels = ops.filter(op => op[0] === "fillText").map(op => op[1]);
  assert.ok(labels.includes("Analysis Region"));
  assert.ok(labels.includes("cell phone 87%"));

  clearOverlayCanvas(canvas);
  assert.equal(ops.at(-1)[0], "clearRect");
});

test("L1.7 Live Camera Workspace exposes responsive two-column layout, transcript, history, and capture transparency", () => {
  assert.ok(html.includes('id="workspace-grid"'));
  assert.ok(html.includes('id="companion-home"'));
  assert.ok(html.includes('id="live-workspace"'));
  assert.ok(html.includes('id="workspace-video"'));
  assert.ok(html.includes('id="workspace-overlay"'));
  assert.ok(html.includes('id="workspace-camera-badge"'));
  assert.ok(html.includes('id="workspace-collapse-btn"'));
  assert.ok(html.includes('id="workspace-last-frame"'));
  assert.ok(html.includes('id="workspace-timestamp"'));
  assert.ok(html.includes('id="workspace-model-used"'));
  assert.ok(html.includes('id="workspace-region-mode"'));
  assert.ok(html.includes('id="workspace-detections-list"'));
  assert.ok(html.includes('id="companion-transcript-box"'));
  assert.ok(html.includes('id="companion-history-details"'));

  // Right workspace is outside collapsed manual-tools-disclosure so camera is visible when assistance starts.
  const disclosureStart = html.indexOf('<details class="manual-tools-disclosure"');
  const workspaceStart = html.indexOf('id="live-workspace"');
  assert.ok(workspaceStart > 0 && workspaceStart < disclosureStart);

  // Responsive two-column desktop CSS + mirrored webcam video class.
  assert.ok(css.includes(".workspace-grid"));
  assert.ok(css.includes("@media (min-width: 880px)"));
  assert.ok(css.includes('.workspace-video[data-mirrored="true"]'));
});

test("L1.2/L1.8/L1.9: 'What is visible in my hand?' captures fresh frame, updates workspace evidence, speaks reply, and retries mic after speech cancel", async () => {
  class Element extends EventTarget {
    attributes = new Map();
    children = [];
    dataset = {};
    textContent = "";
    value = "";
    hidden = false;
    checked = false;
    clientWidth = 640;
    clientHeight = 480;
    width = 640;
    height = 480;
    setAttribute(n, v) { this.attributes.set(n, String(v)); }
    getAttribute(n) { return this.attributes.get(n); }
    removeAttribute(n) { this.attributes.delete(n); }
    append(...c) { this.children.push(...c); }
    replaceChildren(...c) { this.children = c; }
    before() {}
    after() {}
    contains(el) { return this === el || this.children.includes(el); }
    focus() {}
    showModal() { this.open = true; }
    close() { this.open = false; }
    click() { this.dispatchEvent(new Event("click")); }
    getContext() {
      return {
        clearRect() {}, save() {}, restore() {}, setLineDash() {},
        strokeRect() {}, fillRect() {}, fillText() {}, drawImage() {},
        measureText: t => ({ width: t.length * 7 })
      };
    }
  }

  const nodes = new Map();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) nodes.set(`#${id}`, new Element());
  const node = sel => nodes.get(sel);
  const features = [...html.matchAll(/data-feature="([^"]+)" aria-pressed="([^"]+)".*?<\/span><span>([^<]+)/g)]
    .map(([, feature, pressed, label]) => {
      const b = new Element();
      b.dataset.feature = feature;
      b.setAttribute("aria-pressed", pressed);
      b.append(new Element(), Object.assign(new Element(), { textContent: label }));
      nodes.set(`[data-feature="${feature}"]`, b);
      return b;
    });
  for (const sel of ["#text-size", "#speech-language", "#hinglish-locale", "#speech-rate",
    "#speech-output", "#ocr-profile", "#hands-timeout", "#tutorial-language", "#command-category", "#command-language", "#interface-mode", "#theme"]) {
    const options = [...html.split(`id="${sel.slice(1)}"`)[1].split("</select>")[0].matchAll(/option value="([^"]*)"([^>]*)>/g)];
    node(sel).options = options.map(([, value]) => ({ value }));
    node(sel).value = (options.find(([, , attrs]) => attrs.includes("selected")) ?? options[0])[1];
  }
  nodes.set("#result-feature strong", Object.assign(new Element(), { textContent: "Object Detection" }));
  node("#speech-automatic").lastElementChild = new Element();
  node("#speech-automatic").setAttribute("aria-pressed", "false");

  const document = Object.assign(new EventTarget(), {
    documentElement: new Element(),
    activeElement: null,
    hidden: false,
    querySelector: sel => sel === '[data-feature][aria-pressed="true"]'
      ? features.find(b => b.getAttribute("aria-pressed") === "true") : node(sel),
    querySelectorAll: sel => sel === "[data-feature]" ? features : [],
    createElement(tag) {
      if (tag !== "canvas") return new Element();
      return {
        width: 64,
        height: 48,
        getContext: () => ({
          drawImage() {},
          getImageData(x, y, w, h) {
            const data = new Uint8ClampedArray(w * h * 4);
            for (let py = 0; py < h; py++) {
              for (let px = 0; px < w; px++) {
                const v = (((px % 4) < 2) ^ ((py % 4) < 2)) ? 185 : 75;
                const i = (py * w + px) * 4;
                data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
              }
            }
            return { data, width: w, height: h };
          }
        }),
        toBlob: (cb, type) => cb(new Blob(["fresh-jpeg"], { type }))
      };
    }
  });

  const video = node("#camera-video");
  video.readyState = 4;
  video.videoWidth = 640;
  video.videoHeight = 480;
  video.currentTime = 1;
  video.play = async () => {};
  const wsVideo = node("#workspace-video");
  wsVideo.play = async () => {};

  const recognitions = [];
  class FakeRecognition {
    constructor() { recognitions.push(this); }
    start() { this.onstart?.(); }
    stop() { this.onend?.(); }
    abort() { this.onend?.(); }
  }

  const spoken = [];
  class FakeUtterance { constructor(text) { this.text = text; } }
  let delayedCancelOnce = false;
  const speechSynthesis = Object.assign(new EventTarget(), {
    speaking: false,
    pending: false,
    paused: false,
    getVoices: () => [{ lang: "en-IN", name: "Voice en-IN" }],
    speak(u) {
      spoken.push({ text: u.text, lang: u.lang });
      u.onstart?.();
      u.onend?.();
    },
    cancel() {
      if (delayedCancelOnce) {
        delayedCancelOnce = false;
        setTimeout(() => { this.speaking = false; }, 15);
      } else {
        this.speaking = false;
      }
    }
  });

  const track = Object.assign(new EventTarget(), {
    readyState: "live",
    getSettings: () => ({ facingMode: "user", deviceId: "front-macbook" }),
    stop() { this.readyState = "ended"; }
  });
  const stream = { getVideoTracks: () => [track], getTracks: () => [track] };
  const navigator = {
    mediaDevices: {
      getUserMedia: async () => stream,
      enumerateDevices: async () => []
    }
  };

  const requests = [];
  const fetchImpl = async (url, options = {}) => {
    requests.push({ url, method: options.method ?? "GET" });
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
        session_id: "S".repeat(43),
        token: "T".repeat(43),
        revision: 0,
        idle_seconds: 900,
        lifetime_seconds: 3600,
        evidence_seconds: 120,
        retry_seconds: 30
      }, { status: 201 });
    }
    if (url.endsWith("/api/v1/agent/analyze")) {
      const reqId = options.body?.get?.("request_id") ?? "550e8400-e29b-41d4-a716-446655440011";
      return Response.json({
        schema_version: "1",
        request_id: reqId,
        session_id: "S".repeat(43),
        revision: 1,
        image_revision: 1,
        status: "completed",
        language: "en",
        response_text: "I can see you, but I cannot confidently identify the object in your hand. Please bring it slightly closer to the camera.",
        speech_segments: [{
          kind: "observation",
          language: "en",
          text: "I can see you, but I cannot confidently identify the object in your hand. Please bring it slightly closer to the camera."
        }],
        observations: [{
          tool: "detect_objects",
          status: "completed",
          confidence: 0.78,
          objects: [{ label: "person", confidence: 0.78, bounding_box: { x_min: 10, y_min: 10, x_max: 600, y_max: 470 } }],
          image_size: { width: 640, height: 480 },
          warnings: []
        }],
        image_size: { width: 640, height: 480 },
        focus_region: { x_min: 200, y_min: 160, x_max: 420, y_max: 390 },
        hand_regions: [{ x_min: 220, y_min: 240, x_max: 380, y_max: 390 }],
        model_used: "yolo11n + opencv-hand-localization",
        query_category: "held_object",
        warnings: [],
        clarification: null,
        recapture: null,
        earlier_photo: false,
        replayed: false,
        processing_time_ms: 42.1
      });
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const storageMap = new Map();
  const context = vm.createContext({
    document, navigator,
    localStorage: {
      getItem: k => storageMap.get(k) ?? null,
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: k => storageMap.delete(k)
    },
    SpeechRecognition: FakeRecognition,
    speechSynthesis,
    SpeechSynthesisUtterance: FakeUtterance,
    fetch: fetchImpl,
    URL: Object.assign(URL, { createObjectURL: () => "blob:mock-frame", revokeObjectURL() {} }),
    URLSearchParams, Blob, File, FormData, Response, Request, AbortController, AbortSignal,
    CustomEvent, Event, DOMException, Intl, crypto: globalThis.crypto,
    setTimeout, clearTimeout, console, isSecureContext: true,
    location: { origin: "http://127.0.0.1:5500", search: "" }
  });
  context.window = context;
  context.globalThis = context;
  context.addEventListener = (...a) => document.addEventListener(...a);

  vm.runInContext(appSource, context, { filename: "app.js" });
  vm.runInContext(cameraSource, context, { filename: "camera.js" });

  const moduleCache = new Map();
  async function loadModule(spec, ref) {
    const resolved = new URL(spec, ref ?? frontend).href;
    if (moduleCache.has(resolved)) return moduleCache.get(resolved);
    const src = await readFile(new URL(resolved), "utf8");
    const mod = new vm.SourceTextModule(src, { context, identifier: resolved });
    moduleCache.set(resolved, mod);
    await mod.link((s, r) => loadModule(s, r.identifier));
    await mod.evaluate();
    return mod;
  }
  await loadModule("./voice.js");
  await loadModule("./assistant.mjs");
  await settle();

  // Start camera so live camera stream is active (front-facing MacBook webcam).
  node("#camera-start").click();
  await settle();

  // Simulate macOS Chrome quirk where speechSynthesis.speaking stays true for 1 tick after cancel()!
  speechSynthesis.speaking = true;
  delayedCancelOnce = true;
  node("#microphone").click();
  await new Promise(resolve => setTimeout(resolve, 140));
  const rec = recognitions.at(-1);
  assert.ok(rec, "voice.js should retry starting recognition once speech synthesis finishes cancelling");

  // Deliver the exact failing physical test question!
  rec.onresult({
    resultIndex: 0,
    results: [Object.assign([{ transcript: "What is visible in my hand?" }], { isFinal: true })]
  });
  await new Promise(resolve => setTimeout(resolve, 350));
  await settle(16);

  // Verify fresh analyze call was made, transcript shown, workspace evidence populated, and reply spoken!
  assert.ok(
    requests.some(r => r.url.endsWith("/api/v1/agent/analyze")),
    `Expected /api/v1/agent/analyze. requests=${JSON.stringify(requests)}, caption=${node("#companion-caption").textContent}, voiceStatus=${node("#voice-status").textContent}, transcript=${node("#companion-transcript-text").textContent}, spoken=${JSON.stringify(spoken)}`
  );
  assert.equal(node("#companion-transcript-text").textContent, "What is visible in my hand?");
  assert.equal(node("#workspace-model-used").textContent, "yolo11n + opencv-hand-localization");
  assert.equal(node("#workspace-region-mode").textContent, "Hand-aware focus region");
  assert.equal(node("#workspace-last-frame").hidden, false);
  assert.ok(node("#companion-caption-text").textContent.includes("cannot confidently identify the object in your hand"));
  assert.ok(node("#workspace-detections-list").children.some(li => li.textContent.includes("person")));
  assert.ok(spoken.some(s => s.text.includes("cannot confidently identify the object in your hand")));
});

test("L2: Local VLM capability indicator renders cleanly and never fabricates boxes when VLM answers without YOLO boxes", () => {
  const ops = [];
  const ctx = {
    clearRect: (...a) => ops.push(["clearRect", ...a]),
    save: () => ops.push(["save"]),
    restore: () => ops.push(["restore"]),
    setLineDash: () => {},
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillRect: () => {},
    fillText: () => {},
    measureText: t => ({ width: t.length * 7 })
  };
  const canvas = { width: 640, height: 480, clientWidth: 640, clientHeight: 480, getContext: () => ctx };
  // When VLM answers without YOLO bounding boxes or focus region, zero boxes are fabricated!
  const drawn = renderEvidenceOverlay(canvas, {
    imageSize: { width: 640, height: 480 },
    objects: [],
    focusRegion: null,
    handRegions: []
  });
  assert.equal(drawn, 0);
  assert.equal(ops.filter(o => o[0] === "strokeRect").length, 0);
});
