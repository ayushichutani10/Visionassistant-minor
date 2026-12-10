import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";
import { commandAliasCount, commandRegistry, interpretCommand, normalizeTranscript } from "../voice-commands.mjs";

const frontend = new URL("../", import.meta.url);
const html = await readFile(new URL("index.html", frontend), "utf8");
const appSource = await readFile(new URL("app.js", frontend), "utf8");
const cameraSource = await readFile(new URL("camera.js", frontend), "utf8");
const settle = () => new Promise(resolve => setImmediate(resolve));
const finalResult = transcript => ({
  resultIndex: 0,
  results: [Object.assign([{ transcript }], { isFinal: true })]
});

class Element extends EventTarget {
  attributes = new Map();
  children = [];
  dataset = {};
  textContent = "";
  hidden = false;
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name); }
  removeAttribute(name) { delete this[name]; }
  append(...children) { this.children.push(...children); }
  click() { this.dispatchEvent(new Event("click")); }
}

function mediaStream(facingMode = "environment", deviceId = "rear") {
  const track = Object.assign(new EventTarget(), {
    readyState: "live",
    stops: 0,
    getSettings: () => ({ facingMode, deviceId }),
    stop() {
      this.stops++;
      this.readyState = "ended";
    }
  });
  return { track, getVideoTracks: () => [track], getTracks: () => [track] };
}

async function dashboard({ recognition = true, secure = true, synthesis = true, storage = new Map() } = {}) {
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
  for (const selector of ["#text-size", "#speech-language", "#hinglish-locale", "#speech-rate"]) {
    const options = [...html.split(`id="${selector.slice(1)}"`)[1].split("</select>")[0].matchAll(/option value="([^"]+)"/g)];
    node(selector).options = options.map(([, value]) => ({ value }));
    node(selector).value = options[0][1];
  }
  nodes.set("#result-feature strong", Object.assign(new Element(), { textContent: "Object Detection" }));
  Object.defineProperty(node("#result-feature"), "textContent", {
    get: () => node("#result-feature strong").textContent
  });
  node("#result-message").textContent = "No results. Object detection processing is unavailable.";
  node("#speech-automatic").lastElementChild = new Element();
  node("#speech-automatic").setAttribute("aria-pressed", "false");

  const encodes = [];
  const document = Object.assign(new EventTarget(), {
    documentElement: new Element(),
    activeElement: null,
    querySelector: selector => selector === '[data-feature][aria-pressed="true"]'
      ? features.find(button => button.getAttribute("aria-pressed") === "true") : node(selector),
    querySelectorAll: selector => selector === "[data-feature]" ? features : [],
    createElement(tag) {
      if (tag !== "canvas") return new Element();
      return {
        getContext: () => ({ drawImage() {} }),
        toBlob(callback, type) {
          encodes.push({ callback, type, width: this.width, height: this.height });
        }
      };
    }
  });

  const spoken = [], recognizers = [], requests = [], revoked = [], timers = new Map();
  const engine = Object.assign(new EventTarget(), {
    getVoices: () => ["en-IN", "en-US", "hi-IN"].map(lang => ({ lang })),
    cancel() { this.speaking = false; },
    speak(next) { this.speaking = true; spoken.push(next); }
  });
  class Recognition {
    constructor() { recognizers.push(this); }
    start() { this.startedLocale = this.lang; }
    stop() { this.stopped = true; }
    abort() { this.aborted = true; }
  }

  const window = Object.assign(new EventTarget(), {
    isSecureContext: secure,
    webkitSpeechRecognition: recognition ? Recognition : undefined,
    speechSynthesis: synthesis ? engine : undefined,
    SpeechSynthesisUtterance: class {
      constructor(text) { this.text = text; }
    }
  });
  const stream = mediaStream();
  let openCamera = async () => stream;
  const navigator = {
    mediaDevices: {
      getUserMedia(constraints) {
        requests.push(constraints);
        return openCamera(constraints);
      },
      enumerateDevices: async () => [
        { kind: "videoinput", deviceId: "rear" }, { kind: "videoinput", deviceId: "front" }
      ]
    }
  };
  const video = Object.assign(node("#camera-video"), {
    readyState: 0, videoWidth: 0, videoHeight: 0, currentTime: 0, play: async () => {}
  });
  const URLMock = class extends URL {
    static createObjectURL() { return `blob:${encodes.length}`; }
    static revokeObjectURL(url) { revoked.push(url); }
  };
  const context = vm.createContext({
    window, document, navigator, location: new URL("http://localhost/"), URL: URLMock,
    URLSearchParams, AbortController, DOMException, CustomEvent, console,
    localStorage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value) },
    setTimeout: (callback, delay) => { const id = Symbol(); timers.set(id, { callback, delay }); return id; },
    clearTimeout: id => timers.delete(id)
  });
  vm.runInContext(appSource, context, { filename: "app.js" });
  vm.runInContext(cameraSource, context, { filename: "camera.js" });
  const modules = new Map();
  async function load(url) {
    if (!modules.has(url)) {
      modules.set(url, new vm.SourceTextModule(await readFile(new URL(url), "utf8"), { context, identifier: url }));
    }
    return modules.get(url);
  }
  const voice = await load(new URL("voice.js", frontend).href);
  await voice.link((name, referring) => load(new URL(name, referring.identifier).href));
  await voice.evaluate();

  return {
    window, document, node, video, stream, engine, spoken, recognizers, requests, encodes, revoked,
    useCamera: handler => { openCamera = handler; },
    run: voice.namespace.runVoiceCommand,
    speak: voice.namespace.speakText,
    jpeg: () => vm.runInContext("getCapturedCameraImage()", context),
    frame() {
      Object.assign(video, { readyState: 2, videoWidth: 640, videoHeight: 480, currentTime: video.currentTime + 0.1 });
      video.dispatchEvent(new Event("timeupdate"));
    },
    timeout(delay) {
      const entry = [...timers.values()].find(timer => timer.delay === delay);
      assert.ok(entry, `Expected ${delay}ms timer`);
      entry.callback();
    },
    listen() {
      node("#microphone").click();
      const current = recognizers.at(-1);
      current.onstart();
      return current;
    },
    change(id, value) {
      node(id).value = value;
      node(id).dispatchEvent(new Event("change"));
    },
    status: () => node("#voice-status").textContent,
    cameraStatus: () => node("#camera-message").textContent
  };
}

test("all registered aliases match across English, Hindi and Hinglish", () => {
  let tested = 0;
  for (const { intent, en, hi, mixed } of commandRegistry) {
    for (const phrase of [...en, ...hi, ...mixed]) {
      assert.deepEqual(interpretCommand(phrase).intents, [intent], phrase);
      tested++;
    }
  }
  assert.equal(tested, commandAliasCount);
});

test("Unicode marks, polite phrases and ordered workflows preserve intent", () => {
  assert.equal(normalizeTranscript("फ़ोटो खींचो।"), "फ़ोटो खींचो".normalize("NFKC"));
  assert.equal(normalizeTranscript("कृपया टेक्स्ट पढ़ो!"), "कृपया टेक्स्ट पढ़ो".normalize("NFKC"));
  for (const [phrase, expected] of [
    ["Could you please take a photo and read the text?", ["capture","ocr"]],
    ["Open camera and detect objects", ["start","object"]],
    ["Capture image and check expiry", ["capture","expiry"]],
    ["Photo kheecho aur text padho", ["capture","ocr"]],
    ["फोटो खींचो और नोट पहचानो।", ["capture","currency"]],
    ["कृपया फोटो capture करो", ["capture"]],
    ["Camera start kardo please", ["start"]],
    ["Photo खींचो", ["capture"]],
    ["Start camera and then take a picture and read this", ["start","capture","ocr"]],
    ["Stop camera and start camera", []],
    ["Don't take a photo", []],
    ["Take a photo or stop camera", []],
    ["Take a photo and tell me a joke", []],
    ["Capture image and read text and stop camera", []]
  ]) {
    assert.deepEqual(interpretCommand(phrase).intents, expected, phrase);
  }
});

test("recognition uses selected locale each time and speech waits for recognition end", async () => {
  const h = await dashboard();
  assert.equal(h.recognizers.length, 0);
  for (const [mode, base, locale] of [
    ["en-IN", "hi-IN", "en-IN"], ["en-US", "hi-IN", "en-US"], ["hi-IN", "hi-IN", "hi-IN"],
    ["hinglish", "hi-IN", "hi-IN"], ["hinglish", "en-IN", "en-IN"]
  ]) {
    h.change("#speech-language", mode);
    h.change("#hinglish-locale", base);
    assert.equal(h.speak("Previous announcement"), true);
    const session = h.listen();
    assert.equal(h.engine.speaking, false);
    assert.equal(session.startedLocale, locale);
    assert.equal(session.continuous, false);
    assert.match(h.status(), /Microphone listening/);
    assert.equal(h.speak("Blocked while listening"), false);
    const count = h.spoken.length;
    session.onresult(finalResult("टेक्स्ट पढ़ो"));
    session.onresult(finalResult("Stop camera"));
    assert.equal(h.spoken.length, count);
    session.onend();
    assert.equal(h.spoken.length, count + 1);
    assert.equal(h.node("#voice-transcript").textContent, "टेक्स्ट पढ़ो");
    assert.equal(h.node('#result-feature strong').textContent, "Read Text (OCR)");
  }
});

test("active camera capture and manual retake use the same full-resolution JPEG pipeline", async () => {
  const h = await dashboard();
  h.node("#camera-start").click();
  await settle();
  assert.equal(h.node("#camera-capture").getAttribute("aria-disabled"), "true");
  h.frame();
  await settle();
  assert.match(h.cameraStatus(), /Live preview ready/);
  const taking = h.run("capture");
  assert.equal(await h.run("capture"), false);
  assert.equal(h.spoken.length, 0);
  assert.equal(h.encodes.length, 1);
  const jpeg = new Blob(["first"], { type: "image/jpeg" });
  const { width, height, type, callback } = h.encodes[0];
  assert.deepEqual([width, height, type], [640, 480, "image/jpeg"]);
  callback(jpeg);
  await taking;
  assert.equal(h.jpeg(), jpeg);
  assert.equal(h.node("#camera-image").hidden, false);
  assert.match(h.spoken.at(-1).text, /captured successfully/);
  h.node("#camera-retake").click();
  await settle();
  assert.equal(h.encodes.length, 1);
  assert.equal(h.jpeg(), null);
  h.node("#camera-capture").click();
  assert.equal(h.encodes.length, 2);
  h.encodes.at(-1).callback(jpeg);
  await settle();
  h.node("#camera-stop").click();
  assert.equal(h.stream.track.stops, 1);
  assert.deepEqual(h.revoked, ["blob:1", "blob:2"]);
});

test("spoken Hinglish capture from stopped camera waits for a frame, then selects analysis", async () => {
  const h = await dashboard();
  h.change("#speech-language", "hinglish");
  const session = h.listen();
  session.onresult(finalResult("Photo kheecho aur text padho"));
  session.onend();
  await settle();
  assert.equal(h.requests.length, 1);
  assert.equal(h.requests[0].audio, false);
  assert.equal(h.requests[0].video.facingMode.ideal, "environment");
  assert.equal(h.encodes.length, 0);
  assert.equal(h.node("#result-feature strong").textContent, "Object Detection");
  h.frame();
  await settle();
  assert.equal(h.encodes.length, 1);
  assert.equal(h.spoken.length, 0);
  h.encodes[0].callback(new Blob(["photo"], { type: "image/jpeg" }));
  await settle();
  assert.equal(h.node("#result-feature strong").textContent, "Read Text (OCR)");
  assert.match(h.spoken[0].text, /Photo capture ho gayi hai.*Backend connect hone tak/);
  assert.match(h.node("#result-message").textContent, /unavailable/);
});

test("Hindi voice retake waits for a fresh frame and replaces the JPEG", async () => {
  const h = await dashboard();
  const first = h.run("capture");
  await settle();
  h.frame();
  await settle();
  h.encodes[0].callback(new Blob(["first"], { type: "image/jpeg" }));
  await first;
  h.change("#speech-language", "hi-IN");
  const session = h.listen();
  session.onresult(finalResult("दोबारा फोटो लो"));
  session.onend();
  await settle();
  assert.equal(h.encodes.length, 1);
  assert.deepEqual(h.revoked, []);
  h.frame();
  await settle();
  const replacement = new Blob(["second"], { type: "image/jpeg" });
  h.encodes[1].callback(replacement);
  await settle();
  assert.equal(h.jpeg(), replacement);
  assert.deepEqual(h.revoked, ["blob:1"]);
  assert.match(h.spoken.at(-1).text, /फोटो सफलतापूर्वक/u);
});

test("camera denial, missing devices, readiness timeout and late permission are recoverable", async () => {
  const denied = await dashboard();
  denied.useCamera(async () => { throw new DOMException("", "NotAllowedError"); });
  await denied.run(["capture","ocr"]);
  assert.match(denied.cameraStatus(), /Start Camera manually/);
  assert.equal(denied.encodes.length, 0);
  assert.equal(denied.node("#result-feature strong").textContent, "Object Detection");
  assert.match(denied.spoken.at(-1).text, /allow camera access/);
  const missing = await dashboard();
  missing.useCamera(async () => { throw new DOMException("", "NotFoundError"); });
  await missing.run("capture");
  assert.match(missing.cameraStatus(), /No camera was found/);
  const stalled = await dashboard();
  const capture = stalled.run("capture");
  await settle();
  stalled.timeout(10000);
  await capture;
  assert.equal(stalled.stream.track.stops, 1);
  assert.equal(stalled.encodes.length, 0);
  assert.match(stalled.cameraStatus(), /usable video frame/);

  const pending = await dashboard();
  let grant;
  pending.useCamera(() => new Promise(resolve => { grant = resolve; }));
  const waiting = pending.run("capture");
  pending.timeout(20000);
  await waiting;
  assert.equal(pending.node("#camera-start").getAttribute("aria-disabled"), "true");
  grant(pending.stream);
  await settle();
  assert.equal(pending.stream.track.stops, 1);
  assert.equal(pending.node("#camera-start").getAttribute("aria-disabled"), "false");
});

test("unavailable recognition and service errors leave manual controls and playback usable", async () => {
  const unavailable = await dashboard({ recognition: false });
  unavailable.node("#microphone").click();
  assert.equal(unavailable.recognizers.length, 0);
  assert.match(unavailable.status(), /does not support/);
  unavailable.node("#speech-repeat").click();
  assert.match(unavailable.spoken[0].text, /Processing is unavailable/);
  for (const [code, expected] of [
    ["not-allowed", /permission was denied/], ["network", /could not connect/],
    ["language-not-supported", /does not support the selected locale/]
  ]) {
    const h = await dashboard();
    const current = h.listen();
    current.onerror({ error: code });
    assert.equal(h.spoken.length, 0);
    current.onend();
    assert.match(h.status(), expected);
  }
  const unknown = await dashboard();
  const current = unknown.listen();
  current.onresult(finalResult("Don't take a photo"));
  current.onend();
  assert.match(unknown.status(), /Command not recognized/);
  assert.equal(unknown.requests.length, 0);
});

test("camera switching, cleanup and existing dashboard preferences still work", async () => {
  const storage = new Map();
  const h = await dashboard({ storage });
  h.change("#text-size", "extra-large");
  h.node("#contrast").click();
  h.change("#speech-language", "hinglish");
  h.change("#hinglish-locale", "en-IN");
  h.change("#speech-rate", "0.75");
  h.node("#speech-automatic").click();
  const restored = await dashboard({ storage });
  assert.deepEqual(restored.document.documentElement.dataset, { textSize: "extra-large", contrast: "high" });
  assert.equal(restored.node("#speech-language").value, "hinglish");
  assert.equal(restored.node("#hinglish-locale").value, "en-IN");
  assert.equal(restored.node("#speech-rate").value, "0.75");
  assert.equal(restored.node("#speech-automatic").getAttribute("aria-pressed"), "true");

  const start = h.run("start");
  await settle();
  h.frame();
  await start;
  const front = mediaStream("user", "front");
  h.useCamera(async () => {
    assert.equal(h.stream.track.stops, 1);
    return front;
  });
  await h.run("front");
  assert.equal(h.requests.at(-1).video.facingMode.exact, "user");
  const listener = h.listen();
  h.window.dispatchEvent(new Event("pagehide"));
  assert.equal(listener.aborted, true);
  assert.equal(front.track.stops, 1);
  assert.equal(h.engine.speaking, false);
  assert.equal(h.speak("After leaving"), false);
});

test("encoding failure and camera disconnection never announce a capture", async () => {
  const h = await dashboard();
  const capture = h.run("capture");
  await settle();
  h.frame();
  await settle();
  h.encodes[0].callback(null);
  await capture;
  assert.equal(h.jpeg(), null);
  assert.match(h.spoken.at(-1).text, /could not be captured/);
  const retry = h.run("capture");
  h.stream.track.dispatchEvent(new Event("ended"));
  h.encodes[1].callback(new Blob(["late"], { type: "image/jpeg" }));
  await retry;
  assert.equal(h.jpeg(), null);
  assert.match(h.cameraStatus(), /disconnected/);
  assert.match(h.spoken.at(-1).text, /disconnected/);
});

test("silence and explicit Stop Listening end a session without restarting it", async () => {
  const h = await dashboard();
  const first = h.listen();
  h.timeout(12000);
  first.onend();
  assert.equal(first.aborted, true);
  assert.match(h.status(), /No speech was heard/);
  const second = h.listen();
  h.node("#voice-stop").click();
  second.onresult(finalResult("Start camera"));
  second.onend();
  assert.equal(second.aborted, true);
  assert.match(h.status(), /Listening stopped/);
  assert.equal(h.recognizers.length, 2);
  assert.equal(h.requests.length, 0);
});
