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
  replaceChildren(...children) { this.children = children; }
  before(element) { this.previousPanel = element; this.nextPanel = undefined; }
  after(element) { this.nextPanel = element; this.previousPanel = undefined; }
  contains(element) { return this === element || this.children.includes(element); }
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
    stops: 0,
    getSettings: () => ({ facingMode, deviceId }),
    stop() {
      this.stops++;
      this.readyState = "ended";
    }
  });
  return { track, getVideoTracks: () => [track], getTracks: () => [track] };
}

async function dashboard({ recognition = true, secure = true, synthesis = true, storage = new Map(),
  audio = false, haptics = false, sample = false, fetchImpl, clipboard,
  voices = ["en-IN", "en-US", "hi-IN", "ta-IN"] } = {}) {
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
    "#speech-output", "#ocr-profile", "#hands-timeout", "#tutorial-language", "#command-category", "#command-language"]) {
    const options = [...html.split(`id="${selector.slice(1)}"`)[1].split("</select>")[0].matchAll(/option value="([^"]*)"([^>]*)>/g)];
    node(selector).options = options.map(([, value]) => ({ value }));
    node(selector).value = (options.find(([, , attrs]) => attrs.includes("selected")) ?? options[0])[1];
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
        getContext: () => ({
          drawImage() {},
          getImageData: sample ? (_, __, width, height) => ({
            data: new Uint8Array(width * height * 4), width, height
          }) : undefined
        }),
        toBlob(callback, type) {
          encodes.push({ callback, type, width: this.width, height: this.height });
        }
      };
    }
  });

  const spoken = [], recognizers = [], requests = [], revoked = [], timers = new Map();
  const tones = [], vibrations = [];
  for (const element of nodes.values()) element.focus = () => { document.activeElement = element; };
  const engine = Object.assign(new EventTarget(), {
    getVoices: () => voices.map(lang => ({ lang })),
    cancel() { this.speaking = false; this.paused = false; },
    pause() { this.paused = true; },
    resume() { this.paused = false; },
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
    AudioContext: audio ? class {
      state = "running";
      currentTime = 0;
      createOscillator() {
        return { frequency: {}, connect() {}, disconnect() {}, start() { tones.push(this.frequency.value); }, stop() {} };
      }
      createGain() {
        return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {}, disconnect() {} };
      }
      suspend() { this.state = "suspended"; return Promise.resolve(); }
    } : undefined,
    SpeechSynthesisUtterance: class {
      constructor(text) { this.text = text; }
    }
  });
  const stream = mediaStream();
  let openCamera = async () => stream;
  const navigator = {
    clipboard,
    vibrate: haptics ? pattern => vibrations.push(pattern) : undefined,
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
    URLSearchParams, AbortController, DOMException, CustomEvent, Blob, FormData, fetch: fetchImpl, console,
    localStorage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key) },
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
    window, document, node, video, stream, engine, spoken, recognizers, requests, encodes, revoked, tones, vibrations,
    useCamera: handler => { openCamera = handler; },
    run: voice.namespace.runVoiceCommand,
    speak: voice.namespace.speakText,
    jpeg: () => vm.runInContext("getCapturedCameraImage()", context),
    result: data => vm.runInContext("setAnalysisResult", context)(data),
    finishSpeech() {
      engine.speaking = false;
      spoken.at(-1)?.onend();
    },
    hasTimer(delay) { return [...timers.values()].some(timer => timer.delay === delay); },
    frame() {
      Object.assign(video, { readyState: 2, videoWidth: 640, videoHeight: 480, currentTime: video.currentTime + 0.1 });
      video.dispatchEvent(new Event("timeupdate"));
    },
    timeout(delay) {
      const entry = [...timers.entries()].find(([, timer]) => timer.delay === delay);
      assert.ok(entry, `Expected ${delay}ms timer`);
      timers.delete(entry[0]);
      entry[1].callback();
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
  const h = await dashboard({ fetchImpl: () => ocrReply({ text: "Welcome" }) });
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
  assert.equal(h.spoken[0].text, "Welcome");
  assert.equal(h.node("#ocr-text").children[0].textContent, "Welcome");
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
  assert.match(unavailable.spoken[0].text, /Select Object Detection to analyze/);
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

test("37abd08 baseline inventory preserves all 292 original intents", async () => {
  const baseline = JSON.parse(await readFile(new URL("baseline-aliases.json", import.meta.url), "utf8"));
  let count = 0;
  for (const [intent, aliases] of Object.entries(baseline)) {
    for (const phrase of aliases) {
      assert.deepEqual(interpretCommand(phrase).intents, [intent], phrase);
      count++;
    }
  }
  assert.equal(count, 292);
});

test("mode changes preserve a single stream, captured image and active feature", async () => {
  const storage = new Map();
  const h = await dashboard({ storage });
  const taking = h.run("capture");
  await settle();
  h.frame();
  await settle();
  const jpeg = new Blob(["one frame"], { type: "image/jpeg" });
  h.encodes[0].callback(jpeg);
  await taking;
  await h.run("currency");
  for (const mode of ["low-vision", "camera", "voice"]) {
    h.change("#interface-mode", mode);
    assert.equal(h.document.documentElement.getAttribute("data-mode"), mode);
    assert.equal(h.video.srcObject, h.stream);
    assert.equal(h.jpeg(), jpeg);
    assert.equal(h.node("#result-feature strong").textContent, "Currency Recognition");
    assert.equal(h.requests.length, 1);
  }
  await h.run("cameraMode");
  assert.equal((await dashboard({ storage })).document.documentElement.getAttribute("data-mode"), "camera");
  assert.equal([...html.matchAll(/id="camera-video"/g)].length, 1);
  assert.equal([...html.matchAll(/id="microphone"/g)].length, 1);
});

test("manual and voice capture use the same camera controls in every mode", async () => {
  for (const mode of ["voice", "low-vision", "camera"]) {
    const h = await dashboard();
    h.change("#interface-mode", mode);
    h.node("#camera-start").click();
    await settle();
    h.frame();
    await settle();
    h.node("#camera-capture").click();
    h.encodes[0].callback(new Blob(["manual"], { type: "image/jpeg" }));
    await settle();
    assert.equal(h.node("#result-state").textContent, "Image ready");
    const retake = h.run("retake");
    await settle();
    h.frame();
    await settle();
    h.encodes[1].callback(new Blob(["voice"], { type: "image/jpeg" }));
    await retake;
    assert.equal(await h.jpeg().text(), "voice");
    assert.equal(h.requests.length, 1);
  }
});

test("multilingual navigation changes settings and preserves dialog focus", async () => {
  const h = await dashboard();
  const settings = h.node("#settings-open");
  settings.focus();
  await h.run(interpretCommand("Settings kholo").intents);
  assert.equal(h.node("#settings-dialog").open, true);
  assert.equal(h.document.activeElement, h.node("#settings-heading"));
  await h.run(interpretCommand("Settings बंद करो").intents);
  assert.equal(h.node("#settings-dialog").open, false);
  assert.equal(h.document.activeElement, settings);
  await h.run(interpretCommand("Text bada karo").intents);
  assert.equal(h.document.documentElement.dataset.textSize, "large");
  await h.run(interpretCommand("लाइट मोड चालू करो").intents);
  assert.equal(h.document.documentElement.getAttribute("data-theme"), "light");
  await h.run(interpretCommand("Enable high contrast").intents);
  assert.equal(h.document.documentElement.dataset.contrast, "high");
  await h.run(interpretCommand("Speak in Hindi").intents);
  assert.equal(h.node("#speech-language").value, "en-IN");
  assert.equal(h.node("#speech-output").value, "hi-IN");
  assert.equal(h.spoken.at(-1).lang, "hi-IN");
  await h.run(interpretCommand("Switch to US English").intents);
  assert.equal(h.node("#speech-language").value, "en-US");
  assert.equal(h.node("#speech-output").value, "en-US");
  await h.run(interpretCommand("धीरे बोलो").intents);
  assert.equal(h.node("#speech-rate").value, "0.75");
  await h.run(interpretCommand("Help kholo").intents);
  assert.equal(h.node("#voice-help").open, true);
  assert.equal(h.document.activeElement, h.node("#command-search"));
  await h.run(interpretCommand("Wapas jao").intents);
  assert.equal(h.document.activeElement, h.node("#home-heading"));
});

test("hands-free turns require activation and resume only after speech ends", async () => {
  const h = await dashboard();
  await h.run(interpretCommand("Hands free mode on karo").intents);
  assert.equal(h.recognizers.length, 0);
  assert.equal(h.node("#microphone-label").textContent, "Start Hands-Free Session");
  const first = h.listen();
  assert.equal(h.hasTimer(30000), true);
  assert.equal(h.node("#session-stop").hidden, false);
  first.onresult(finalResult("Read text"));
  first.onresult(finalResult("Start camera"));
  first.onend();
  await settle();
  assert.equal(h.requests.length, 0);
  assert.equal(h.engine.speaking, true);
  assert.equal(h.hasTimer(140), false);
  h.finishSpeech();
  assert.equal(h.hasTimer(140), true);
  h.timeout(140);
  const next = h.recognizers.at(-1);
  assert.notEqual(next, first);
  next.onstart();
  assert.equal(h.engine.speaking, false);
  next.onresult(finalResult("Sunna band karo"));
  next.onend();
  await settle();
  h.finishSpeech();
  assert.equal(h.hasTimer(140), false);
  assert.equal(h.node("#session-stop").hidden, true);
});

test("hands-free silence is bounded and service failures and tab hiding stop the session", async () => {
  const h = await dashboard();
  h.node("#hands-free").checked = true;
  h.node("#hands-free").dispatchEvent(new Event("change"));
  h.change("#hands-timeout", "15000");
  const first = h.listen();
  first.onerror({ error: "no-speech" });
  first.onend();
  assert.equal(h.hasTimer(140), true);
  h.timeout(140);
  const second = h.recognizers.at(-1);
  h.timeout(15000);
  assert.equal(second.aborted, true);
  second.onend();
  assert.match(h.status(), /inactivity/);
  assert.equal(h.hasTimer(140), false);

  const failed = h.listen();
  failed.onerror({ error: "network" });
  failed.onend();
  assert.match(h.status(), /could not connect/);
  assert.equal(h.hasTimer(140), false);
  const hidden = h.listen();
  h.document.hidden = true;
  h.document.dispatchEvent(new Event("visibilitychange"));
  assert.equal(hidden.aborted, true);
  hidden.onend();
  assert.equal(h.hasTimer(140), false);
  assert.match(h.status(), /page was hidden/);
});

test("onboarding is optional, local, multilingual and restores focus when dismissed", async () => {
  const storage = new Map();
  const h = await dashboard({ storage });
  assert.equal(h.node("#onboarding-invitation").hidden, false);
  assert.equal(h.spoken.length, 0);
  h.node("#onboarding-start").click();
  assert.equal(h.node("#onboarding-dialog").open, true);
  assert.equal(h.document.activeElement, h.node("#tutorial-title"));
  h.change("#tutorial-language", "hi");
  h.node("#tutorial-play").click();
  assert.equal(h.spoken.at(-1).lang, "hi-IN");
  assert.match(h.spoken.at(-1).text, /बैकएंड/);
  h.node("#tutorial-pause").click();
  assert.equal(h.engine.paused, true);
  h.node("#tutorial-resume").click();
  assert.equal(h.engine.paused, false);
  h.node("#tutorial-skip").click();
  assert.equal(h.engine.speaking, false);
  assert.equal(h.document.activeElement, h.node("#home-heading"));
  assert.equal((await dashboard({ storage })).node("#onboarding-invitation").hidden, true);
  assert.equal(h.recognizers.length, 0);
});

test("validated preferences retain legacy values and reset all new settings", async () => {
  const storage = new Map([
    ["visionassistant.accessibility", JSON.stringify({ textSize: "extra-large", highContrast: true, mode: "invalid" })],
    ["visionassistant.speech", JSON.stringify({ language: "hi-IN", rate: "0.75", handsTimeout: "fake", output: "misspelled" })]
  ]);
  const h = await dashboard({ storage });
  assert.equal(h.node("#text-size").value, "extra-large");
  assert.equal(h.document.documentElement.getAttribute("data-mode"), "voice");
  assert.equal(h.node("#speech-language").value, "hi-IN");
  assert.equal(h.node("#speech-output").value, "follow");
  assert.equal(h.node("#hands-timeout").value, "30000");
  h.change("#text-size", "200");
  h.change("#theme", "light");
  for (const control of ["#audio-cues", "#haptic-feedback", "#reduce-motion", "#quality-guidance"]) {
    h.node(control).checked = true;
    h.node(control).dispatchEvent(new Event("change"));
  }
  const restored = await dashboard({ storage });
  assert.equal(restored.node("#text-size").value, "200");
  assert.equal(restored.node("#theme").value, "light");
  assert.equal(restored.node("#audio-cues").checked, true);
  assert.equal(restored.node("#haptic-feedback").checked, true);
  assert.equal(restored.document.documentElement.getAttribute("data-motion"), "reduce");
  h.node("#preferences-reset").click();
  const reset = await dashboard({ storage });
  assert.equal(reset.node("#text-size").value, "standard");
  assert.equal(reset.node("#theme").value, "dark");
  assert.equal(reset.node("#audio-cues").checked, false);
  assert.equal(reset.node("#haptic-feedback").checked, false);
  assert.equal(reset.node("#speech-language").value, "en-IN");
});

test("quality estimates are approximate and displayed only when enabled", async () => {
  const { estimateImageQuality } = await import("../feedback.mjs");
  assert.equal(estimateImageQuality({ data: new Uint8Array(36), width: 3, height: 3 }), "dark");
  assert.equal(estimateImageQuality({ data: new Uint8Array(36).fill(245), width: 3, height: 3 }), "bright");
  assert.equal(estimateImageQuality({ data: new Uint8Array(36).fill(110), width: 3, height: 3 }), "blur");
  const h = await dashboard();
  const detail = { data: new Uint8Array(36), width: 3, height: 3 };
  h.node("#quality-guidance").checked = true;
  h.node("#quality-guidance").dispatchEvent(new Event("change"));
  h.document.dispatchEvent(new CustomEvent("visionassistant:quality", { detail }));
  assert.match(h.node("#camera-guidance").textContent, /Approximate quality estimate.*too dark/);
  h.node("#quality-guidance").checked = false;
  h.node("#quality-guidance").dispatchEvent(new Event("change"));
  assert.equal(h.node("#camera-guidance").hidden, true);
});

test("the results adapter preserves prior valid content and enables only supplied retries", async () => {
  const h = await dashboard();
  assert.equal(h.node("#result-retry").hidden, true);
  h.result({ state: "success", text: "Backend-supplied test fixture." });
  let retried = false;
  h.result({ state: "networkError", text: "Service disconnected.", retry: () => { retried = true; } });
  assert.equal(h.node("#result-state").textContent, "Network error");
  assert.match(h.node("#result-previous").textContent, /Backend-supplied test fixture/);
  h.node("#result-retry").click();
  await settle();
  assert.equal(retried, true);
  assert.equal(h.node("#result-state").textContent, "Processing");
});

test("command help searches aliases and can filter and read a language without activating the mic", async () => {
  const h = await dashboard();
  h.change("#command-category", "Image capture");
  h.change("#command-language", "hi");
  h.node("#command-search").value = "खींचो";
  h.node("#command-search").dispatchEvent(new Event("input"));
  const groups = h.node("#voice-command-examples").children;
  assert.equal(groups.length, 1);
  assert.equal(groups[0].children[0].textContent, "Image capture");
  h.node("#speech-help").click();
  assert.equal(h.spoken.at(-1).lang, "hi-IN");
  assert.match(h.spoken.at(-1).text, /फोटो खींचो/);
  assert.equal(h.recognizers.length, 0);
});

test("optional cues and vibration are independent and audio stays quiet during recognition", async () => {
  const h = await dashboard({ audio: true, haptics: true });
  h.node("#audio-cues").checked = true;
  h.node("#audio-cues").dispatchEvent(new Event("change"));
  h.node("#haptic-feedback").checked = true;
  h.node("#haptic-feedback").dispatchEvent(new Event("change"));
  h.node("#microphone").click();
  assert.equal(h.recognizers.length, 0);
  assert.deepEqual(h.tones, [660]);
  h.timeout(85);
  const active = h.recognizers[0];
  active.onstart();
  h.document.dispatchEvent(new CustomEvent("visionassistant:camera-progress", { detail: "capturing" }));
  h.document.dispatchEvent(new CustomEvent("visionassistant:camera", { detail: { code: "captured", message: "Captured." } }));
  assert.deepEqual(h.tones, [660]);
  assert.deepEqual([...h.vibrations[0]], [30, 35, 65]);
  h.node("#audio-cues").checked = false;
  h.node("#audio-cues").dispatchEvent(new Event("change"));
  h.node("#voice-stop").click();
  active.onend();
  assert.deepEqual(h.tones, [660]);
});

test("quality sampling during capture leaves the original encoding dimensions intact", async () => {
  const h = await dashboard({ sample: true });
  h.node("#quality-guidance").checked = true;
  h.node("#quality-guidance").dispatchEvent(new Event("change"));
  const taking = h.run("capture");
  await settle();
  h.frame();
  await settle();
  assert.deepEqual([h.encodes[0].width, h.encodes[0].height], [640, 480]);
  h.encodes[0].callback(new Blob(["full-resolution"], { type: "image/jpeg" }));
  await taking;
  assert.match(h.node("#camera-guidance").textContent, /Approximate quality estimate.*too dark/);
  assert.match(h.spoken.at(-1).text, /captured successfully.*too dark/);
});

function detectionReply({ objects = [
  { label: "person", position: "left", confidence: .91 },
  { label: "person", position: "right", confidence: .63 },
  { label: "bus", position: "center", confidence: .88 }
], language = "en", status = "ok", warnings = [], spoken = "Backend object response." } = {}) {
  const dimensions = { width: 640, height: 480 };
  return Response.json({
    mode: "object", status, image: { ...dimensions, format: "JPEG" }, processed_size: dimensions,
    quality: { laplacian_variance: 90, mean_brightness: 32, warnings },
    spoken_response: spoken, message: spoken,
    language: { response: language },
    service_result: {
      service_name: "detection", status, spoken_response: spoken, warnings, processing_time_ms: 42,
      result: status === "ok" ? { image_size: dimensions, count: objects.length, objects } : null,
      confidence: status === "ok" && objects.length ? Math.max(...objects.map(object => object.confidence)) : null
    }
  }, { status: status === "ok" ? 200 : 500 });
}

async function startDashboardCamera(h) {
  h.node("#camera-start").click();
  await settle();
  h.frame();
  await settle();
}

async function captureDashboardPhoto(h, text = "captured JPEG") {
  h.node("#camera-capture").click();
  h.encodes.at(-1).callback(new Blob([text], { type: "image/jpeg" }));
  await settle();
}

test("manual object selection arms capture, posts one actual JPEG, and exposes accessible loading and results", async () => {
  let finish;
  const calls = [];
  const h = await dashboard({ fetchImpl(url, options) {
    calls.push({ url, options });
    return new Promise(resolve => { finish = resolve; });
  } });
  h.node('[data-feature="object"]').click();
  assert.match(h.node("#result-announcement").textContent, /Take a photo/);
  assert.equal(calls.length, 0);
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/v1\/analyze$/);
  assert.equal(calls[0].options.body.get("mode"), "object");
  assert.equal(calls[0].options.body.get("language"), "en");
  assert.equal(await calls[0].options.body.get("image").text(), "captured JPEG");
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "true");
  assert.match(h.node("#result-announcement").textContent, /Analyzing/);
  h.node('[data-feature="object"]').click();
  assert.equal(calls.length, 1);
  finish(detectionReply());
  await settle();
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.equal(h.node("#result-cancel").getAttribute("aria-disabled"), "true");
  assert.equal(h.node("#object-count").textContent, "3 objects detected");
  assert.deepEqual(h.node("#object-list").children.map(item => item.textContent), [
    "person, left of image, 91% confidence", "person, right of image, 63% confidence", "bus, center of image, 88% confidence"
  ]);
  assert.equal(h.node("#result-announcement").textContent, "Backend object response.");
  assert.equal(h.spoken.length, 0);
});

test("voice object command uses the existing JPEG and returned Tamil speech exactly once", async () => {
  const calls = [];
  const h = await dashboard({ fetchImpl(_, options) {
    calls.push(options);
    return detectionReply({ language: "ta", spoken: "பேருந்து படத்தின் நடுவில் உள்ளது." });
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  assert.equal(calls.length, 0);
  h.change("#speech-output", "ta-IN");
  h.node("#speech-automatic").click();
  h.finishSpeech();
  const session = h.listen();
  session.onresult(finalResult("Identify objects"));
  assert.equal(calls.length, 0);
  session.onend();
  await settle();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].body.get("language"), "ta");
  assert.equal(session.startedLocale, "en-IN");
  assert.equal(h.spoken.filter(utterance => utterance.text === "பேருந்து படத்தின் நடுவில் உள்ளது.").length, 1);
  assert.equal(h.spoken.at(-1).lang, "ta-IN");
  assert.equal(h.node("#result-announcement").textContent, "");
  assert.equal(h.node("#result-message").lang, "ta-IN");
  h.finishSpeech();
  h.node("#result-repeat").click();
  assert.equal(h.spoken.at(-1).lang, "ta-IN");
});

test("armed voice capture detects objects, but a compound OCR capture stays outside object detection", async () => {
  const modes = [];
  const h = await dashboard({ fetchImpl(_, { body }) {
    const mode = body.get("mode");
    modes.push(mode);
    return mode === "object" ? detectionReply() : ocrReply({ text: "Welcome" });
  } });
  await h.run("object");
  assert.deepEqual(modes, []);
  const command = h.run("capture");
  await settle();
  h.frame();
  await settle();
  h.encodes[0].callback(new Blob(["voice image"], { type: "image/jpeg" }));
  await command;
  assert.deepEqual(modes, ["object"]);
  assert.equal(h.spoken.at(-1).text, "Backend object response.");
  const other = h.run(["retake", "ocr"]);
  await settle();
  h.frame();
  await settle();
  h.encodes[1].callback(new Blob(["OCR image"], { type: "image/jpeg" }));
  await other;
  assert.deepEqual(modes, ["object", "ocr"]);
  assert.equal(h.node("#result-feature strong").textContent, "Read Text (OCR)");
});

test("empty results, low scores and backend quality messages render without made-up objects", async () => {
  const warnings = [{ code: "blurry", message: "The photo is blurry." }, { code: "too_dark", message: "Move toward light." }];
  const replies = [detectionReply({ objects: [], warnings, spoken: "No recognizable objects were detected." }),
    detectionReply({ objects: [{ label: "chair", position: "center", confidence: .43 }], warnings })];
  const h = await dashboard({ fetchImpl: () => replies.shift() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="object"]').click();
  await settle();
  assert.equal(h.node("#result-state").textContent, "No result");
  assert.equal(h.node("#object-count").textContent, "0 objects detected");
  assert.equal(h.node("#object-list").children.length, 0);
  assert.deepEqual(h.node("#result-warning-list").children.map(item => item.textContent), warnings.map(item => item.message));
  assert.equal(h.node("#result-announcement").textContent,
    "No recognizable objects were detected. The photo is blurry. Move toward light.");
  h.node('[data-feature="object"]').click();
  await settle();
  assert.equal(h.node("#result-state").textContent, "Low confidence");
  assert.match(h.node("#object-list").children[0].textContent, /43% confidence/);
});

test("backend failures restore controls and retry makes one new request only when activated", async () => {
  let calls = 0;
  const h = await dashboard({ fetchImpl: () => ++calls === 1
    ? detectionReply({ status: "error", spoken: "The model is unavailable." })
    : detectionReply() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="object"]').click();
  await settle();
  assert.equal(calls, 1);
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.match(h.node("#result-message").textContent, /model is unavailable.*Retry Analysis/);
  assert.equal(h.node("#result-retry").hidden, false);
  h.node("#result-retry").click();
  await settle();
  assert.equal(calls, 2);
  assert.equal(h.node("#object-count").textContent, "3 objects detected");
});

test("explicit cancellation ignores stale results and holds the slot for the replacement", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, { signal }) {
    return new Promise(resolve => pending.push({ resolve, signal }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="object"]').click();
  await settle();
  h.node("#result-cancel").click();
  assert.equal(pending[0].signal.aborted, true);
  assert.equal(h.node("#result-state").textContent, "Analysis cancelled");
  h.node("#result-retry").click();
  await settle();
  assert.equal(pending.length, 2);
  pending[0].resolve(detectionReply({ spoken: "Obsolete response" }));
  await settle();
  assert.equal(h.node("#result-state").textContent, "Processing");
  pending[1].resolve(detectionReply({ spoken: "Current response" }));
  await settle();
  assert.equal(h.node("#result-message").textContent, "Current response");
});

test("retake and feature navigation discard in-flight analysis before rendering stale results", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, { signal }) {
    return new Promise(resolve => pending.push({ resolve, signal }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h, "old image");
  h.node('[data-feature="object"]').click();
  await settle();
  h.node("#camera-retake").click();
  assert.equal(pending[0].signal.aborted, true);
  await settle();
  await captureDashboardPhoto(h, "new image");
  assert.equal(pending.length, 2);
  h.node('[data-feature="expiry"]').click();
  assert.equal(pending[1].signal.aborted, true);
  for (const old of pending) old.resolve(detectionReply({ spoken: "Stale response" }));
  await settle();
  assert.equal(h.node("#result-feature strong").textContent, "Expiry Date Detection");
  assert.doesNotMatch(h.node("#result-message").textContent, /Stale response/);
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
});

test("hands-free object detection waits for both the server and narration before listening again", async () => {
  let finish;
  const h = await dashboard({ fetchImpl: () => new Promise(resolve => { finish = resolve; }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node("#hands-free").checked = true;
  h.node("#hands-free").dispatchEvent(new Event("change"));
  const session = h.listen();
  session.onresult(finalResult("Identify objects"));
  session.onend();
  await settle();
  assert.equal(h.hasTimer(140), false);
  assert.equal(h.spoken.length, 0);
  finish(detectionReply());
  await settle();
  assert.equal(h.spoken.length, 1);
  assert.equal(h.hasTimer(140), false);
  h.finishSpeech();
  assert.equal(h.hasTimer(140), true);
  h.timeout(140);
  assert.equal(h.recognizers.length, 2);
});

function ocrReply({ text = "", language = "en", profile = ["en"], confidence = text ? .93 : null,
  spoken = text || "No readable text was detected.", warnings = [], uncertain = false, status = "ok" } = {}) {
  const size = { width: 640, height: 480 };
  return Response.json({
    mode: "ocr", status, image: { ...size, format: "JPEG" }, processed_size: size,
    quality: { laplacian_variance: 30, mean_brightness: 190, warnings },
    language: { response: language, ocr_languages: status === "ok" ? profile : null },
    message: spoken, spoken_response: spoken,
    service_result: {
      service_name: "ocr", status, spoken_response: spoken,
      processing_time_ms: 42, confidence,
      warnings: uncertain ? [...warnings, { code: "low_text_confidence", message: "Some text may be inaccurate." }] : warnings,
      result: status === "ok" ? { text, languages: profile, image_size: size, regions: [] } : null
    }
  }, { status: status === "error" ? 500 : 200 });
}

test("manual Read Text uploads one JPEG with independent response and document languages", async () => {
  let resolveResponse;
  const uploads = [];
  const h = await dashboard({ fetchImpl(_, { body }) {
    uploads.push(body);
    return new Promise(resolve => { resolveResponse = resolve; });
  } });
  h.change("#ocr-profile", "hi");
  h.change("#speech-output", "en-US");
  h.node('[data-feature="ocr"]').click();
  assert.match(h.node("#result-announcement").textContent, /Take a photo/);
  await startDashboardCamera(h);
  await captureDashboardPhoto(h, "Hindi label JPEG");
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "true");
  h.node('[data-feature="ocr"]').click();
  assert.equal(uploads.length, 1);
  assert.equal(uploads[0].get("mode"), "ocr");
  assert.equal(uploads[0].get("language"), "en");
  assert.equal(uploads[0].get("ocr_languages"), "hi");
  assert.equal(await uploads[0].get("image").text(), "Hindi label JPEG");
  const text = "नमस्ते दुनिया।\nआपका स्वागत है";
  resolveResponse(ocrReply({ text, profile: ["hi"] }));
  await settle();
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.equal(h.node("#ocr-text").children.map(span => span.textContent).join(""), text);
  assert.equal(h.node("#ocr-text").children[0].lang, "hi-IN");
  assert.equal(h.node("#result-message").lang, "en-IN");
  assert.match(h.node("#result-announcement").textContent, /Recognized text is ready/);
  assert.equal(h.spoken.length, 0);
});

test("OCR retains mixed Unicode, punctuation and whitespace and copies only the raw backend text", async () => {
  const text = "Library\n  आपका स्वागत है।\nவணக்கம்‌ உலகம்!\n";
  const copied = [];
  const h = await dashboard({
    clipboard: { writeText: async value => copied.push(value) },
    fetchImpl(_, { body }) {
      assert.equal(body.get("ocr_languages"), "en,hi,ta");
      return ocrReply({ text, language: "ta", profile: ["en","hi","ta"] });
    }
  });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="ocr"]').click();
  await settle();
  const spans = h.node("#ocr-text").children;
  assert.equal(spans.map(span => span.textContent).join(""), text);
  assert.deepEqual(spans.map(span => span.lang), ["en-IN","hi-IN","ta-IN"]);
  assert.equal(h.node("#ocr-confidence").textContent, "OCR confidence: 93%");
  h.node("#ocr-copy").click();
  await settle();
  assert.deepEqual(copied, [text]);
  assert.equal(h.node("#result-announcement").textContent, "Recognized text copied.");
});

test("voice OCR narrates a mixed document once, uses script-specific voices, and waits before hands-free restart", async () => {
  const raw = "Library\nनमस्ते\nவணக்கம்";
  const h = await dashboard({ fetchImpl: () => ocrReply({
    text: raw, language: "hi", profile: ["en", "hi", "ta"], spoken: raw + "\nअधिक रोशनी का प्रयोग करें।"
  }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.change("#speech-output", "hi-IN");
  h.node("#hands-free").checked = true;
  h.node("#hands-free").dispatchEvent(new Event("change"));
  const recognizer = h.listen();
  recognizer.onresult(finalResult("Read this"));
  assert.equal(h.spoken.length, 0);
  recognizer.onend();
  await settle();
  assert.equal(h.node("#result-announcement").textContent, "");
  for (let i = 0; i < 4; i++) {
    assert.equal(h.hasTimer(140), false);
    h.finishSpeech();
  }
  assert.deepEqual(h.spoken.map(({ text, lang }) => [text, lang]), [
    ["Library", "en-IN"], ["नमस्ते", "hi-IN"], ["வணக்கம்", "ta-IN"], ["अधिक रोशनी का प्रयोग करें।", "hi-IN"]
  ]);
  assert.equal(h.hasTimer(140), true);
});

test("unavailable Tamil device voice leaves the document visible and offers accessible speech recovery", async () => {
  const h = await dashboard({ voices: ["en-IN", "hi-IN"], fetchImpl: () =>
    ocrReply({ text: "தமிழ் மொழி", profile: ["ta"] }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  await h.run("ocr");
  assert.equal(h.spoken.length, 0);
  assert.equal(h.node("#ocr-text").children[0].textContent, "தமிழ் மொழி");
  assert.match(h.node("#result-announcement").textContent, /Recognized text is ready/);
  h.node("#ocr-read").click();
  assert.match(h.node("#result-announcement").textContent, /Document speech is unavailable/);
});

test("OCR shows empty, quality, low confidence and structured error responses", async () => {
  const replies = [
    ocrReply({ warnings: [{ code: "too_dark", message: "Too dark." }] }),
    ocrReply({ text: "Partial text", confidence: .66, uncertain: true,
      warnings: [{ code: "blurry", message: "The photo may be blurry." }, { code: "too_bright", message: "Too bright." }] }),
    ocrReply({ status: "error", spoken: "OCR models are unavailable." }),
    Response.json({ status: "error", detail: "Supported image formats are JPEG, PNG, and WEBP" }, { status: 415 })
  ];
  const h = await dashboard({ fetchImpl: () => replies.shift() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  const select = h.node('[data-feature="ocr"]');
  select.click(); await settle();
  assert.equal(h.node("#result-state").textContent, "No result");
  assert.equal(h.node("#ocr-document").hidden, true);
  assert.match(h.node("#result-announcement").textContent, /No readable text.*Too dark/);
  select.click(); await settle();
  assert.equal(h.node("#result-state").textContent, "Low confidence");
  assert.equal(h.node("#ocr-confidence").textContent, "OCR confidence: 66%");
  assert.deepEqual(h.node("#result-warning-list").children.map(item => item.textContent),
    ["Some text may be inaccurate.", "The photo may be blurry.", "Too bright."]);
  select.click(); await settle();
  assert.match(h.node("#result-message").textContent, /OCR models are unavailable/);
  assert.equal(h.node("#result-retry").hidden, false);
  h.node("#result-retry").click(); await settle();
  assert.equal(h.node("#result-state").textContent, "Invalid image");
  assert.equal(h.node("#result-retry").hidden, true);
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
});

test("OCR and object switching, profile changes and retake invalidate stale replies", async () => {
  const requests = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => requests.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  const ocr = h.node('[data-feature="ocr"]');
  ocr.click();
  h.node('[data-feature="object"]').click();
  assert.equal(requests[0].signal.aborted, true);
  ocr.click();
  assert.equal(requests[1].signal.aborted, true);
  h.change("#ocr-profile", "en,ta");
  assert.equal(requests[2].signal.aborted, true);
  assert.equal(requests.length, 3);
  ocr.click();
  assert.equal(requests[3].body.get("ocr_languages"), "en,ta");
  h.node("#camera-retake").click();
  assert.equal(requests[3].signal.aborted, true);
  requests.forEach(request => request.resolve(ocrReply({ text: "Stale text" })));
  await settle();
  assert.equal(h.node("#ocr-document").hidden, true);
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
});

test("OCR cancellation and timeout restore controls and only explicit retry uploads again", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => pending.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="ocr"]').click();
  h.node("#result-cancel").click();
  assert.equal(pending[0].signal.aborted, true);
  assert.equal(h.node("#result-state").textContent, "Analysis cancelled");
  await settle();
  h.node("#result-retry").click();
  h.timeout(45000);
  await settle();
  assert.equal(pending[1].signal.aborted, true);
  assert.equal(h.node("#result-state").textContent, "Analysis timed out");
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.equal(pending.length, 2);
  h.node("#result-retry").click();
  pending[0].resolve(ocrReply({ text: "Stale" }));
  pending[2].resolve(ocrReply({ text: "Current" }));
  await settle();
  assert.equal(h.node("#ocr-text").children[0].textContent, "Current");
});

test("OCR narration separates the exact document block from a warning that repeats its wording", async () => {
  const { ocrResult } = await import("../ocr.mjs");
  const body = await ocrReply({ text: "text", spoken: "Some text may be inaccurate.\ntext", uncertain: true }).json();
  const result = ocrResult({ body, speechLocale: "en-IN" });
  assert.deepEqual(result.speechSegments.filter(segment => segment.text.trim()).map(segment => segment.text.trim()),
    ["Some text may be inaccurate.", "text"]);
});

function syntheticCurrencyReply({
  denomination = 100, confidence = .96, reason = null, language = "en",
  status = "ok", currency = "INR", spoken = "Synthetic fixture response."
} = {}) {
  const size = { width: 640, height: 480 };
  const warnings = [{ code: "too_dark", message: "Synthetic quality warning." }];
  return Response.json({
    mode: "currency", status, image: { ...size, format: "JPEG" }, processed_size: size,
    quality: { laplacian_variance: 30, mean_brightness: 32, warnings },
    language: { response: language },
    routing: { selected_service: "currency", reason: "explicit_mode",
      availability: status === "not_implemented" ? "disabled" : status === "error" ? "unavailable" : "enabled" },
    message: spoken, spoken_response: spoken,
    service_result: { service_name: "currency", status, spoken_response: spoken, processing_time_ms: 3,
      confidence: status === "ok" ? confidence : null,
      warnings: status === "error" ? [{ code: "currency_model_unavailable", message: "Missing model." }] : [],
      result: status === "ok" ? {
        denomination, currency, recognition_status: reason ? "rejected" : "recognized",
        rejection_reason: reason, inference_duration_ms: 2
      } : null
    }
  }, { status: { ok: 200, not_implemented: 501, error: 500 }[status] });
}

test("explicit manual currency captures once and displays accessible disabled-service recovery", async () => {
  const calls = [];
  let complete;
  const h = await dashboard({ fetchImpl(_, { body }) {
    calls.push(body);
    return new Promise(resolve => { complete = resolve; });
  } });
  h.change("#speech-output", "ta-IN");
  h.node('[data-feature="currency"]').click();
  assert.match(h.node("#result-announcement").textContent, /Take a photo/);
  await startDashboardCamera(h);
  await captureDashboardPhoto(h, "synthetic camera JPEG");
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "true");
  h.node('[data-feature="currency"]').click();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].get("mode"), "currency");
  assert.equal(calls[0].get("language"), "ta");
  assert.equal(await calls[0].get("image").text(), "synthetic camera JPEG");
  complete(syntheticCurrencyReply({ status: "not_implemented", language: "ta", spoken: "Currency is disabled." }));
  await settle();
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.equal(h.node("#currency-result").hidden, true);
  assert.equal(h.node("#currency-confidence").textContent, "");
  assert.equal(h.node("#result-retry").hidden, true);
  assert.match(h.node("#result-announcement").textContent, /Currency is disabled/);
  h.node("#camera-retake").click();
  await settle();
  await captureDashboardPhoto(h);
  assert.equal(calls.length, 1);
});

test("currency renders all accepted synthetic INR classes without overriding backend acceptance", async () => {
  const classes = [10, 20, 50, 100, 200, 500, 2000];
  let next = 0;
  const h = await dashboard({ fetchImpl: () => syntheticCurrencyReply({
    denomination: classes[next++], confidence: .49
  }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const amount of classes) {
    h.node('[data-feature="currency"]').click();
    await settle();
    assert.equal(h.node("#currency-denomination").textContent, `Denomination: INR ${amount}`);
    assert.equal(h.node("#currency-confidence").textContent, "Model confidence: 49%");
  }
  assert.match(h.node("#result-announcement").textContent, /Synthetic quality warning/);
});

test("synthetic rejected and malformed currency outcomes never expose denominations or scores", async () => {
  const fixtures = ["background", "low_confidence", "ambiguous"].map(reason => ({
    reason, denomination: null
  })).concat([
    { denomination: 999 }, { denomination: "100" }, { currency: "USD" },
    { reason: "low_confidence", denomination: 100 }, { reason: "unknown", denomination: null },
    { confidence: 1.1 }
  ]);
  const h = await dashboard({ fetchImpl: () => syntheticCurrencyReply(fixtures.shift()) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const state of ["No result", "Low confidence", "Low confidence", ...Array(6).fill("Service unavailable")]) {
    h.node('[data-feature="currency"]').click();
    await settle();
    assert.equal(h.node("#result-state").textContent, state);
    assert.equal(h.node("#currency-result").hidden, true);
    assert.equal(h.node("#currency-denomination").textContent, "");
    assert.equal(h.node("#currency-confidence").textContent, "");
  }
});

test("currency voice uses the retained image and synthesizes the backend response once without a duplicate announcement", async () => {
  let calls = 0;
  const h = await dashboard({ fetchImpl(_, { body }) {
    calls++;
    assert.equal(body.get("language"), "hi");
    return syntheticCurrencyReply({ language: "hi", confidence: null });
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.change("#speech-output", "hi-IN");
  const session = h.listen();
  session.onresult(finalResult("Recognize currency"));
  assert.equal(calls, 0);
  session.onend();
  await settle();
  assert.equal(calls, 1);
  assert.equal(h.node("#currency-confidence").hidden, true);
  assert.equal(h.node("#result-announcement").textContent, "");
  assert.deepEqual(h.spoken.map(({ lang, text }) => [lang, text]), [
    ["hi-IN", "Synthetic fixture response. Synthetic quality warning."]
  ]);
});

test("currency missing-model failure allows explicit retry, cancellation and no stale result", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => pending.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="currency"]').click();
  pending[0].resolve(syntheticCurrencyReply({ status: "error", spoken: "Currency model unavailable." }));
  await settle();
  assert.equal(h.node("#currency-result").hidden, true);
  assert.match(h.node("#result-message").textContent, /Currency model unavailable/);
  assert.equal(h.node("#result-retry").hidden, false);
  assert.equal(pending.length, 1);
  h.node("#result-retry").click();
  h.node("#result-cancel").click();
  assert.equal(pending[1].signal.aborted, true);
  pending[1].resolve(syntheticCurrencyReply());
  await settle();
  assert.equal(h.node("#result-state").textContent, "Analysis cancelled");
  assert.equal(h.node("#currency-result").hidden, true);
});

test("switching currency, OCR and object detection releases incompatible work and ignores stale replies", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => pending.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const feature of ["currency", "ocr", "object"]) h.node(`[data-feature="${feature}"]`).click();
  assert.deepEqual(pending.map(request => request.body.get("mode")), ["currency", "ocr", "object"]);
  assert.equal(pending[0].signal.aborted, true);
  assert.equal(pending[1].signal.aborted, true);
  pending[0].resolve(syntheticCurrencyReply());
  pending[1].resolve(ocrReply({ text: "Obsolete" }));
  pending[2].resolve(detectionReply());
  await settle();
  assert.equal(h.node("#object-list").children.length, 3);
  assert.equal(h.node("#currency-result").hidden, true);
  assert.equal(h.node("#ocr-document").hidden, true);
});

test("hands-free currency uses the next captured photo and handles localized unavailability", async () => {
  let calls = 0;
  const h = await dashboard({ fetchImpl(_, { body }) {
    calls++;
    assert.equal(body.get("mode"), "currency");
    assert.equal(body.get("language"), "ta");
    return syntheticCurrencyReply({ status: "not_implemented", language: "ta", spoken: "பணம் கிடைக்கவில்லை." });
  } });
  h.change("#speech-output", "ta-IN");
  const taking = h.run(["capture", "currency"]);
  await settle();
  h.frame();
  await settle();
  assert.equal(calls, 0);
  h.encodes[0].callback(new Blob(["fictional frame"], { type: "image/jpeg" }));
  await taking;
  assert.equal(calls, 1);
  assert.equal(h.node("#currency-result").hidden, true);
  assert.equal(h.spoken.at(-1).lang, "ta-IN");
  assert.match(h.spoken.at(-1).text, /பணம் கிடைக்கவில்லை.*வேறொரு கருவியை/);
  assert.equal(h.node("#result-announcement").textContent, "");
});

test("currency timeout and network failure enable explicit recovery without resubmitting", async () => {
  let calls = 0;
  const h = await dashboard({ fetchImpl() {
    if (++calls === 1) return new Promise(() => {});
    throw new TypeError("Mock connection failure");
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="currency"]').click();
  h.timeout(45000);
  await settle();
  assert.equal(h.node("#result-state").textContent, "Analysis timed out");
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  assert.equal(calls, 1);
  h.node("#result-retry").click();
  await settle();
  assert.equal(h.node("#result-state").textContent, "Network error");
  assert.equal(h.node("#currency-result").hidden, true);
  assert.equal(calls, 2);
});

function expiryReply({
  outcome = "expired", date = "2026-01-20", label = "expiry", reason = null, language = "en",
  printed = "EXP 2026-01-20", spoken = "The printed date has passed.", candidates = [], failed = false
} = {}) {
  const size = { width: 640, height: 480 };
  const status = failed ? "error" : "ok";
  return Response.json({
    status, mode: "expiry", message: spoken, spoken_response: spoken,
    image: { ...size, format: "JPEG" }, processed_size: size, language: { response: language, ocr_languages: ["hi","ta"] },
    quality: { laplacian_variance: 10, mean_brightness: 100,
      warnings: [{ code: "blurry", message: "Synthetic blurry image warning." }] },
    service_result: { service_name: "expiry", status, spoken_response: spoken, confidence: null, warnings: [],
      processing_time_ms: 3, result: failed ? null : {
        recognized_text: printed, candidates, classification: label, normalized_date: date,
        precision: date?.length === 7 ? "month" : date ? "day" : null, status: outcome,
        days_remaining: null, reason, calculation_assumption: null
      } }
  }, { status: failed ? 500 : 200 });
}

test("manual expiry selection arms shared capture and sends JPEG with the independent OCR profile", async () => {
  let form;
  const h = await dashboard({ fetchImpl(_, {body}) { form = body; return expiryReply(); } });
  h.change("#ocr-profile", "hi,ta");
  h.change("#speech-output", "en-US");
  h.node('[data-feature="expiry"]').click();
  assert.match(h.node("#result-announcement").textContent, /Take a photo/);
  await startDashboardCamera(h);
  await captureDashboardPhoto(h, "synthetic expiry JPEG");
  assert.equal(form.get("mode"), "expiry");
  assert.equal(form.get("ocr_languages"), "hi,ta");
  assert.equal(form.get("language"), "en");
  assert.equal(await form.get("image").text(), "synthetic expiry JPEG");
  assert.equal(h.node("#expiry-date").textContent, "Expiry date: 2026-01-20");
  assert.match(h.node("#result-announcement").textContent, /passed.*blurry image/);
});

test("expiry displays backend statuses without calculating dates or inferring product safety", async () => {
  const cases = [
    ["expired", "Printed date has passed"],
    ["not_expired", "Printed date has not passed"],
    ["expires_today", "Printed date is today"],
    ["expiring_soon", "Printed date is approaching"],
    ["unknown", "Date status could not be determined"]
  ];
  const h = await dashboard({ fetchImpl: () => expiryReply({
    outcome: cases[0][0], date: cases[0][0] === "unknown" ? "2026-12" : "2099-01-20"
  }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const [, label] of [...cases]) {
    h.node('[data-feature="expiry"]').click();
    await settle();
    assert.equal(h.node("#expiry-status").textContent, label);
    assert.doesNotMatch(h.node("#result-announcement").textContent, /safe to|guaranteed/i);
    cases.shift();
  }
  assert.match(h.node("#expiry-date").textContent, /2026-12$/);
});

test("ambiguous, conflicting, missing and invalid dates leave the selected date blank", async () => {
  const fixtures = [
    { outcome: "ambiguous", reason: "ambiguous_format", candidates: [
      {text:"03/04/2027",classification:"expiry", possible_dates:["2027-03-04","2027-04-03"],ocr_confidence:.91}
    ] },
    { outcome: "ambiguous", reason: "conflicting_dates", candidates: [
      {text:"2027-03-04",classification:"expiry", normalized_date:"2027-03-04", possible_dates:[],ocr_confidence:.91},
      {text:"2027-04-03",classification:"expiry", normalized_date:"2027-04-03", possible_dates:[],ocr_confidence:.88}
    ] },
    { outcome: "not_found", reason: "missing_expiry_label", candidates: [
      {text:"2026-01-20",classification:"manufacturing", normalized_date:"2026-01-20", possible_dates:[],ocr_confidence:.94}
    ] },
    { outcome: "not_found", reason: "no_date_found" },
    { outcome: "not_found", reason: "no_readable_text", printed: "" },
    { outcome: "unknown", reason: "invalid_date" }
  ];
  const h = await dashboard({ fetchImpl: () => expiryReply({ date: null, label: null, ...fixtures.shift() }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const [index, state] of ["Date needs clarification","Date needs clarification","No result","No result","No result","Date uncertain"].entries()) {
    h.node('[data-feature="expiry"]').click();
    await settle();
    assert.equal(h.node("#result-state").textContent, state);
    assert.equal(h.node("#expiry-date").hidden, true);
    const candidates = h.node("#expiry-candidate-list").children.map(item => item.textContent);
    if (index === 0) assert.match(candidates[0], /03\/04\/2027.*2027-03-04, 2027-04-03.*91%/);
    if (index === 1) assert.equal(candidates.length, 2);
    if (index === 2) assert.match(candidates[0], /Manufacturing:/);
  }
});

test("voice expiry uses the retained JPEG and speaks one localized result with the original OCR text visible", async () => {
  const printed = "காலாவதி தேதி 20 டிசம்பர் 2026";
  const spoken = "அந்தத் தேதி இன்று.";
  const h = await dashboard({ fetchImpl(_, {body}) {
    assert.equal(body.get("mode"), "expiry");
    assert.equal(body.get("language"), "ta");
    return expiryReply({ printed, spoken, language: "ta", outcome: "expires_today" });
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.change("#speech-output", "ta-IN");
  const s = h.listen();
  s.onresult(finalResult("Check expiry date"));
  s.onend();
  await settle();
  assert.equal(h.spoken.length, 1);
  assert.equal(h.spoken[0].lang, "ta-IN");
  assert.match(h.spoken[0].text, /அந்தத் தேதி இன்று/);
  assert.equal(h.node("#ocr-text").children.map(part => part.textContent).join(""), printed);
  assert.equal(h.node("#result-announcement").textContent, "");
});

test("switching across all four tools aborts incompatible work and expiry profile changes invalidate pending results", async () => {
  const requests = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => requests.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  for (const feature of ["ocr","currency","object","expiry"]) h.node(`[data-feature="${feature}"]`).click();
  assert.deepEqual(requests.map(request => request.body.get("mode")), ["ocr","currency","object","expiry"]);
  h.change("#ocr-profile", "ta");
  assert.ok(requests.every(request => request.signal.aborted));
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
  for (const request of requests) request.resolve(expiryReply());
  await settle();
  assert.equal(h.node("#expiry-result").hidden, true);
});

test("expiry backend failure and cancellation restore controls and retry is explicit", async () => {
  const pending = [];
  const h = await dashboard({ fetchImpl(_, options) {
    return new Promise(resolve => pending.push({ resolve, ...options }));
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node('[data-feature="expiry"]').click();
  pending[0].resolve(expiryReply({ failed: true, spoken: "OCR model unavailable." }));
  await settle();
  assert.match(h.node("#result-announcement").textContent, /OCR model unavailable/);
  assert.equal(pending.length, 1);
  h.node("#result-retry").click();
  h.node("#result-cancel").click();
  assert.equal(pending[1].signal.aborted, true);
  pending[1].resolve(expiryReply());
  await settle();
  assert.equal(h.node("#expiry-result").hidden, true);
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
});

test("best-before month stays month-precise and its backend calculation assumption is preserved", async () => {
  const { expiryResult } = await import("../expiry.mjs");
  const body = await expiryReply({
    outcome: "unknown", date: "2026-12", label: "best_before", reason: "month_precision",
    printed: "BEST BEFORE DECEMBER 2026"
  }).json();
  body.service_result.result.calculation_assumption = "The printed label gives only the month.";
  const result = expiryResult({ body, speechLocale: "en-IN" });
  assert.equal(result.expiry.date, "2026-12");
  assert.equal(result.expiry.label, "Best before");
  assert.equal(result.expiry.assumption, "The printed label gives only the month.");
  assert.equal(result.confidence, undefined);
});

test("expiry voice falls back to the live region if the returned locale has no matching voice", async () => {
  const h = await dashboard({ voices: ["en-IN"], fetchImpl: () =>
    expiryReply({ language: "ta", spoken: "அந்தத் தேதி இன்று.", outcome: "expires_today" }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  await h.run("expiry");
  assert.equal(h.spoken.length, 0);
  assert.match(h.node("#result-announcement").textContent, /அந்தத் தேதி இன்று/);
  assert.equal(h.node("#result-announcement").lang, "ta-IN");
  assert.equal(h.node("#expiry-status").textContent, "Printed date is today");
});

test("a routing clarification keeps the photo available for an explicit choice of analysis tool", async () => {
  const size = { width: 640, height: 480 };
  const spoken = "Please choose one tool.";
  const h = await dashboard({ fetchImpl: (_, {body}) => body.get("mode") === "expiry" ? Response.json({
    status: "clarification_required", mode: "expiry", image: { ...size, format: "JPEG" }, processed_size: size,
    message: spoken, spoken_response: spoken, language: { response: "en" },
    quality: { laplacian_variance: 10, mean_brightness: 90, warnings: [] }, service_result: null,
    clarification: { status: "clarification_required", reason: "conflicting_intents", spoken_response: spoken }
  }) : detectionReply() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  const jpeg = h.jpeg();
  h.node('[data-feature="expiry"]').click();
  await settle();
  assert.equal(h.node("#result-announcement").textContent, spoken);
  assert.equal(h.node("#expiry-result").hidden, true);
  h.node('[data-feature="object"]').click();
  await settle();
  assert.equal(h.jpeg(), jpeg);
  assert.equal(h.node("#object-count").textContent, "3 objects detected");
});

test("result actions suppress repeated requests and automatic narration but allow explicit repeat", async () => {
  let resolve;
  let calls = 0;
  const h = await dashboard({ fetchImpl() {
    calls++;
    return new Promise(done => { resolve = done; });
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node("#speech-automatic").click();
  h.finishSpeech();
  const tool = h.node('[data-feature="object"]');
  tool.click(); tool.click();
  assert.equal(h.node("#result-repeat").getAttribute("aria-disabled"), "true");
  h.node("#result-repeat").click();
  assert.equal(calls, 1);
  resolve(detectionReply());
  await settle();
  assert.equal(h.spoken.length, 2);
  assert.equal(h.node("#result-announcement").textContent, "");
  const details = h.node("#object-list").children;
  h.finishSpeech();
  h.node("#result-repeat").click();
  assert.equal(h.spoken.length, 3);
  assert.equal(h.spoken[2].text, h.spoken[1].text);
  assert.equal(h.node("#object-list").children, details);
});

test("long OCR narration is interruptible and repeated or obsolete segment callbacks cannot advance a newer job", async () => {
  const long = "Library information and printed words. ".repeat(40);
  const h = await dashboard({ fetchImpl: () => ocrReply({ text: long, profile: ["en"] }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  await h.run("ocr");
  assert.ok(h.spoken[0].text.length < long.length);
  const first = h.spoken[0];
  h.finishSpeech();
  assert.equal(h.spoken.length, 2);
  first.onend();
  first.onerror();
  assert.equal(h.spoken.length, 2);
  const second = h.spoken[1];
  h.node("#result-stop").click();
  second.onend();
  assert.equal(h.spoken.length, 2);
  assert.equal(h.engine.speaking, false);
  assert.equal(h.node("#ocr-text").children.map(part => part.textContent).join(""), long);
  h.node("#ocr-read").click();
  assert.equal(h.spoken.length, 3);
  assert.equal(h.spoken[2].text, first.text);
});

test("retake and switching tools stop result playback and obsolete speech errors cannot announce the new result", async () => {
  const h = await dashboard({ fetchImpl: (_, {body}) => body.get("mode") === "ocr"
    ? ocrReply({ text: "Sample page." }) : detectionReply() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  await h.run("object");
  const old = h.spoken.at(-1);
  h.node('[data-feature="ocr"]').click();
  await settle();
  assert.equal(h.engine.speaking, false);
  const announcement = h.node("#result-announcement").textContent;
  old.onerror();
  assert.equal(h.node("#result-announcement").textContent, announcement);
  h.node("#ocr-read").click();
  const read = h.spoken.at(-1);
  assert.equal(h.engine.speaking, true);
  h.node("#camera-retake").click();
  assert.equal(h.engine.speaking, false);
  read.onend(); read.onerror();
  await settle();
  assert.equal(h.node("#ocr-document").hidden, true);
  assert.equal(h.node("#result-announcement").textContent, "");
});

test("failed result speech restores accessible fallback and stops automatic hands-free restart", async () => {
  const h = await dashboard({ fetchImpl: () => detectionReply() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node("#hands-free").checked = true;
  h.node("#hands-free").dispatchEvent(new Event("change"));
  const s = h.listen();
  s.onresult(finalResult("Identify objects"));
  s.onend();
  await settle();
  h.spoken.at(-1).onerror();
  assert.equal(h.engine.speaking, false);
  assert.match(h.node("#result-announcement").textContent, /Backend object response/);
  assert.equal(h.hasTimer(140), false);
  assert.match(h.status(), /Speech playback failed/);
  h.node("#result-repeat").click();
  assert.equal(h.spoken.length, 2);
});

test("ending hands-free during a response blocks old speech and restart callbacks", async () => {
  const h = await dashboard({ fetchImpl: () => detectionReply() });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.node("#hands-free").checked = true;
  h.node("#hands-free").dispatchEvent(new Event("change"));
  const s = h.listen();
  s.onresult(finalResult("Identify objects"));
  s.onend();
  await settle();
  h.node("#voice-stop").click();
  h.finishSpeech();
  assert.equal(h.hasTimer(140), false);
  assert.equal(h.recognizers.length, 1);
});

test("late device voices update visible availability and explicit repeat uses a same-language voice", async () => {
  const voices = ["en-US"];
  const h = await dashboard({ voices, fetchImpl: () => detectionReply({ language: "hi", spoken: "नमस्ते" }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  h.change("#speech-output", "hi-IN");
  await h.run("object");
  assert.equal(h.spoken.length, 0);
  assert.match(h.node("#result-announcement").textContent, /नमस्ते/);
  assert.match(h.node("#speech-voice-availability").textContent, /No matching/);
  voices.push("hi");
  h.engine.dispatchEvent(new Event("voiceschanged"));
  assert.equal(h.node("#speech-voice-availability").textContent, "");
  h.node("#result-repeat").click();
  assert.equal(h.spoken[0].voice.lang, "hi");
  assert.equal(h.spoken[0].lang, "hi-IN");
});

test("unified result actions preserve keyboard focus until the focused action is removed", async () => {
  const h = await dashboard({ fetchImpl: () => ocrReply({ text: "Sample page" }) });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  const select = h.node('[data-feature="ocr"]');
  select.focus();
  select.click();
  await settle();
  assert.equal(h.document.activeElement, select);
  const read = h.node("#ocr-read");
  read.focus();
  h.node("#camera-retake").click();
  assert.equal(h.document.activeElement, h.node("#results-title"));
  h.node("#result-another-tool").click();
  assert.equal(h.document.activeElement, h.node("#features-title"));
  assert.equal(h.node("#result-content").getAttribute("aria-busy"), "false");
});

test("expired session callbacks and pending restart callbacks cannot operate a replacement hands-free session", async () => {
  const { createHandsFreeSession } = await import("../hands-free.mjs");
  const savedSet = globalThis.setTimeout;
  const savedClear = globalThis.clearTimeout;
  const timers = [];
  let timedOut = 0, restarted = 0;
  try {
    globalThis.setTimeout = fn => { timers.push(fn); return timers.length; };
    globalThis.clearTimeout = () => {};
    const hands = createHandsFreeSession({ onTimeout: () => timedOut++, restart: () => restarted++ });
    hands.start(30000);
    hands.schedule();
    hands.end();
    hands.start(30000);
    timers[0](); timers[1]();
    assert.equal(timedOut, 0);
    assert.equal(restarted, 0);
    timers[2]();
    assert.equal(timedOut, 1);
  } finally {
    globalThis.setTimeout = savedSet;
    globalThis.clearTimeout = savedClear;
  }
});

test("the shared result adapter chooses speech or a live announcement for independent result providers", async () => {
  const h = await dashboard();
  h.node("#speech-automatic").click();
  h.finishSpeech();
  h.result({ state: "success", text: "Visible result", spokenText: "Spoken result", speechLocale: "en-IN" });
  assert.equal(h.spoken.at(-1).text, "Spoken result");
  assert.equal(h.node("#result-announcement").textContent, "");
  h.spoken.at(-1).onerror();
  assert.equal(h.node("#result-announcement").textContent, "Visible result");
  h.node("#result-repeat").click();
  assert.equal(h.spoken.at(-1).text, "Spoken result");
});

test("paused onboarding can be resumed without expiring its playback deadline", async () => {
  const h = await dashboard();
  h.node("#onboarding-start").click();
  h.node("#tutorial-play").click();
  const intro = h.spoken.at(-1).text;
  assert.match(intro, /Currency recognition is currently unavailable/);
  const deadline = Math.max(15000, intro.length * 135);
  assert.equal(h.hasTimer(deadline), true);
  h.node("#tutorial-pause").click();
  assert.equal(h.hasTimer(deadline), false);
  h.node("#tutorial-resume").click();
  assert.equal(h.hasTimer(deadline), true);
  h.finishSpeech();
  assert.equal(h.hasTimer(deadline), false);
});

test("every analysis tool presents a routing clarification consistently and retains the image", async () => {
  const size = { width: 640, height: 480 };
  const text = "Please choose a more specific analysis tool.";
  let calls = 0;
  const h = await dashboard({ fetchImpl: (_, { body }) => {
    calls++;
    return Response.json({
      status: "clarification_required", mode: body.get("mode"), image: { ...size, format: "JPEG" }, processed_size: size,
      message: text, spoken_response: text, language: { response: "en" },
      quality: { laplacian_variance: 10, mean_brightness: 90, warnings: [] }, service_result: null,
      clarification: { status: "clarification_required", reason: "conflicting_intents", spoken_response: text }
    });
  } });
  await startDashboardCamera(h);
  await captureDashboardPhoto(h);
  const jpeg = h.jpeg();
  for (const tool of ["object", "ocr", "currency", "expiry"]) {
    h.node(`[data-feature="${tool}"]`).click();
    await settle();
    assert.equal(h.node("#result-state").textContent, "Clarification required");
    assert.equal(h.node("#result-announcement").textContent, text);
    assert.equal(h.node("#result-retry").hidden, true);
    assert.equal(h.jpeg(), jpeg);
  }
  assert.equal(calls, 4);
});
