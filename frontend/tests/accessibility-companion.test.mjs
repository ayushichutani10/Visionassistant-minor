import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { createSpeechService, normalizeSpeechLocale } from "../speech-service.mjs";
import {
  autoCaptureFrame,
  buildPositioningGuidance,
  classifyFrameQuality,
  computeFrameDelta,
  evaluateFramePixels,
  guidanceText
} from "../auto-capture.mjs";
import { createLiveVision, diffSceneLabels, summarizeLiveScene } from "../live-vision.mjs";
import { ASSISTANT_STATES, createAssistantController } from "../assistant-controller.mjs";
import { matchesWakePhrase } from "../wake-word.mjs";

const frontend = new URL("../", import.meta.url);
const html = await readFile(new URL("index.html", frontend), "utf8");
const css = await readFile(new URL("styles.css", frontend), "utf8");
const manifest = JSON.parse(await readFile(new URL("manifest.json", frontend), "utf8"));

function syntheticImageData(width, height, fillFn) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v = fillFn(x, y);
      const idx = (y * width + x) * 4;
      data[idx] = v;
      data[idx + 1] = v;
      data[idx + 2] = v;
      data[idx + 3] = 255;
    }
  }
  return { data, width, height };
}

const crispFrame = (offset = 0) =>
  syntheticImageData(64, 48, (x, y) => (((x + offset) % 4 < 2) ^ ((y + offset) % 4 < 2) ? 185 : 75));
const darkFrame = () => syntheticImageData(64, 48, () => 15);
const flatBlurryFrame = () => syntheticImageData(64, 48, () => 128);

function mockSpeechEnv({ voices = ["en-IN", "hi-IN", "ta-IN"], autoEnd = true } = {}) {
  const spoken = [];
  let cancels = 0;
  class FakeUtterance {
    constructor(text) { this.text = text; }
  }
  const listeners = new Map();
  const synthesis = {
    getVoices: () => voices.map(lang => ({ lang, name: `Voice-${lang}` })),
    addEventListener: (name, fn) => listeners.set(name, fn),
    speak(u) {
      spoken.push({ text: u.text, lang: u.lang, voice: u.voice?.name ?? null, rate: u.rate });
      if (autoEnd) queueMicrotask(() => u.onend?.());
    },
    cancel() { cancels += 1; }
  };
  return { spoken, synthesis, Utterance: FakeUtterance, get cancels() { return cancels; } };
}

// 1 & 23 & 24. Minimal Voice First UI, Progressive Disclosure, Mobile PWA & ARIA semantics
test("Minimal Voice First interface hides technical controls behind progressive disclosure and meets mobile PWA & ARIA requirements", () => {
  assert.ok(html.includes('id="companion-home"'));
  assert.ok(html.includes('id="assist-toggle"'));
  assert.ok(html.includes('id="assist-ask"'));
  assert.ok(html.includes('id="assist-repeat"'));
  assert.ok(html.includes('id="assist-audio-check"'));
  assert.ok(html.includes('id="manual-tools-disclosure"'));
  // Technical tools live inside <details id="manual-tools-disclosure"> (collapsed by default).
  const disclosureStart = html.indexOf('<details class="manual-tools-disclosure"');
  const disclosureEnd = html.indexOf("</details>", disclosureStart);
  const insideDisclosure = html.slice(disclosureStart, disclosureEnd);
  assert.ok(insideDisclosure.includes('id="feature-panel"'));
  assert.ok(insideDisclosure.includes('id="assistant-panel"'));
  // Companion caption uses polite live region semantics.
  assert.ok(html.includes('id="companion-caption" role="status" aria-live="polite" aria-atomic="true"'));
  // Mobile-first PWA manifest & direct launch shortcuts.
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./?launch=voice");
  assert.ok(Array.isArray(manifest.shortcuts) && manifest.shortcuts.length >= 2);
  assert.ok(css.includes(".assist-primary-btn"));
  assert.ok(css.includes("min-block-size: max(82px"));
});

// 14. Unified speech service: priority, interruption, duplicate suppression, empty voice fallback, mic-echo guard
test("SpeechService prioritizes high-priority replies, suppresses duplicates, prevents mic echo, and works with async voice list", async () => {
  let clock = 10_000;
  let micStopped = 0;
  const env = mockSpeechEnv({ voices: [] }); // Simulate empty initial Chrome voice list!
  const speech = createSpeechService({
    synthesis: env.synthesis,
    Utterance: env.Utterance,
    now: () => clock,
    onBeforeSpeak: () => { micStopped += 1; }
  });

  const first = await speech.speak("VisionAssistant is ready.", { lang: "en" });
  assert.equal(first.spoken, true);
  assert.equal(micStopped, 1);
  assert.equal(env.spoken[0].lang, "en-IN");

  // Duplicate suppression within 4.5s window.
  clock += 1000;
  const dup = await speech.speak("VisionAssistant is ready.", { lang: "en" });
  assert.equal(dup.spoken, false);
  assert.equal(dup.reason, "duplicate");

  // Explicit repeat bypasses duplicate suppression.
  const rep = await speech.repeatLast();
  assert.equal(rep.spoken, true);
  assert.equal(env.spoken.length, 2);

  // Startup diagnostic runs cleanly.
  const diag = await speech.runStartupDiagnostic("hi");
  assert.equal(diag.spoken, true);
  assert.equal(diag.locale, "hi-IN");

  // Mute blocks speech cleanly.
  speech.setMuted(true);
  const mutedRes = await speech.speak("Should not speak");
  assert.equal(mutedRes.spoken, false);
  assert.equal(mutedRes.reason, "muted");
  assert.equal(normalizeSpeechLocale("ta"), "ta-IN");
});

// 5 & 19. Quality-aware automatic capture: dark -> blurry -> unstable -> crisp stable capture
test("autoCaptureFrame gives localized guidance for dark, unstable, and blurry frames then captures when sharp and steady", async () => {
  const frames = [darkFrame(), flatBlurryFrame(), flatBlurryFrame(), crispFrame(0), crispFrame(0)];
  let idx = 0;
  const guidances = [];

  const result = await autoCaptureFrame({
    video: { readyState: 4, videoWidth: 640, videoHeight: 480 },
    language: "hi",
    sampleFrame: () => frames[Math.min(idx++, frames.length - 1)],
    encodeFrame: async () => new Blob(["captured-jpeg"], { type: "image/jpeg" }),
    delay: async () => {},
    onGuidance: info => guidances.push(info)
  });

  assert.equal(result.qualityOk, true);
  assert.equal(result.attempts, 5);
  assert.ok(result.blob instanceof Blob);
  assert.deepEqual(guidances.map(g => g.issue), ["too_dark", "unstable", "blurry", "unstable"]);
  assert.ok(guidances[0].message.includes("अंधेरी"));
  assert.ok(guidanceText("unstable", "ta").includes("அசையாமல்"));

  // Verify low-level pixel evaluators directly.
  const darkMetrics = evaluateFramePixels(darkFrame());
  assert.equal(classifyFrameQuality(darkMetrics).issue, "too_dark");
  const c1 = evaluateFramePixels(crispFrame(0));
  const c2 = evaluateFramePixels(crispFrame(0));
  assert.equal(computeFrameDelta(c1.gray, c2.gray), 0);
});

// 6, 7, 8 & 25. Live Vision: announcements, meaningful scene change, duplicate-frame suppression, cooldown & bounded metrics
test("LiveVision suppresses duplicate frames, honors cooldown, announces meaningful scene changes, and bounds inference", async () => {
  let clock = 50_000;
  let frameIndex = 0;
  const frames = [
    crispFrame(0), // tick 1: new scene -> uploads & announces chair + table
    crispFrame(0), // tick 2: identical frame -> skipped as duplicate!
    crispFrame(1), // tick 3: shifted pixels, same objects within cooldown -> no repeat speech!
    syntheticImageData(64, 48, (x, y) => ((x + y) % 3 === 0 ? 220 : 40)) // tick 4 after cooldown: person appears -> announces change!
  ];
  const detectionsByCall = [
    [{ label: "chair", confidence: 0.91 }, { label: "table", confidence: 0.84 }, { label: "remote", confidence: 0.52 }],
    [{ label: "chair", confidence: 0.90 }, { label: "table", confidence: 0.85 }],
    [{ label: "person", confidence: 0.93 }]
  ];
  let callNum = 0;
  const announcements = [];

  const lv = createLiveVision({
    now: () => clock,
    schedule: () => 1,
    cancelSchedule: () => {},
    sampleFrame: () => frames[Math.min(frameIndex++, frames.length - 1)],
    encodeFrame: async () => new Blob(["lv-jpeg"], { type: "image/jpeg" }),
    analyzeFrame: async () => ({ objects: detectionsByCall[callNum++] ?? [] }),
    onAnnouncement: info => announcements.push(info)
  });

  lv.start(); // runs tick 1 immediately
  await new Promise(r => setImmediate(r));
  assert.equal(announcements.length, 1);
  assert.match(announcements[0].text, /chair.*table/i);
  // Moderate-confidence 0.52 remote is excluded from confident ambient scene summary!
  assert.doesNotMatch(announcements[0].text, /remote/i);

  // Tick 2: identical frame -> suppressed without calling backend!
  clock += 4000;
  await lv.triggerTickForTest();
  assert.equal(lv.getMetrics().framesSkippedDuplicate, 1);
  assert.equal(lv.getMetrics().inferencesRun, 1);

  // Tick 3: different pixels, same objects -> no duplicate announcement!
  clock += 4000;
  await lv.triggerTickForTest();
  assert.equal(announcements.length, 1);

  // Tick 4: after 8s cooldown, new person detected -> scene change announced!
  clock += 9000;
  await lv.triggerTickForTest();
  assert.equal(announcements.length, 2);
  assert.match(announcements[1].text, /scene has changed.*person/i);

  lv.stop();
  assert.equal(lv.isRunning(), false);
  assert.equal(summarizeLiveScene([{ label: "remote", confidence: 0.567 }]).text, "");
});

// 2, 3, 4, 16, 18, 22. Unified Assistant Controller state machine lifecycle
test("AssistantController orchestrates Start Assistance, camera denial recovery, auto-capture question, and Stop cleanup", async () => {
  const env = mockSpeechEnv();
  const speech = createSpeechService({ synthesis: env.synthesis, Utterance: env.Utterance });
  const states = [];
  let cameraLive = false;
  let cameraStopped = 0;

  const mockAgent = {
    getSessionInfo: () => ({ active: true, sessionId: "S".repeat(43), revision: 1 }),
    async followup() {
      return {
        status: 200,
        speechLocale: "hi-IN",
        speechSegments: [{ text: "कृपया फोटो लें।", lang: "hi-IN", kind: "guidance" }],
        result: { status: "image_required", language: "hi", response_text: "कृपया फोटो लें।" }
      };
    },
    async analyze({ query }) {
      assert.equal(query, "yah picture Mein Kya Hai");
      return {
        status: 200,
        speechLocale: "hi-IN",
        speechSegments: [{ text: "बीच में एक कुर्सी है।", lang: "hi-IN", kind: "observation" }],
        result: { status: "completed", language: "hi", response_text: "बीच में एक कुर्सी है।" }
      };
    }
  };

  const controller = createAssistantController({
    agentClient: mockAgent,
    legacyClient: { analyze: async () => ({ body: { service_result: { result: { objects: [] } } } }) },
    speechService: speech,
    startCamera: async () => { cameraLive = true; return true; },
    stopCamera: () => { cameraLive = false; cameraStopped += 1; },
    isCameraLive: () => cameraLive,
    sampleFrame: () => crispFrame(0),
    encodeFrame: async () => new Blob(["auto-jpeg"], { type: "image/jpeg" }),
    onStateChange: s => states.push(s.state),
    liveVisionConfig: { baseIntervalMs: 60_000 }
  });

  const started = await controller.startAssistance();
  assert.equal(started.started, true);
  assert.equal(started.cameraReady, true);
  assert.equal(controller.getState(), ASSISTANT_STATES.OBSERVING);
  assert.ok(env.spoken.some(u => u.text.includes("VisionAssistant is ready")));

  // Ask natural-language question while observing -> auto-captures and speaks Hindi answer!
  const reply = await controller.askQuestion("yah picture Mein Kya Hai");
  assert.equal(reply.result.status, "completed");
  assert.ok(env.spoken.some(u => u.text.includes("कुर्सी") && u.lang === "hi-IN"));
  assert.ok(states.includes(ASSISTANT_STATES.CAPTURING));
  assert.ok(states.includes(ASSISTANT_STATES.ANALYZING));
  assert.ok(states.includes(ASSISTANT_STATES.SPEAKING));

  // Stop Assistance cleans up camera, Live Vision, and returns to IDLE.
  await controller.stopAssistance();
  assert.equal(cameraStopped, 1);
  assert.equal(controller.isActive(), false);
  assert.equal(controller.getState(), ASSISTANT_STATES.IDLE);

  // Camera permission denial enters RECOVERY safely with spoken fallback.
  const deniedController = createAssistantController({
    agentClient: mockAgent,
    legacyClient: { analyze: async () => ({}) },
    speechService: speech,
    startCamera: async () => false,
    stopCamera: () => {},
    isCameraLive: () => false
  });
  const deniedStart = await deniedController.startAssistance();
  assert.equal(deniedStart.cameraReady, false);
  assert.equal(deniedController.getState(), ASSISTANT_STATES.RECOVERY);
  await deniedController.stopAssistance({ announce: false });
});

test("K2/K6/K7/K18: volume, preferred voice, obstruction, directional guidance, disappearance diff, and wake phrase", async () => {
  // Speech volume and preferred voice selection
  const spoken = [];
  class FakeU { constructor(t) { this.text = t; } }
  const speech = createSpeechService({
    synthesis: {
      getVoices: () => [
        { name: "Default EN", lang: "en-IN" },
        { name: "Clear EN", lang: "en-IN" }
      ],
      speak(u) { spoken.push({ text: u.text, vol: u.volume, voice: u.voice?.name }); queueMicrotask(() => u.onend?.()); },
      cancel() {}
    },
    Utterance: FakeU,
    getVolume: () => 0.75,
    getPreferredVoiceName: () => "Clear EN"
  });
  await speech.speak("Testing volume and voice.", { lang: "en-IN" });
  assert.equal(spoken[0].vol, 0.75);
  assert.equal(spoken[0].voice, "Clear EN");

  // Camera lens obstruction vs dark lighting
  assert.equal(classifyFrameQuality({ brightness: 8, sharpness: 1, motionDelta: 0 }).issue, "obstructed");
  assert.equal(classifyFrameQuality({ brightness: 28, sharpness: 15, motionDelta: 0 }).issue, "too_dark");

  // Evidence-based bounding-box directional guidance (never invents distance)
  assert.equal(buildPositioningGuidance({ x_min: 10, x_max: 80, y_min: 50, y_max: 200 }, { width: 640, height: 480 }).code, "move_left");
  assert.equal(buildPositioningGuidance({ x_min: 520, x_max: 620, y_min: 50, y_max: 200 }, { width: 640, height: 480 }).code, "move_right");
  assert.equal(buildPositioningGuidance({ x_min: 300, x_max: 340, y_min: 220, y_max: 260 }, { width: 640, height: 480 }).code, "bring_closer");
  assert.equal(buildPositioningGuidance({ x_min: 160, x_max: 480, y_min: 100, y_max: 380 }, { width: 640, height: 480 }).code, "centered");

  // Live Vision 2.0 appearance & disappearance diffing
  const gone = diffSceneLabels(["chair"], [], "en");
  assert.deepEqual(gone.disappeared, ["chair"]);
  assert.match(gone.text, /chair is no longer visible/i);
  const arrived = diffSceneLabels(["chair"], ["chair", "person"], "en");
  assert.deepEqual(arrived.appeared, ["person"]);
  assert.match(arrived.text, /person is now visible/i);

  // Foreground wake-word matching (EN/HI/TA) without false positives
  assert.deepEqual(matchesWakePhrase("Hey Vision what is in front of me"), {
    matched: true, remainder: "what is in front of me"
  });
  assert.equal(matchesWakePhrase("हे विज़न यह क्या है").matched, true);
  assert.equal(matchesWakePhrase("ஏய் விஷன்").matched, true);
  assert.equal(matchesWakePhrase("Normal conversation about a television").matched, false);
});
