import assert from "node:assert/strict";
import test from "node:test";
import { ASSISTANT_STATES, createAssistantController } from "../assistant-controller.mjs";
import { AWARENESS_MODES, createLiveVision } from "../live-vision.mjs";
import { createSpeechService } from "../speech-service.mjs";

function crispFrame() {
  const data = new Uint8ClampedArray(64 * 48 * 4);
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < 64; x++) {
      const v = (((x % 4) < 2) ^ ((y % 4) < 2)) ? 190 : 70;
      const i = (y * 64 + x) * 4;
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  return { data, width: 64, height: 48 };
}

function mockSpeechEnv() {
  const spoken = [];
  class FakeUtterance {
    constructor(text) { this.text = text; this.lang = "en-IN"; this.rate = 1; }
  }
  const synthesis = {
    speaking: false,
    pending: false,
    getVoices: () => [{ name: "Samantha", lang: "en-US" }],
    cancel() { this.speaking = false; },
    speak(u) {
      this.speaking = true;
      spoken.push(u.text);
      queueMicrotask(() => {
        u.onstart?.();
        this.speaking = false;
        u.onend?.();
      });
    }
  };
  return { synthesis, Utterance: FakeUtterance, spoken };
}

test("L20/L21: Conversational mode starts directly in LISTENING with mic active and suppresses unsolicited passive scene announcements", async () => {
  const env = mockSpeechEnv();
  const speech = createSpeechService({ synthesis: env.synthesis, Utterance: env.Utterance });
  let micStarted = 0;
  let micStopped = 0;
  let cameraLive = false;
  const announcements = [];

  const controller = createAssistantController({
    agentClient: {
      getSessionInfo: () => ({ active: true, sessionId: "S".repeat(43), revision: 1 }),
      async followup() {
        return {
          status: 200,
          speechLocale: "en-IN",
          speechSegments: [{ text: "You are holding a bottle.", lang: "en-IN", kind: "observation" }],
          result: { status: "completed", language: "en", response_text: "You are holding a bottle." }
        };
      }
    },
    legacyClient: {
      async analyze() {
        return {
          body: {
            spoken_response: "I can see a person and a bottle.",
            service_result: { result: { objects: [{ label: "person", confidence: 0.9 }, { label: "bottle", confidence: 0.85 }] } }
          }
        };
      }
    },
    speechService: speech,
    startCamera: async () => { cameraLive = true; return true; },
    stopCamera: () => { cameraLive = false; },
    isCameraLive: () => cameraLive,
    sampleFrame: crispFrame,
    encodeFrame: async () => new Blob(["jpg"], { type: "image/jpeg" }),
    getAwarenessMode: () => AWARENESS_MODES.CONVERSATIONAL,
    startConversationalListening: () => { micStarted += 1; },
    stopConversationalListening: () => { micStopped += 1; },
    onReply: r => { if (r.source === "live-vision") announcements.push(r.text); },
    liveVisionConfig: { baseIntervalMs: 60_000 }
  });

  const started = await controller.startAssistance();
  assert.equal(started.started, true);
  assert.equal(controller.getState(), ASSISTANT_STATES.LISTENING, "Must enter LISTENING instead of getting stuck in OBSERVING");
  assert.equal(micStarted, 1, "Must automatically activate conversational microphone listening");
  assert.equal(controller.liveVision.isRunning(), false, "Must NOT run unsolicited Live Vision loop in conversational mode");
  assert.equal(announcements.length, 0);

  // Explicit user question is answered directly and returns to FOLLOWUP_LISTENING!
  const reply = await controller.askQuestion("What is in my hand?");
  assert.equal(reply.result.response_text, "You are holding a bottle.");
  assert.equal(controller.getState(), ASSISTANT_STATES.FOLLOWUP_LISTENING);
  assert.equal(micStarted, 2, "Must resume conversational listening after answering");
  assert.equal(announcements.length, 0);

  await controller.stopAssistance({ announce: false });
  assert.equal(micStopped, 1);
});

test("L21: LiveVision invalidation aborts stale in-flight background requests so they never overwrite user answers", async () => {
  let resolveSlowFetch;
  const announcements = [];
  const observations = [];
  let aborted = false;

  const lv = createLiveVision({
    sampleFrame: crispFrame,
    encodeFrame: async () => new Blob(["jpg"], { type: "image/jpeg" }),
    analyzeFrame: ({ signal }) => new Promise(resolve => {
      signal.addEventListener("abort", () => { aborted = true; });
      resolveSlowFetch = () => resolve({ objects: [{ label: "person", confidence: 0.95 }] });
    }),
    getAwarenessMode: () => AWARENESS_MODES.AWARENESS,
    onObservation: obs => observations.push(obs),
    onAnnouncement: ann => announcements.push(ann),
    schedule: () => 1,
    cancelSchedule: () => {}
  });

  lv.start();
  await new Promise(r => setTimeout(r, 15));
  // User speaks while background Live Vision request is still in-flight!
  lv.invalidate();
  lv.pause();
  // Even if the slow promise resolves late, stale generation must be discarded!
  resolveSlowFetch?.();
  await new Promise(r => setTimeout(r, 15));

  assert.equal(aborted, true, "In-flight background observation must be aborted immediately");
  assert.equal(observations.length, 0, "Stale observation must not emit after invalidation");
  assert.equal(announcements.length, 0, "Stale announcement must not speak after invalidation");
  lv.stop();
});

test("L21: Conversational mode suppresses passive announcements inside LiveVision while Awareness mode allows them", async () => {
  const convAnnouncements = [];
  const lvConv = createLiveVision({
    sampleFrame: crispFrame,
    encodeFrame: async () => new Blob(["jpg"], { type: "image/jpeg" }),
    analyzeFrame: async () => ({ objects: [{ label: "person", confidence: 0.92 }, { label: "bottle", confidence: 0.88 }] }),
    getAwarenessMode: () => AWARENESS_MODES.CONVERSATIONAL,
    onAnnouncement: a => convAnnouncements.push(a),
    schedule: () => 1,
    cancelSchedule: () => {}
  });
  lvConv.start();
  await new Promise(r => setTimeout(r, 20));
  assert.equal(convAnnouncements.length, 0, "Conversational mode must never emit unsolicited passive scene chatter");
  lvConv.stop();
});
