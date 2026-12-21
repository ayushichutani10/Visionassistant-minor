import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  SPEECH_PROVIDER_KINDS,
  createAdapterSpeechInputProvider,
  createBrowserSpeechInputProvider,
  parseDirectVoiceControl
} from "../speech-input.mjs";
import { createObjectTracker } from "../object-tracker.mjs";
import { AWARENESS_MODES, createLiveVision, diffSceneLabels } from "../live-vision.mjs";

const html = await readFile(new URL("../index.html", import.meta.url), "utf8");

test("L4: parseDirectVoiceControl recognizes interruption, rate, and awareness-mode commands across EN/HI/TA", () => {
  assert.equal(parseDirectVoiceControl("Stop assistance").action, "stop_assistance");
  assert.equal(parseDirectVoiceControl("Speak slower").action, "speak_slower");
  assert.equal(parseDirectVoiceControl("Speak faster").action, "speak_faster");
  assert.equal(parseDirectVoiceControl("Quiet mode").action, "mode_quiet");
  assert.equal(parseDirectVoiceControl("Conversational mode").action, "mode_conversational");
  assert.equal(parseDirectVoiceControl("Awareness mode").action, "mode_awareness");
  assert.equal(parseDirectVoiceControl("धीरे बोलो").action, "speak_slower");
  assert.equal(parseDirectVoiceControl("அமைதி பயன்முறை").action, "mode_quiet");
  // Ordinary visual questions are NEVER hijacked by local controls.
  assert.equal(parseDirectVoiceControl("What am I holding in my hand?"), null);
  assert.equal(parseDirectVoiceControl("Is there a stain on this shirt?"), null);
});

test("L4.4: Browser speech input provider declares non-offline transparency and supports pluggable local/wearable adapters", () => {
  const micStates = [];
  const transcripts = [];
  class FakeRec {
    start() {
      this.onstart?.();
      this.onresult?.({
        resultIndex: 0,
        results: [Object.assign([{ transcript: "What colour is it?" }], { isFinal: true })]
      });
      this.onend?.();
    }
    stop() {}
    abort() {}
  }

  const browserProvider = createBrowserSpeechInputProvider({
    RecognitionCtor: FakeRec,
    onMicStateChange: s => micStates.push(s.active)
  });
  assert.equal(browserProvider.kind, SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH);
  assert.equal(browserProvider.isOfflineCapable, false);
  assert.equal(browserProvider.usesVendorService, true);
  assert.equal(browserProvider.start({ lang: "en-IN", onFinalTranscript: t => transcripts.push(t) }), true);
  assert.deepEqual(transcripts, ["What colour is it?"]);
  assert.deepEqual(micStates, [true, false]);

  const whisperAdapter = createAdapterSpeechInputProvider({
    kind: SPEECH_PROVIDER_KINDS.LOCAL_WHISPER,
    isOfflineCapable: true,
    startImpl: ({ onFinalTranscript, onEnd }) => {
      onFinalTranscript?.("Local transcript");
      onEnd?.();
      return true;
    }
  });
  assert.equal(whisperAdapter.isOfflineCapable, true);
  assert.equal(whisperAdapter.usesVendorService, false);
  assert.equal(whisperAdapter.start({ onFinalTranscript: t => transcripts.push(t) }), true);
  assert.equal(transcripts.at(-1), "Local transcript");
});

test("L5.5 & L6.4-L6.5: ObjectTracker tracks conservatively, avoids claiming disappearance outside view, and triggers object search", () => {
  const tracker = createObjectTracker();
  tracker.setSearchTarget("bottle");

  const frame1 = tracker.update(
    [{ label: "bottle", position: "left", confidence: 0.88, bounding_box: { x_min: 40, y_min: 100, x_max: 140, y_max: 320 } }],
    { imageSize: { width: 640, height: 480 }, now: 1000 }
  );
  assert.equal(frame1.tracks.length, 1);
  assert.equal(frame1.events[0].kind, "appeared");
  assert.ok(frame1.searchHit?.message.includes("bottle") && frame1.searchHit?.message.includes("on your left"));

  // Frame 2: bottle shifts slightly (tracked with same ID!).
  const frame2 = tracker.update(
    [{ label: "bottle", position: "center", confidence: 0.90, bounding_box: { x_min: 120, y_min: 100, x_max: 220, y_max: 320 } }],
    { imageSize: { width: 640, height: 480 }, now: 2000 }
  );
  assert.equal(frame2.tracks[0].id, frame1.tracks[0].id);
  assert.equal(frame2.events[0].kind, "moved");

  // Frame 3: bottle not detected -> conservative "outside_view_possible", never asserting disappearance!
  const frame3 = tracker.update([], { imageSize: { width: 640, height: 480 }, now: 3000 });
  assert.equal(frame3.events[0].kind, "outside_view_possible");
  assert.ok(diffSceneLabels(["bottle"], [], "en").text.includes("no longer visible in the camera view"));
});

test("L6.2 & L7.1: LiveVision honors Quiet mode and HTML exposes awareness-mode & evidence provenance metadata", async () => {
  assert.ok(html.includes('id="awareness-mode"'));
  assert.ok(html.includes('id="workspace-evidence-source"'));
  assert.ok(html.includes('id="workspace-frame-id"'));

  const announcements = [];
  const data = new Uint8ClampedArray(64 * 48 * 4);
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < 64; x++) {
      const v = (((x % 4) < 2) ^ ((y % 4) < 2)) ? 185 : 75;
      const i = (y * 64 + x) * 4;
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  const lv = createLiveVision({
    sampleFrame: () => ({ data, width: 64, height: 48 }),
    encodeFrame: async () => new Blob(["jpg"], { type: "image/jpeg" }),
    analyzeFrame: async () => ({ objects: [{ label: "bottle", confidence: 0.9 }] }),
    getAwarenessMode: () => AWARENESS_MODES.QUIET,
    onAnnouncement: a => announcements.push(a),
    schedule: () => 1,
    cancelSchedule: () => {}
  });
  lv.start();
  await new Promise(r => setTimeout(r, 20));
  assert.equal(announcements.length, 0, "Quiet mode must suppress ambient announcements");
  lv.stop();
});
