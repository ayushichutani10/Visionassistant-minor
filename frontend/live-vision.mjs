/**
 * Dedicated Live Vision observer (Phase R4).
 *
 * Periodically samples the live camera preview using adaptive intervals,
 * quality/stability checks, duplicate-frame suppression, single-in-flight
 * backpressure, and meaningful scene-change diffing so blind users receive
 * calm, relevant ambient visual announcements without repetitive chatter.
 */

import {
  AUTO_CAPTURE_DEFAULTS,
  classifyFrameQuality,
  computeFrameDelta,
  evaluateFramePixels
} from "./auto-capture.mjs";

export const LIVE_VISION_DEFAULTS = {
  baseIntervalMs: 4000,
  idleIntervalMs: 7000,
  announcementCooldownMs: 8000,
  duplicateFrameThreshold: 8.5,
  confidentObjectThreshold: 0.65,
  sampleWidth: 64,
  sampleHeight: 48,
  jpegQuality: 0.82
};

const SCENE_COPY = {
  en: {
    changedPrefix: "The scene has changed. ",
    single: label => `I can see ${/^[aeiou]/i.test(label) ? "an" : "a"} ${label}.`,
    pair: (a, b) => `I can see ${/^[aeiou]/i.test(a) ? "an" : "a"} ${a} and ${/^[aeiou]/i.test(b) ? "an" : "a"} ${b}.`,
    multi: (a, b) => `I can see ${/^[aeiou]/i.test(a) ? "an" : "a"} ${a}, ${/^[aeiou]/i.test(b) ? "an" : "a"} ${b}, and other objects.`
  },
  hi: {
    changedPrefix: "दृश्य बदल गया है। ",
    single: label => `मुझे ${label} दिखाई दे रहा है।`,
    pair: (a, b) => `मुझे ${a} और ${b} दिखाई दे रहे हैं।`,
    multi: (a, b) => `मुझे ${a}, ${b} और अन्य वस्तुएँ दिखाई दे रही हैं।`
  },
  ta: {
    changedPrefix: "காட்சி மாறியுள்ளது. ",
    single: label => `${label} தெரிகிறது.`,
    pair: (a, b) => `${a} மற்றும் ${b} தெரிகிறது.`,
    multi: (a, b) => `${a}, ${b} மற்றும் பிற பொருட்கள் தெரிகின்றன.`
  }
};

export function summarizeLiveScene(objects, { language = "en", isChange = false, threshold = 0.65 } = {}) {
  const confident = (Array.isArray(objects) ? objects : [])
    .filter(obj => typeof obj?.label === "string" && Number(obj?.confidence) >= threshold);
  if (!confident.length) return { signature: "", text: "" };

  const uniqueLabels = [...new Set(confident.map(obj => obj.label))].slice(0, 3);
  const signature = [...uniqueLabels].sort().join("|");
  const lang = language.startsWith("hi") ? "hi" : language.startsWith("ta") ? "ta" : "en";
  const copy = SCENE_COPY[lang] ?? SCENE_COPY.en;

  let body;
  if (uniqueLabels.length === 1) body = copy.single(uniqueLabels[0]);
  else if (uniqueLabels.length === 2) body = copy.pair(uniqueLabels[0], uniqueLabels[1]);
  else body = copy.multi(uniqueLabels[0], uniqueLabels[1]);

  return {
    signature,
    labels: uniqueLabels,
    text: isChange ? `${copy.changedPrefix}${body}` : body
  };
}

export function createLiveVision({
  analyzeFrame,
  sampleFrame,
  encodeFrame,
  getLanguage = () => "en",
  canObserve = () => true,
  onAnnouncement,
  onObservation,
  now = () => Date.now(),
  schedule = (fn, ms) => setTimeout(fn, ms),
  cancelSchedule = id => clearTimeout(id),
  config = LIVE_VISION_DEFAULTS
} = {}) {
  const settings = { ...LIVE_VISION_DEFAULTS, ...config };
  let running = false;
  let paused = false;
  let inFlight = false;
  let timerId = null;
  let activeController = null;
  let prevGray = null;
  let lastUploadedGray = null;
  let lastSignature = "";
  let lastAnnouncementAt = -Infinity;
  let unchangedStreak = 0;

  const metrics = {
    framesSampled: 0,
    framesSkippedDuplicate: 0,
    framesSkippedQuality: 0,
    framesSkippedBusy: 0,
    inferencesRun: 0,
    announcementsSpoken: 0,
    lastInferenceMs: 0,
    totalInferenceMs: 0
  };

  function nextIntervalMs() {
    return unchangedStreak >= 2 ? settings.idleIntervalMs : settings.baseIntervalMs;
  }

  function scheduleNext() {
    if (!running) return;
    if (timerId !== null) cancelSchedule(timerId);
    timerId = schedule(() => {
      timerId = null;
      void tick();
    }, nextIntervalMs());
  }

  async function tick() {
    if (!running) return;
    if (paused || inFlight || !canObserve()) {
      metrics.framesSkippedBusy += 1;
      scheduleNext();
      return;
    }

    const imageData = sampleFrame?.(settings.sampleWidth, settings.sampleHeight);
    if (!imageData) {
      scheduleNext();
      return;
    }

    metrics.framesSampled += 1;
    const { brightness, sharpness, gray } = evaluateFramePixels(imageData);
    prevGray = gray;

    // Live Vision ticks are seconds apart, so a pixel difference from the previous
    // tick reflects a scene change rather than hand-shake; gate on brightness & sharpness.
    const quality = classifyFrameQuality(
      { brightness, sharpness, motionDelta: 0 },
      AUTO_CAPTURE_DEFAULTS
    );
    if (!quality.ok) {
      metrics.framesSkippedQuality += 1;
      scheduleNext();
      return;
    }

    // Duplicate-frame suppression: avoid re-uploading unchanged frames.
    if (lastUploadedGray) {
      const uploadDelta = computeFrameDelta(lastUploadedGray, gray);
      if (uploadDelta < settings.duplicateFrameThreshold) {
        metrics.framesSkippedDuplicate += 1;
        unchangedStreak += 1;
        scheduleNext();
        return;
      }
    }

    inFlight = true;
    const controller = new AbortController();
    activeController = controller;
    const startedAt = now();
    try {
      const blob = await encodeFrame(settings.jpegQuality);
      if (!running || paused || controller.signal.aborted) return;

      lastUploadedGray = gray;
      const language = getLanguage();
      const response = await analyzeFrame({ blob, language, signal: controller.signal });
      if (!running || paused || controller.signal.aborted) return;

      const elapsed = Math.max(0, now() - startedAt);
      metrics.inferencesRun += 1;
      metrics.lastInferenceMs = elapsed;
      metrics.totalInferenceMs += elapsed;

      const objects = response?.objects ?? [];
      const isChange = Boolean(lastSignature);
      const summary = summarizeLiveScene(objects, {
        language,
        isChange,
        threshold: settings.confidentObjectThreshold
      });
      onObservation?.({ objects, summary, elapsedMs: elapsed });

      const currentTime = now();
      const sceneChanged = Boolean(summary.signature) && summary.signature !== lastSignature;
      const cooldownElapsed = (currentTime - lastAnnouncementAt) >= settings.announcementCooldownMs;

      if (sceneChanged && cooldownElapsed && canObserve() && !paused) {
        lastSignature = summary.signature;
        lastAnnouncementAt = currentTime;
        unchangedStreak = 0;
        metrics.announcementsSpoken += 1;
        // Prefer localized backend spoken text when scene is confident and concise;
        // fall back to structured summary to avoid reading verbose disclaimers in ambient mode.
        const spokenText = response?.spokenText && !response.uncertain ? response.spokenText : summary.text;
        onAnnouncement?.({
          text: spokenText,
          language,
          signature: summary.signature,
          labels: summary.labels,
          isChange
        });
      } else {
        unchangedStreak += 1;
      }
    } catch {
      // Transient inference errors should not crash Live Vision; retry on next adaptive tick.
    } finally {
      if (activeController === controller) activeController = null;
      inFlight = false;
      if (running) scheduleNext();
    }
  }

  return {
    start() {
      if (running) return;
      running = true;
      paused = false;
      prevGray = null;
      lastUploadedGray = null;
      lastSignature = "";
      unchangedStreak = 0;
      void tick();
    },

    pause() {
      paused = true;
      activeController?.abort("paused");
    },

    resume() {
      if (!running) return;
      paused = false;
      scheduleNext();
    },

    stop() {
      running = false;
      paused = false;
      if (timerId !== null) {
        cancelSchedule(timerId);
        timerId = null;
      }
      activeController?.abort("stopped");
      activeController = null;
      inFlight = false;
      prevGray = null;
      lastUploadedGray = null;
      lastSignature = "";
    },

    triggerTickForTest: () => tick(),
    isRunning: () => running,
    isPaused: () => paused,
    getMetrics: () => ({
      ...metrics,
      avgInferenceMs: metrics.inferencesRun ? Math.round(metrics.totalInferenceMs / metrics.inferencesRun) : 0
    })
  };
}
