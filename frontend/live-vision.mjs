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
    appeared: label => `${/^[aeiou]/i.test(label) ? "An" : "A"} ${label} is now visible.`,
    disappeared: label => `The ${label} is no longer visible in the camera view.`,
    single: label => `I can see ${/^[aeiou]/i.test(label) ? "an" : "a"} ${label}.`,
    pair: (a, b) => `I can see ${/^[aeiou]/i.test(a) ? "an" : "a"} ${a} and ${/^[aeiou]/i.test(b) ? "an" : "a"} ${b}.`,
    multi: (a, b) => `I can see ${/^[aeiou]/i.test(a) ? "an" : "a"} ${a}, ${/^[aeiou]/i.test(b) ? "an" : "a"} ${b}, and other objects.`
  },
  hi: {
    changedPrefix: "दृश्य बदल गया है। ",
    appeared: label => `अब ${label} दिखाई दे रहा है।`,
    disappeared: label => `${label} अब दिखाई नहीं दे रहा है।`,
    single: label => `मुझे ${label} दिखाई दे रहा है।`,
    pair: (a, b) => `मुझे ${a} और ${b} दिखाई दे रहे हैं।`,
    multi: (a, b) => `मुझे ${a}, ${b} और अन्य वस्तुएँ दिखाई दे रही हैं।`
  },
  ta: {
    changedPrefix: "காட்சி மாறியுள்ளது. ",
    appeared: label => `இப்போது ${label} தெரிகிறது.`,
    disappeared: label => `${label} இப்போது தெரியவில்லை.`,
    single: label => `${label} தெரிகிறது.`,
    pair: (a, b) => `${a} மற்றும் ${b} தெரிகிறது.`,
    multi: (a, b) => `${a}, ${b} மற்றும் பிற பொருட்கள் தெரிகின்றன.`
  }
};

export function diffSceneLabels(previousLabels = [], currentLabels = [], language = "en") {
  const prevSet = new Set(previousLabels);
  const currSet = new Set(currentLabels);
  const appeared = currentLabels.filter(l => !prevSet.has(l));
  const disappeared = previousLabels.filter(l => !currSet.has(l));
  const lang = language.startsWith("hi") ? "hi" : language.startsWith("ta") ? "ta" : "en";
  const copy = SCENE_COPY[lang] ?? SCENE_COPY.en;
  const notes = [];
  if (appeared.length) notes.push(copy.appeared(appeared[0]));
  if (disappeared.length && !appeared.length) notes.push(copy.disappeared(disappeared[0]));
  return { appeared, disappeared, text: notes.join(" ") };
}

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

export const AWARENESS_MODES = Object.freeze({
  QUIET: "quiet",
  CONVERSATIONAL: "conversational",
  AWARENESS: "awareness"
});

export function createLiveVision({
  analyzeFrame,
  sampleFrame,
  encodeFrame,
  getLanguage = () => "en",
  getVerbosity = () => "changes", // "off" | "changes" | "detailed"
  getAwarenessMode = () => AWARENESS_MODES.AWARENESS,
  canObserve = () => true,
  onAnnouncement,
  onObservation,
  now = () => Date.now(),
  schedule = (fn, ms) => setTimeout(fn, ms),
  cancelSchedule = id => clearTimeout(id),
  config = LIVE_VISION_DEFAULTS
} = {}) {
  const settings = { ...LIVE_VISION_DEFAULTS, ...config };
  let awarenessModeOverride = null;
  let running = false;
  let paused = false;
  let inFlight = false;
  let generation = 0;
  let timerId = null;
  let activeController = null;
  let prevGray = null;
  let lastUploadedGray = null;
  let lastSignature = "";
  let lastLabels = [];
  let lastAnnouncementAt = -Infinity;
  let unchangedStreak = 0;
  let consecutiveErrors = 0;
  let recommendedNextMs = null;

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
    if (consecutiveErrors > 0) {
      return Math.min(20_000, settings.baseIntervalMs * Math.pow(2, Math.min(consecutiveErrors, 3)));
    }
    if (Number.isFinite(recommendedNextMs) && recommendedNextMs > 0) {
      return Math.max(1500, Math.min(15_000, Math.round(recommendedNextMs)));
    }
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
    const myGen = generation;
    const controller = new AbortController();
    activeController = controller;
    const startedAt = now();
    try {
      const blob = await encodeFrame(settings.jpegQuality);
      if (!running || paused || controller.signal.aborted || myGen !== generation) return;

      lastUploadedGray = gray;
      const language = getLanguage();
      const response = await analyzeFrame({ blob, language, signal: controller.signal });
      if (!running || paused || controller.signal.aborted || myGen !== generation) return;

      const elapsed = Math.max(0, now() - startedAt);
      metrics.inferencesRun += 1;
      metrics.lastInferenceMs = elapsed;
      metrics.totalInferenceMs += elapsed;

      consecutiveErrors = 0;
      if (Number.isFinite(response?.recommendedNextMs) && response.recommendedNextMs > 0) {
        recommendedNextMs = response.recommendedNextMs;
      } else {
        recommendedNextMs = null;
      }

      if (response?.staleRejected) {
        return;
      }
      if (response?.skippedDuplicate) {
        metrics.framesSkippedDuplicate += 1;
        unchangedStreak += 1;
        return;
      }

      const objects = response?.objects ?? [];
      const verbosity = getVerbosity();
      const isChange = Boolean(lastSignature);
      const summary = summarizeLiveScene(objects, {
        language,
        isChange,
        threshold: settings.confidentObjectThreshold
      });
      const diff = diffSceneLabels(lastLabels, summary.labels ?? [], language);
      onObservation?.({ objects, summary, diff, elapsedMs: elapsed, proactiveNotifications: response?.proactiveNotifications ?? [] });

      const currentTime = now();
      const activeMode = awarenessModeOverride ?? getAwarenessMode();
      const backendNotifications = Array.isArray(response?.proactiveNotifications)
        ? response.proactiveNotifications.filter(n => typeof n?.spoken_text === "string" && n.spoken_text.trim())
        : [];
      const cooldownElapsed = (currentTime - lastAnnouncementAt) >= settings.announcementCooldownMs;

      if (activeMode === AWARENESS_MODES.AWARENESS && verbosity !== "off" && backendNotifications.length && cooldownElapsed && canObserve() && !paused && myGen === generation) {
        const topNotice = backendNotifications[0];
        lastSignature = summary.signature || lastSignature;
        lastLabels = summary.labels ?? lastLabels;
        lastAnnouncementAt = currentTime;
        unchangedStreak = 0;
        metrics.announcementsSpoken += 1;
        onAnnouncement?.({
          text: topNotice.spoken_text.trim(),
          language,
          signature: lastSignature,
          labels: lastLabels,
          appeared: diff.appeared,
          disappeared: diff.disappeared,
          isChange: true,
          proactiveKind: topNotice.kind ?? "event"
        });
        return;
      }

      const sceneChanged = summary.signature !== lastSignature && (Boolean(summary.signature) || lastLabels.length > 0);

      // Only proactive Awareness mode emits unsolicited ambient scene announcements.
      // Quiet and Conversational modes prioritize direct user questions without passive chatter.
      if (activeMode === AWARENESS_MODES.AWARENESS && verbosity !== "off" && sceneChanged && cooldownElapsed && canObserve() && !paused && myGen === generation) {
        const hadLabels = lastLabels.length > 0;
        lastSignature = summary.signature;
        lastLabels = summary.labels ?? [];
        lastAnnouncementAt = currentTime;
        unchangedStreak = 0;
        let spokenText = "";
        if (!summary.signature && hadLabels && diff.text) {
          spokenText = diff.text;
        } else if (verbosity === "detailed" && response?.spokenText && !response.uncertain) {
          spokenText = response.spokenText;
        } else if (summary.text) {
          spokenText = response?.spokenText && !response.uncertain ? response.spokenText : summary.text;
        }
        if (spokenText) {
          metrics.announcementsSpoken += 1;
          onAnnouncement?.({
            text: spokenText,
            language,
            signature: summary.signature,
            labels: lastLabels,
            appeared: diff.appeared,
            disappeared: diff.disappeared,
            isChange
          });
        }
      } else {
        unchangedStreak += 1;
      }
    } catch {
      consecutiveErrors += 1;
      // Transient inference/network errors back off cleanly without crashing Live Vision.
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
      lastLabels = [];
      unchangedStreak = 0;
      consecutiveErrors = 0;
      recommendedNextMs = null;
      void tick();
    },

    pause() {
      paused = true;
      generation += 1;
      activeController?.abort("paused");
    },

    invalidate() {
      generation += 1;
      activeController?.abort("superseded_by_user");
    },

    resume() {
      if (!running) return;
      paused = false;
      scheduleNext();
    },

    stop() {
      running = false;
      paused = false;
      generation += 1;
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
      lastLabels = [];
      consecutiveErrors = 0;
      recommendedNextMs = null;
    },

    setAwarenessMode(mode) {
      if (Object.values(AWARENESS_MODES).includes(mode)) {
        awarenessModeOverride = mode;
      }
    },

    getAwarenessMode: () => awarenessModeOverride ?? getAwarenessMode(),

    triggerTickForTest: () => tick(),
    isRunning: () => running,
    isPaused: () => paused,
    getMetrics: () => ({
      ...metrics,
      avgInferenceMs: metrics.inferencesRun ? Math.round(metrics.totalInferenceMs / metrics.inferencesRun) : 0
    })
  };
}
