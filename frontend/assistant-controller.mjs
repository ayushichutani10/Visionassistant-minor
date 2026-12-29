/**
 * Unified Intelligent Assistant State Machine (Phase R3).
 *
 * Orchestrates Start/Stop Assistance, speech synthesis, Live Vision observation,
 * automatic quality-aware frame capture, natural-language conversational agent
 * requests, follow-ups, haptic cues, and accessible recovery in one coherent
 * nonvisual workflow.
 */

import { autoCaptureFrame, guidanceText } from "./auto-capture.mjs";
import { createLiveVision } from "./live-vision.mjs";
import { normalizeSpeechLocale } from "./speech-service.mjs";

export const ASSISTANT_STATES = Object.freeze({
  IDLE: "IDLE",
  STARTING: "STARTING",
  LISTENING: "LISTENING",
  OBSERVING: "OBSERVING",
  UNDERSTANDING: "UNDERSTANDING",
  CAMERA_GUIDANCE: "CAMERA_GUIDANCE",
  CAPTURING: "CAPTURING",
  ANALYZING: "ANALYZING",
  SPEAKING: "SPEAKING",
  FOLLOWUP_LISTENING: "FOLLOWUP_LISTENING",
  PAUSED: "PAUSED",
  RECOVERY: "RECOVERY",
  STOPPED: "STOPPED"
});

const STATE_LABELS = {
  IDLE: "Ready",
  STARTING: "Starting",
  LISTENING: "Listening",
  OBSERVING: "Observing",
  UNDERSTANDING: "Understanding",
  CAMERA_GUIDANCE: "Adjust Camera",
  CAPTURING: "Capturing",
  ANALYZING: "Analyzing",
  SPEAKING: "Speaking",
  FOLLOWUP_LISTENING: "Listening for Follow-up",
  PAUSED: "Paused",
  RECOVERY: "Needs Attention",
  STOPPED: "Stopped"
};

const COPY = {
  en: {
    started: "VisionAssistant is ready. Point your camera or ask a question.",
    startedNoCamera: "VisionAssistant is ready without camera access. You can upload a photo or ask a question.",
    stopped: "VisionAssistant stopped.",
    paused: "Visual observation paused.",
    resumed: "Visual observation resumed.",
    understanding: "Understanding your request.",
    analyzing: "Analyzing.",
    noLastResponse: "There is no previous response to repeat yet.",
    offline: "Could not reach the assistant backend. Please check that the server is running and try again."
  },
  hi: {
    started: "विज़न असिस्टेंट तैयार है। अपना कैमरा दिखाएँ या कोई सवाल पूछें।",
    startedNoCamera: "विज़न असिस्टेंट बिना कैमरे के तैयार है। आप फोटो अपलोड कर सकते हैं या सवाल पूछ सकते हैं।",
    stopped: "विज़न असिस्टेंट बंद हो गया है।",
    paused: "दृश्य अवलोकन रोका गया है।",
    resumed: "दृश्य अवलोकन फिर से शुरू हो गया है।",
    understanding: "आपके अनुरोध को समझा जा रहा है।",
    analyzing: "विश्लेषण हो रहा है।",
    noLastResponse: "दोहराने के लिए अभी कोई पिछला उत्तर नहीं है।",
    offline: "सहायक सर्वर से संपर्क नहीं हो सका। कृपया सर्वर जाँचें और फिर प्रयास करें।"
  },
  ta: {
    started: "விஷன் அசிஸ்டன்ட் தயாராக உள்ளது. கேமராவைக் காட்டுங்கள் அல்லது கேள்வி கேளுங்கள்.",
    startedNoCamera: "கேமரா அனுமதி இல்லாமல் விஷன் அசிஸ்டன்ட் தயாராக உள்ளது. படத்தை பதிவேற்றலாம் அல்லது கேள்வி கேட்கலாம்.",
    stopped: "விஷன் அசிஸ்டன்ட் நிறுத்தப்பட்டது.",
    paused: "காட்சி கவனிப்பு இடைநிறுத்தப்பட்டது.",
    resumed: "காட்சி கவனிப்பு மீண்டும் தொடங்கியது.",
    understanding: "உங்கள் கோரிக்கையைப் புரிந்துகொள்கிறேன்.",
    analyzing: "பகுப்பாய்வு செய்கிறேன்.",
    noLastResponse: "மீண்டும் சொல்ல முந்தைய பதில் எதுவும் இல்லை.",
    offline: "உதவியாளர் சேவையகத்தை அணுக முடியவில்லை. சேவையகம் இயங்குகிறதா எனச் சரிபார்த்து மீண்டும் முயலுங்கள்."
  }
};

function copyFor(lang) {
  const key = lang?.startsWith("hi") ? "hi" : lang?.startsWith("ta") ? "ta" : "en";
  return COPY[key];
}

function vibratePattern(pattern, enabled) {
  if (!enabled) return;
  try {
    globalThis.navigator?.vibrate?.(pattern);
  } catch {
    // Haptics unsupported on this platform.
  }
}

export function createAssistantController({
  agentClient,
  legacyClient,
  speechService,
  startCamera,
  stopCamera,
  isCameraLive,
  getCurrentPhoto,
  getVideoElement,
  sampleFrame,
  encodeFrame,
  getLanguage = () => "en",
  getExplicitLanguage = () => null,
  getOcrProfile = () => "en,hi,ta",
  getLiveVisionVerbosity = () => "changes",
  getAwarenessMode = () => "conversational",
  getWatchObject = () => null,
  isCameraMirrored = () => false,
  useCompanionObserve = () => false,
  isAutoCaptureEnabled = () => true,
  isContinuousListeningEnabled = () => true,
  startConversationalListening,
  stopConversationalListening,
  startFollowupListening,
  isHapticsEnabled = () => true,
  hapticProvider = null,
  onStateChange,
  onReply,
  onLiveObservation,
  onGuidanceResult,
  liveVisionConfig
} = {}) {
  let state = ASSISTANT_STATES.IDLE;
  let active = false;
  let turnController = null;
  let lastAnalyzedPhoto = null;
  let wakeLock = null;
  let followupListenCount = 0;
  let observeSequence = 0;

  function triggerHaptic(eventName, fallbackPattern) {
    if (!isHapticsEnabled()) return;
    if (hapticProvider?.trigger) {
      if (hapticProvider.trigger(eventName)) return;
    }
    if (fallbackPattern) vibratePattern(fallbackPattern, true);
  }

  async function acquireWakeLock() {
    if (wakeLock || typeof globalThis.navigator?.wakeLock?.request !== "function") return;
    try {
      wakeLock = await globalThis.navigator.wakeLock.request("screen");
    } catch {
      wakeLock = null;
    }
  }

  function releaseWakeLock() {
    const lock = wakeLock;
    wakeLock = null;
    if (lock) {
      try { void lock.release(); } catch { /* ignore */ }
    }
  }

  function setState(nextState, detail = "") {
    state = nextState;
    onStateChange?.({
      state,
      label: STATE_LABELS[state] ?? state,
      active,
      detail
    });
  }

  const liveVision = createLiveVision({
    sampleFrame: (w, h) => {
      if (sampleFrame) return sampleFrame(w, h);
      const video = getVideoElement?.();
      if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, w, h);
      return ctx.getImageData(0, 0, w, h);
    },
    encodeFrame: quality => {
      if (encodeFrame) return encodeFrame(quality);
      const video = getVideoElement?.();
      if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return Promise.reject(new Error("Camera frame unavailable."));
      }
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      return new Promise((resolve, reject) => {
        canvas.toBlob(b => (b ? resolve(b) : reject(new Error("Encode failed."))), "image/jpeg", quality);
      });
    },
    getLanguage,
    getVerbosity: getLiveVisionVerbosity,
    getAwarenessMode,
    canObserve: () => active && state === ASSISTANT_STATES.OBSERVING && getAwarenessMode() === "awareness" && !speechService.isSpeaking() && !turnController,
    async analyzeFrame({ blob, language, signal }) {
      const mirrored = Boolean(isCameraMirrored?.());
      const watchObject = getWatchObject?.() ?? null;
      const proactiveEnabled = getAwarenessMode() === "awareness";

      if (useCompanionObserve?.() && typeof agentClient?.observe === "function") {
        try {
          observeSequence += 1;
          const observed = await agentClient.observe({
            image: blob,
            timestampMs: Date.now(),
            sequence: observeSequence,
            proactiveEnabled,
            watchObject,
            mirrored,
            language,
            signal
          });
          if (signal?.aborted || turnController || !active || state !== ASSISTANT_STATES.OBSERVING) {
            return { objects: [], spokenText: "", uncertain: false };
          }
          const objects = observed.objects ?? [];
          const imageSize = observed.image_size ?? null;
          const proactiveNotifications = Array.isArray(observed.proactive_notifications)
            ? observed.proactive_notifications : [];
          if (!observed.stale_rejected && !observed.skipped_duplicate) {
            onLiveObservation?.({
              blob,
              objects,
              imageSize,
              warnings: observed.warnings ?? [],
              proactiveNotifications,
              recommendedNextMs: observed.recommended_next_ms ?? null,
              source: "companion-observe"
            });
          }
          return {
            objects,
            spokenText: proactiveNotifications[0]?.spoken_text ?? observed.summary ?? "",
            uncertain: objects.some(o => Number(o.confidence) < 0.65),
            staleRejected: Boolean(observed.stale_rejected),
            skippedDuplicate: Boolean(observed.skipped_duplicate),
            recommendedNextMs: observed.recommended_next_ms ?? null,
            proactiveNotifications
          };
        } catch (err) {
          if (signal?.aborted) return { objects: [], spokenText: "", uncertain: false };
          // Fall back cleanly to legacy object detection if companion /observe is unavailable.
          if (err?.code !== "agent_disabled" && err?.code !== "http" && err?.code !== "malformed_response") {
            throw err;
          }
        }
      }

      const response = await legacyClient.analyze({
        image: blob,
        mode: "object",
        language,
        signal
      });
      if (signal?.aborted || turnController || !active || state !== ASSISTANT_STATES.OBSERVING) {
        return { objects: [], spokenText: "", uncertain: false };
      }
      const det = response.body?.service_result?.result;
      const objects = det?.objects ?? [];
      const imageSize = det?.image_size ?? null;
      const uncertain = objects.some(o => Number(o.confidence) < 0.65);
      onLiveObservation?.({ blob, objects, imageSize, warnings: response.body?.quality?.warnings ?? [] });
      return {
        objects,
        spokenText: response.body?.spoken_response ?? "",
        uncertain
      };
    },
    onAnnouncement: async ({ text, language }) => {
      if (!active || state !== ASSISTANT_STATES.OBSERVING || turnController || getAwarenessMode() !== "awareness") return;
      onReply?.({ text, language, source: "live-vision", status: "completed" });
      await speechService.speak(text, {
        lang: normalizeSpeechLocale(language),
        priority: "ambient",
        remember: true
      });
    },
    config: liveVisionConfig
  });

  async function startAssistance() {
    if (active) return { started: true, state };
    const lang = getLanguage();
    const strings = copyFor(lang);
    const locale = normalizeSpeechLocale(lang);

    active = true;
    followupListenCount = 0;
    setState(ASSISTANT_STATES.STARTING, strings.started);
    triggerHaptic("listening", 35);
    void acquireWakeLock();

    let cameraReady = Boolean(isCameraLive?.());
    if (!cameraReady && typeof startCamera === "function") {
      try {
        cameraReady = Boolean(await startCamera());
      } catch {
        cameraReady = false;
      }
    }

    if (!active) return { started: false, state };

    const welcome = cameraReady ? strings.started : strings.startedNoCamera;
    onReply?.({ text: welcome, language: lang, source: "system", status: "completed" });
    setState(ASSISTANT_STATES.SPEAKING, welcome);
    await speechService.speak(welcome, { lang: locale, priority: "high", allowRepeat: true, remember: true });

    if (!active) return { started: false, state };

    if (cameraReady) {
      const mode = getAwarenessMode();
      if (mode === "awareness") {
        setState(ASSISTANT_STATES.OBSERVING, "Awareness mode active. Ask any question anytime.");
        liveVision.start();
        if (typeof startConversationalListening === "function" && isContinuousListeningEnabled()) {
          startConversationalListening();
        }
      } else if (typeof startConversationalListening === "function") {
        setState(ASSISTANT_STATES.LISTENING, "Listening. Ask a question about what you are holding or seeing.");
        startConversationalListening();
      } else {
        setState(ASSISTANT_STATES.OBSERVING, "Live Vision active.");
        liveVision.start();
      }
    } else {
      setState(ASSISTANT_STATES.RECOVERY, strings.startedNoCamera);
      if (typeof startConversationalListening === "function") {
        startConversationalListening();
      }
    }
    return { started: true, cameraReady, state };
  }

  async function stopAssistance({ announce = true } = {}) {
    const lang = getLanguage();
    const strings = copyFor(lang);
    const locale = normalizeSpeechLocale(lang);

    active = false;
    followupListenCount = 0;
    turnController?.abort("stopped");
    turnController = null;
    liveVision.stop();
    try { stopConversationalListening?.(); } catch { /* ignore */ }
    speechService.cancel("stopped");
    releaseWakeLock();
    try {
      stopCamera?.();
    } catch {
      // Ignore camera cleanup errors.
    }
    triggerHaptic("stopped", [25, 40, 25]);
    setState(ASSISTANT_STATES.STOPPED, strings.stopped);
    if (announce) {
      onReply?.({ text: strings.stopped, language: lang, source: "system", status: "stopped" });
      await speechService.speak(strings.stopped, { lang: locale, priority: "high", allowRepeat: true, remember: false });
    }
    if (!active) setState(ASSISTANT_STATES.IDLE, "Ready");
    return { stopped: true };
  }

  function pauseObservation() {
    if (!active) return;
    liveVision.pause();
    setState(ASSISTANT_STATES.PAUSED, copyFor(getLanguage()).paused);
  }

  function resumeObservation() {
    if (!active) return;
    if (isCameraLive?.()) {
      setState(ASSISTANT_STATES.OBSERVING, copyFor(getLanguage()).resumed);
      liveVision.resume();
    }
  }

  async function askQuestion(query, { preferFreshCapture = false } = {}) {
    const clean = typeof query === "string" ? query.trim() : "";
    if (!clean) return null;

    const lang = getLanguage();
    const explicitLang = getExplicitLanguage();
    const strings = copyFor(lang);
    const locale = normalizeSpeechLocale(lang);

    liveVision.invalidate();
    liveVision.pause();
    speechService.cancel("new_question");
    turnController?.abort("superseded");
    const controller = new AbortController();
    turnController = controller;

    setState(ASSISTANT_STATES.UNDERSTANDING, strings.understanding);

    try {
      const heldPhoto = getCurrentPhoto?.() ?? null;
      const ocrLanguages = getOcrProfile();
      let reply;

      const sameAnalyzedPhoto =
        heldPhoto &&
        !preferFreshCapture &&
        lastAnalyzedPhoto &&
        lastAnalyzedPhoto.blob === heldPhoto &&
        agentClient.getSessionInfo().active &&
        lastAnalyzedPhoto.sessionId === agentClient.getSessionInfo().sessionId;

      if (heldPhoto && !sameAnalyzedPhoto) {
        setState(ASSISTANT_STATES.ANALYZING, strings.analyzing);
        reply = await agentClient.analyze({
          image: heldPhoto,
          query: clean,
          mode: "auto",
          language: explicitLang,
          acceptLanguage: lang,
          ocrLanguages,
          mirrored: Boolean(isCameraMirrored?.()),
          signal: controller.signal
        });
        lastAnalyzedPhoto = { blob: heldPhoto, sessionId: agentClient.getSessionInfo().sessionId };
      } else {
        reply = await agentClient.followup({
          query: clean,
          mode: "auto",
          language: explicitLang,
          acceptLanguage: lang,
          ocrLanguages,
          signal: controller.signal
        });

        if (reply.result.status === "image_required" && !controller.signal.aborted) {
          // If a photo is held, send it directly; otherwise use quality-aware auto-capture from live camera.
          if (heldPhoto) {
            setState(ASSISTANT_STATES.ANALYZING, strings.analyzing);
            reply = await agentClient.analyze({
              image: heldPhoto,
              query: clean,
              mode: "auto",
              language: explicitLang,
              acceptLanguage: lang,
              ocrLanguages,
              mirrored: Boolean(isCameraMirrored?.()),
              signal: controller.signal
            });
            lastAnalyzedPhoto = { blob: heldPhoto, sessionId: agentClient.getSessionInfo().sessionId };
          } else {
            let cameraReady = Boolean(isCameraLive?.());
            if (!cameraReady && typeof startCamera === "function") {
              setState(ASSISTANT_STATES.CAMERA_GUIDANCE, guidanceText("not_ready", lang));
              cameraReady = Boolean(await startCamera());
            }
            if (cameraReady && isAutoCaptureEnabled() && !controller.signal.aborted) {
              setState(ASSISTANT_STATES.CAPTURING, guidanceText("captured", lang));
              const capture = await autoCaptureFrame({
                video: getVideoElement?.(),
                language: lang,
                signal: controller.signal,
                sampleFrame: sampleFrame ? (_, w, h) => sampleFrame(w, h) : undefined,
                encodeFrame: encodeFrame ? (_, q) => encodeFrame(q) : undefined,
                onGuidance: ({ message }) => {
                  setState(ASSISTANT_STATES.CAMERA_GUIDANCE, message);
                  void speechService.speak(message, { lang: locale, priority: "high", remember: false });
                }
              });
              triggerHaptic("captured", 25);
              setState(ASSISTANT_STATES.ANALYZING, guidanceText("captured", lang));
              reply = await agentClient.analyze({
                image: capture.blob,
                query: clean,
                mode: "auto",
                language: explicitLang,
                acceptLanguage: lang,
                ocrLanguages,
                mirrored: Boolean(isCameraMirrored?.()),
                signal: controller.signal
              });
              lastAnalyzedPhoto = { blob: capture.blob, sessionId: agentClient.getSessionInfo().sessionId };
            }
          }
        }
      }

      if (controller.signal.aborted) return null;

      onReply?.({
        text: reply.result.response_text,
        language: reply.result.language,
        speechLocale: reply.speechLocale,
        speechSegments: reply.speechSegments,
        status: reply.result.status,
        source: "assistant",
        result: reply.result
      });
      setState(ASSISTANT_STATES.SPEAKING, reply.result.response_text);
      triggerHaptic("ready", 40);
      await speechService.speak(reply.speechSegments, {
        lang: reply.speechLocale,
        priority: "high",
        allowRepeat: true,
        remember: true
      });

      if (!controller.signal.aborted) {
        if (active && isContinuousListeningEnabled() && typeof (startFollowupListening ?? startConversationalListening) === "function") {
          followupListenCount += 1;
          setState(ASSISTANT_STATES.FOLLOWUP_LISTENING, "Listening for follow-up.");
          (startFollowupListening ?? startConversationalListening)();
        } else if (active && isCameraLive?.() && getAwarenessMode() === "awareness") {
          followupListenCount = 0;
          setState(ASSISTANT_STATES.OBSERVING, "Observing");
          liveVision.resume();
        } else {
          setState(active ? ASSISTANT_STATES.FOLLOWUP_LISTENING : ASSISTANT_STATES.IDLE, "Ready");
        }
      }
      return reply;
    } catch (error) {
      if (controller.signal.aborted) return null;
      const errMsg = error?.message || strings.offline;
      setState(ASSISTANT_STATES.RECOVERY, errMsg);
      onReply?.({ text: errMsg, language: lang, source: "error", status: "error" });
      await speechService.speak(errMsg, { lang: locale, priority: "high", allowRepeat: true, remember: true });
      if (active && isCameraLive?.()) {
        setState(ASSISTANT_STATES.OBSERVING, "Observing");
        liveVision.resume();
      }
      return null;
    } finally {
      if (turnController === controller) turnController = null;
    }
  }

  async function repeatLastResponse() {
    const res = await speechService.repeatLast();
    if (!res.spoken && res.reason === "no_last_response") {
      const lang = getLanguage();
      await speechService.speak(copyFor(lang).noLastResponse, {
        lang: normalizeSpeechLocale(lang),
        priority: "high",
        allowRepeat: true,
        remember: false
      });
    }
    return res;
  }

  async function checkFraming({ task = "general", includeObjects = true, signal } = {}) {
    if (typeof agentClient?.guidance !== "function") return null;
    const lang = getLanguage();
    const locale = normalizeSpeechLocale(lang);
    let blob = getCurrentPhoto?.() ?? null;
    if (!blob) {
      let cameraReady = Boolean(isCameraLive?.());
      if (!cameraReady && typeof startCamera === "function") {
        cameraReady = Boolean(await startCamera());
      }
      if (!cameraReady) {
        const msg = copyFor(lang).startedNoCamera;
        setState(ASSISTANT_STATES.RECOVERY, msg);
        onReply?.({ text: msg, language: lang, source: "guidance", status: "recovery" });
        await speechService.speak(msg, { lang: locale, priority: "high", allowRepeat: true, remember: true });
        return null;
      }
      if (encodeFrame) {
        blob = await encodeFrame(0.85);
      } else {
        const video = getVideoElement?.();
        if (video && video.readyState >= 2 && video.videoWidth && video.videoHeight) {
          const canvas = document.createElement("canvas");
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
          canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
          blob = await new Promise((resolve, reject) => {
            canvas.toBlob(b => (b ? resolve(b) : reject(new Error("Encode failed."))), "image/jpeg", 0.85);
          });
        }
      }
    }
    if (!blob) return null;
    setState(ASSISTANT_STATES.CAMERA_GUIDANCE, "Checking camera framing…");
    const response = await agentClient.guidance({
      image: blob,
      task,
      includeObjects,
      mirrored: Boolean(isCameraMirrored?.()),
      language: lang,
      signal
    });
    const guidance = response.guidance;
    const hapticEvent = guidance.recommended_haptic || (guidance.capture_ready ? "ready" : "adjust");
    triggerHaptic(hapticEvent, guidance.capture_ready ? 25 : [30, 40, 30]);
    const spoken = guidance.spoken_guidance || (guidance.capture_ready ? "Camera framing looks good." : "Adjust camera framing.");
    onGuidanceResult?.({ blob, guidance, language: lang });
    onReply?.({ text: spoken, language: lang, source: "guidance", status: "completed" });
    await speechService.speak(spoken, { lang: locale, priority: "high", allowRepeat: true, remember: true });
    if (active && isCameraLive?.() && getAwarenessMode() === "awareness") {
      setState(ASSISTANT_STATES.OBSERVING, "Observing");
    } else {
      setState(active ? ASSISTANT_STATES.FOLLOWUP_LISTENING : ASSISTANT_STATES.IDLE, guidance.capture_ready ? "Ready to capture" : "Adjust camera");
    }
    return response;
  }

  return {
    startAssistance,
    stopAssistance,
    pauseObservation,
    resumeObservation,
    askQuestion,
    checkFraming,
    repeatLastResponse,
    getState: () => state,
    isActive: () => active,
    getLiveVisionMetrics: () => liveVision.getMetrics(),
    liveVision
  };
}
