import { apiClient } from "./api-client.mjs";

// Matches the backend's uncertainty threshold for the highest detection score.
const LOW_CONFIDENCE = 0.5;
const positions = new Set(["left", "center", "right"]);

function detectionResult({ body, speechLocale }) {
  const service = body.service_result;
  const result = service?.result;
  if (service?.service_name !== "detection" || !Array.isArray(result?.objects) ||
      result.count !== result.objects.length || !result.objects.every(object =>
        typeof object?.label === "string" && object.label.trim() && positions.has(object.position) &&
        Number.isFinite(object.confidence) && object.confidence >= 0 && object.confidence <= 1)) {
    return {
      state: "unavailable",
      text: "The backend returned unexpected object data. Try Retry Analysis."
    };
  }
  return {
    state: result.count === 0 ? "noResult"
      : service.confidence != null && service.confidence < LOW_CONFIDENCE ? "lowConfidence" : "success",
    text: body.spoken_response,
    spokenText: body.spoken_response,
    speechLocale,
    detections: result,
    warnings: body.quality.warnings
  };
}

function failedResult(error) {
  const recovery = {
    timeout: ["timeout", "Object detection took too long. Try Retry Analysis when ready."],
    network: ["networkError", "Could not reach the detection service. Check the connection, then try Retry Analysis."],
    malformed_response: ["unavailable", "The backend returned an unexpected response. Try Retry Analysis."]
  };
  const invalidImage = [400, 413, 415, 422].includes(error?.status);
  const [state, advice] = invalidImage
    ? ["invalidImage", "Retake the photo and try again."]
    : recovery[error?.code] ?? ["unavailable", "Object detection is unavailable. Try Retry Analysis later."];
  const backendMessage = error?.body?.spoken_response ?? error?.body?.detail;
  return {
    state,
    text: [backendMessage, advice].filter(Boolean).join(" "),
    spokenText: error?.body?.spoken_response,
    speechLocale: ({ en: "en-IN", hi: "hi-IN", ta: "ta-IN" })[error?.body?.language?.response],
    warnings: error?.body?.quality?.warnings,
    retryable: !invalidImage
  };
}

function backendLanguage(locale) {
  if (locale === "hi-IN" || locale === "hinglish") return "hi";
  return locale === "ta-IN" ? "ta" : "en";
}

export function setupObjectDetection({ selectedLanguage, narrate, onIdle, deferCapture, stopNarration }) {
  let armed = false;
  let active = null;
  const isSelected = () => activeFeature === "object";

  function publish(result, forceSpeech = false, visualOnly = false) {
    setAnalysisResult({ ...result, feature: "object", managed: true, announce: false });
    const spokenText = withImageWarnings(result.spokenText || result.text, result.warnings);
    const played = !visualOnly && narrate(spokenText, result.speechLocale, forceSpeech);
    if (!played) announceAnalysisResult();
  }

  function cancel({ announce = false, disarm = false } = {}) {
    if (disarm) armed = false;
    const request = active;
    if (request) {
      active = null;
      request.controller.abort();
    }
    stopNarration();
    clearObjectAnalysisResult();
    if (announce && request && isSelected()) {
      publish({
        state: "cancelled", text: "Object detection cancelled. Select Retry Analysis to try again.",
        retry: () => start()
      }, false, true);
    }
    if (request) onIdle();
  }

  function start({ forceSpeech = false, locale = selectedLanguage() } = {}) {
    if (!isSelected() || document.hidden) return;
    armed = true;
    const image = getCapturedCameraImage();
    if (!image) {
      const text = "Take a photo to send it to the object detection service.";
      publish({ state: "noImage", text }, forceSpeech);
      return;
    }
    if (active?.image === image) {
      active.forceSpeech ||= forceSpeech;
      return active.done;
    }
    if (active) cancel();
    stopNarration();
    const request = { controller: new AbortController(), image, forceSpeech };
    active = request;
    publish({ state: "processing", text: "Analyzing the photo for objects." }, false, true);
    request.done = analyze(request, backendLanguage(locale));
    return request.done;
  }

  async function analyze(request, language) {
    const { controller, image } = request;
    let outcome;
    try {
      const response = await apiClient.analyze({ image, mode: "object", language, signal: controller.signal });
      outcome = detectionResult(response);
    } catch (error) {
      if (controller.signal.aborted) return;
      outcome = failedResult(error);
    }
    if (active !== request) return;
    active = null;
    if (isSelected() && getCapturedCameraImage() === image && !document.hidden) {
      const retry = outcome.retryable !== false && ["timeout", "networkError", "unavailable"].includes(outcome.state)
        ? () => start() : null;
      publish({ ...outcome, retry }, request.forceSpeech);
    }
    onIdle();
  }

  document.addEventListener("visionassistant:feature", ({ detail }) => {
    if (detail.feature !== "object") cancel({ disarm: true });
    else if (detail.source === "manual") void start();
  });
  document.addEventListener("visionassistant:image", ({ detail: image }) => {
    // The app has already reset the rendered result for the new image.
    cancel();
    if (image && armed && !deferCapture()) void start();
  });
  document.addEventListener("visionassistant:camera-progress", ({ detail }) => {
    if (detail === "opening" || detail === "previewing") cancel();
  });
  document.addEventListener("visionassistant:analysis-context-ended", () => cancel({ disarm: true }));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) cancel({ disarm: true });
  });
  window.addEventListener("pagehide", () => cancel({ disarm: true }));
  document.querySelector("#result-cancel").addEventListener("click", () => {
    if (active) cancel({ announce: true, disarm: true });
  });

  return {
    start,
    get busy() { return Boolean(active); },
    get armed() { return armed && isSelected(); }
  };
}
