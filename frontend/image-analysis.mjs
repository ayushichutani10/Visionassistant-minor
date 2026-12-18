import { apiClient } from "./api-client.mjs";
import { detectionResult } from "./object-detection.mjs";
import { ocrResult } from "./ocr.mjs";
import { expiryResult } from "./expiry.mjs";
import { currencyResult } from "./currency.mjs";

const workflows = {
  object: { label: "Object detection", target: "objects", parse: detectionResult },
  ocr: { label: "Text recognition", target: "text", parse: ocrResult },
  currency: { label: "Currency recognition", target: "currency", parse: currencyResult },
  expiry: { label: "Expiry date detection", target: "printed expiry dates", parse: expiryResult }
};
const currencyRecovery = {
  en: ["Choose another tool.", "Choose another tool or try Retry Analysis later."],
  hi: ["कोई दूसरा टूल चुनें।", "कोई दूसरा टूल चुनें या बाद में फिर से विश्लेषण करें।"],
  ta: ["வேறொரு கருவியைத் தேர்ந்தெடுக்கவும்.", "வேறொரு கருவியைத் தேர்ந்தெடுக்கவும் அல்லது பின்னர் மீண்டும் முயற்சிக்கவும்."]
};
const localizedRecovery = {
  hi: {
    timeout: "विश्लेषण में अधिक समय लगा। फिर से विश्लेषण करने का विकल्प चुनें।",
    networkError: "सेवा से संपर्क नहीं हो सका। कनेक्शन जाँचें और फिर प्रयास करें।",
    invalidImage: "फिर से फ़ोटो लें और प्रयास करें।",
    unavailable: "सेवा उपलब्ध नहीं है। बाद में फिर से विश्लेषण करें।"
  },
  ta: {
    timeout: "பகுப்பாய்வு அதிக நேரம் எடுத்தது. மீண்டும் பகுப்பாய்வு செய்யவும்.",
    networkError: "சேவையை அணுக முடியவில்லை. இணைப்பைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்.",
    invalidImage: "மீண்டும் படம் எடுத்து முயற்சிக்கவும்.",
    unavailable: "சேவை கிடைக்கவில்லை. பின்னர் மீண்டும் பகுப்பாய்வு செய்யவும்."
  }
};

const usesOcrProfile = feature => feature === "ocr" || feature === "expiry";

export const isAnalysisFeature = feature => Object.hasOwn(workflows, feature);

function failedResult(error, feature, requestedLanguage) {
  const label = workflows[feature].label;
  const recovery = {
    timeout: ["timeout", `${label} took too long. Try Retry Analysis when ready.`],
    network: ["networkError", "Could not reach the analysis service. Check the connection, then try Retry Analysis."],
    malformed_response: ["unavailable", "The backend returned an unexpected response. Try Retry Analysis."]
  };
  const invalidImage = [400, 413, 415, 422].includes(error?.status);
  const disabled = feature === "currency" && error?.code === "currency_disabled";
  const modelMissing = feature === "currency" && error?.status === 500 &&
    error.body?.service_result?.warnings?.some(warning => warning.code === "currency_model_unavailable");
  const responseLanguage = error?.body?.language?.response;
  const messageLanguage = responseLanguage ?? requestedLanguage;
  const currencyAdvice = (currencyRecovery[messageLanguage] ?? currencyRecovery.en)[disabled ? 0 : 1];
  const [state, advice] = disabled || modelMissing
    ? ["unavailable", currencyAdvice]
    : invalidImage
    ? ["invalidImage", "Retake the photo and try again."]
    : recovery[error?.code] ?? ["unavailable", `${label} is unavailable. Try Retry Analysis later.`];
  const backendMessage = error?.body?.spoken_response ?? error?.body?.detail;
  const recoveryText = disabled || modelMissing ? advice
    : localizedRecovery[messageLanguage]?.[state] ?? advice;
  const text = [backendMessage ?? (disabled ? "Currency recognition is unavailable." : null), recoveryText]
    .filter(Boolean).join(" ");
  return {
    state,
    text,
    speechLocale: ({ en: "en-IN", hi: "hi-IN", ta: "ta-IN" })[messageLanguage],
    warnings: error?.body?.quality?.warnings,
    retryable: !invalidImage && !disabled,
    disarm: disabled || modelMissing
  };
}

function backendLanguage(locale) {
  if (locale === "hi-IN" || locale === "hinglish") return "hi";
  return locale === "ta-IN" ? "ta" : "en";
}

export function setupImageAnalysis({ selectedLanguage, narrate, onIdle, deferCapture, stopNarration }) {
  const profile = document.querySelector("#ocr-profile");
  let armedFeature = null;
  let active = null;
  const isSelected = () => isAnalysisFeature(activeFeature);

  function publish(result, forceSpeech = false, visualOnly = false) {
    setAnalysisResult({ ...result, feature: activeFeature, managed: true, announce: false });
    const presented = getActiveAnalysisResult();
    const played = !visualOnly && narrate(presented, forceSpeech);
    if (!played) announceAnalysisResult(presented);
  }

  function cancel({ announce = false, disarm = false } = {}) {
    if (disarm) armedFeature = null;
    const request = active;
    if (request) {
      active = null;
      request.controller.abort();
    }
    stopNarration();
    clearManagedAnalysisResult();
    if (announce && request?.feature === activeFeature) {
      publish({
        state: "cancelled", text: `${workflows[request.feature].label} cancelled. Select Retry Analysis to try again.`,
        retry: () => start()
      }, false, true);
    }
    if (request) onIdle();
  }

  function start({ forceSpeech = false, locale = selectedLanguage() } = {}) {
    if (!isSelected() || document.hidden) return;
    const feature = activeFeature;
    const documentProfile = usesOcrProfile(feature) ? profile.value : undefined;
    armedFeature = feature;
    const image = getCapturedCameraImage();
    if (!image) {
      const text = `Take a photo to send it to the ${workflows[feature].label.toLowerCase()} service.`;
      publish({ state: "noImage", text }, forceSpeech);
      return;
    }
    if (active?.image === image && active.feature === feature && active.documentProfile === documentProfile) {
      active.forceSpeech ||= forceSpeech;
      return active.done;
    }
    if (active) cancel();
    stopNarration();
    const request = { controller: new AbortController(), image, feature, documentProfile, forceSpeech };
    active = request;
    publish({ state: "processing", text: `Analyzing the photo for ${workflows[feature].target}.` }, false, true);
    request.done = analyze(request, backendLanguage(locale));
    return request.done;
  }

  async function analyze(request, language) {
    const { controller, image, feature, documentProfile } = request;
    let outcome;
    try {
      const response = await apiClient.analyze({
        image, mode: feature, language, ocrLanguages: documentProfile, signal: controller.signal,
        submitCurrency: feature === "currency"
      });
      const { body, speechLocale } = response;
      outcome = body.status === "clarification_required"
        ? { state: "clarification", text: body.spoken_response, speechLocale, warnings: body.quality?.warnings ?? [] }
        : workflows[feature].parse(response);
    } catch (error) {
      if (controller.signal.aborted) return;
      outcome = failedResult(error, feature, language);
    }
    if (active !== request) return;
    active = null;
    if (activeFeature === feature && getCapturedCameraImage() === image && !document.hidden) {
      if (outcome.disarm) armedFeature = null;
      const retry = outcome.retryable !== false && ["timeout", "networkError", "unavailable"].includes(outcome.state)
        ? () => start() : null;
      publish({ ...outcome, retry }, request.forceSpeech);
    }
    onIdle();
  }

  document.addEventListener("visionassistant:feature", ({ detail }) => {
    if (armedFeature !== detail.feature) cancel({ disarm: true });
    if (isSelected() && detail.source === "manual") void start();
  });
  document.addEventListener("visionassistant:image", ({ detail: image }) => {
    // The app has already reset the rendered result for the new image.
    cancel();
    if (image && armedFeature === activeFeature && !deferCapture()) void start();
  });
  document.addEventListener("visionassistant:camera-progress", ({ detail }) => {
    if (detail === "opening" || detail === "previewing") cancel();
  });
  document.addEventListener("visionassistant:analysis-context-ended", () => cancel({ disarm: true }));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) cancel({ disarm: true });
  });
  profile.addEventListener("change", () => {
    if (!usesOcrProfile(activeFeature)) return;
    cancel();
    if (getCapturedCameraImage()) {
      publish({
        state: "ready", text: "Document languages changed. Select the current tool again to analyze this photo."
      }, false, true);
    }
  });
  document.addEventListener("visionassistant:reset", () => {
    profile.value = "en,hi,ta";
    if (usesOcrProfile(activeFeature)) cancel({ disarm: true });
  });
  window.addEventListener("pagehide", () => cancel({ disarm: true }));
  document.querySelector("#result-cancel").addEventListener("click", () => {
    if (active) cancel({ announce: true, disarm: true });
  });

  return {
    start,
    get busy() { return Boolean(active); },
    get armed() { return armedFeature === activeFeature; }
  };
}
