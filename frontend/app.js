"use strict";

const featureMessages = {
  object: "Select Object Detection to analyze the current photo or the next capture.",
  ocr: "Select Read Text to analyze the current photo or the next capture.",
  currency: "Select Currency Recognition to check the current photo or the next capture.",
  expiry: "Select Expiry Date Detection to check the current photo or the next capture.",
  voice: "Use Start Listening to give a command, or open Voice command help for examples."
};
const interfaceModes = {
  voice: ["Voice First", "How can I help?", "Use your voice or choose a tool below."],
  "low-vision": ["Low Vision", "Choose a tool", "Use the large controls or start a voice command."],
  camera: ["Camera First", "Capture an image", "Choose a tool, then use the camera to take a photo."]
};
const sizeSteps = ["standard", "large", "extra-large", "175", "200"];
const sizeLabels = ["100%", "125%", "150%", "175%", "200%"];
const preferenceKey = "visionassistant.accessibility";
const interfaceDefaults = {
  textSize: "standard", highContrast: false, mode: "voice", theme: "dark",
  reducedMotion: false, audio: false, haptics: false, guidance: false
};
const featureButtons = [...document.querySelectorAll("[data-feature]")];
const resultFeature = document.querySelector("#result-feature strong");
const resultMessage = document.querySelector("#result-message");
const resultState = document.querySelector("#result-state");
const resultPrevious = document.querySelector("#result-previous");
const resultRetry = document.querySelector("#result-retry");
const resultCancel = document.querySelector("#result-cancel");
const resultAnnouncement = document.querySelector("#result-announcement");
const confidenceFormat = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const statusMessage = document.querySelector("#status-message");
const settingsDialog = document.querySelector("#settings-dialog");
const settingsStatus = document.querySelector("#settings-status");
const textSize = document.querySelector("#text-size");
const contrast = document.querySelector("#contrast");
const contrastState = document.querySelector("#contrast-state");
const modeControl = document.querySelector("#interface-mode");
const themeControl = document.querySelector("#theme");
const featurePanel = document.querySelector("#feature-panel");
const cameraPanel = document.querySelector("#camera-panel");
const interfaceToggles = {
  reducedMotion: document.querySelector("#reduce-motion"),
  audio: document.querySelector("#audio-cues"),
  haptics: document.querySelector("#haptic-feedback"),
  guidance: document.querySelector("#quality-guidance")
};
let preferences = { ...interfaceDefaults };
let settingsOpener = null;
let activeFeature = "object";
let analysisResult = null;
let renderedDetails;
let lastValidResult = null;
let hasAnalysisImage = false;

try {
  const saved = JSON.parse(localStorage.getItem(preferenceKey));
  if (sizeSteps.includes(saved?.textSize)) preferences.textSize = saved.textSize;
  if (Object.hasOwn(interfaceModes, saved?.mode)) preferences.mode = saved.mode;
  if (["dark", "light"].includes(saved?.theme)) preferences.theme = saved.theme;
  for (const key of ["highContrast", ...Object.keys(interfaceToggles)]) {
    preferences[key] = saved?.[key] === true;
  }
} catch {
  // The default presentation remains available when storage cannot be read.
}

function getInterfacePreferences() {
  return { ...preferences };
}

function applyPreferences() {
  const root = document.documentElement;
  const previousMode = root.getAttribute("data-mode");
  root.dataset.textSize = preferences.textSize;
  root.dataset.contrast = preferences.highContrast ? "high" : "default";
  root.setAttribute("data-mode", preferences.mode);
  root.setAttribute("data-theme", preferences.theme);
  root.setAttribute("data-motion", preferences.reducedMotion ? "reduce" : "system");
  const [label, heading, description] = interfaceModes[preferences.mode];
  document.querySelector("#mode-label").textContent = label;
  document.querySelector("#home-heading").textContent = heading;
  document.querySelector("#mode-description").textContent = description;
  textSize.value = preferences.textSize;
  contrast.setAttribute("aria-pressed", String(preferences.highContrast));
  contrastState.textContent = preferences.highContrast ? "On" : "Off";
  modeControl.value = preferences.mode;
  themeControl.value = preferences.theme;
  for (const [key, control] of Object.entries(interfaceToggles)) control.checked = preferences[key];
  if (previousMode !== preferences.mode) {
    // Move only the feature panel. Keeping the video in place preserves playback.
    const focused = document.activeElement;
    if (preferences.mode === "camera") cameraPanel.after(featurePanel);
    else cameraPanel.before(featurePanel);
    if (focused && featurePanel.contains(focused)) focused.focus({ preventScroll: true });
  }
}

function saveInterfacePreferences(changes) {
  preferences = { ...preferences, ...changes };
  applyPreferences();
  let message = "Preferences saved.";
  try {
    localStorage.setItem(preferenceKey, JSON.stringify(preferences));
  } catch {
    message = "Preferences apply for this visit. Storage is unavailable.";
  }
  if (settingsDialog.open) settingsStatus.textContent = message;
  document.dispatchEvent(new CustomEvent("visionassistant:preferences", { detail: getInterfacePreferences() }));
}

function showSettings(opener = document.activeElement) {
  if (!settingsDialog.open) {
    settingsOpener = opener;
    settingsStatus.textContent = "";
    settingsDialog.showModal();
  }
  document.querySelector("#settings-heading").focus();
}

function closeSettings({ restoreFocus = true } = {}) {
  if (settingsDialog.open) {
    if (!restoreFocus) settingsOpener = null;
    settingsDialog.close();
  }
}

function showHome() {
  document.dispatchEvent(new CustomEvent("visionassistant:analysis-context-ended"));
  closeSettings({ restoreFocus: false });
  document.querySelector("#home-heading").focus();
}

function showCommandHelp() {
  closeSettings({ restoreFocus: false });
  document.querySelector("#voice-help").open = true;
  document.querySelector("#command-search").focus();
}

function applyInterfaceCommand(intent) {
  const modes = { voiceMode: "voice", lowVisionMode: "low-vision", cameraMode: "camera" };
  const themes = { lightMode: "light", darkMode: "dark" };
  if (intent === "home") {
    showHome();
  } else if (intent === "settingsOpen") {
    showSettings();
  } else if (intent === "settingsClose") {
    closeSettings();
  } else if (Object.hasOwn(modes, intent)) {
    saveInterfacePreferences({ mode: modes[intent] });
    return `${interfaceModes[modes[intent]][0]} mode.`;
  } else if (["textUp", "textDown", "textReset"].includes(intent)) {
    const step = sizeSteps.indexOf(preferences.textSize);
    const next = intent === "textReset" ? 0 : Math.max(0, Math.min(sizeSteps.length - 1, step + (intent === "textUp" ? 1 : -1)));
    saveInterfacePreferences({ textSize: sizeSteps[next] });
    return `Text size ${sizeLabels[next]}.`;
  } else if (["contrastOn", "contrastOff"].includes(intent)) {
    saveInterfacePreferences({ highContrast: intent === "contrastOn" });
  } else if (Object.hasOwn(themes, intent)) {
    saveInterfacePreferences({ theme: themes[intent] });
  } else {
    return null;
  }
  return "";
}

const analysisStates = {
  noImage: "No image captured", ready: "Image ready", processing: "Processing",
  success: "Result available", noResult: "No result", lowConfidence: "Low confidence",
  unavailable: "Service unavailable", networkError: "Network error",
  invalidImage: "Invalid image", retry: "Retry available",
  clarification: "Clarification required", uncertain: "Date uncertain",
  cancelled: "Analysis cancelled", timeout: "Analysis timed out"
};

function renderList(selector, entries) {
  document.querySelector(selector).replaceChildren(...entries.map(text => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
}

function getActiveAnalysisResult() {
  return analysisResult?.feature === activeFeature ? analysisResult : null;
}

function setResultAnnouncement(text, lang = "en") {
  resultAnnouncement.lang = lang;
  if (resultAnnouncement.textContent !== text) resultAnnouncement.textContent = text;
}

function announceAnalysisResult(result = getActiveAnalysisResult()) {
  if (!result || result !== getActiveAnalysisResult()) return;
  setResultAnnouncement(withImageWarnings(result.text, result.warnings), result.speechLocale ?? "en");
}

function withImageWarnings(text, warnings = []) {
  const extra = [...new Set(warnings.map(warning => warning.message))]
    .filter(message => message && !text.includes(message));
  return [text, ...extra].join(" ");
}

function renderAnalysis() {
  const current = getActiveAnalysisResult();
  const fallback = hasAnalysisImage ? "ready" : "noImage";
  resultState.textContent = current?.state === "clarification" && current.expiry
    ? "Date needs clarification" : analysisStates[current?.state ?? fallback];
  resultMessage.textContent = current?.text ?? featureMessages[activeFeature];
  resultMessage.lang = current?.speechLocale ?? "en";
  const busy = current?.state === "processing";
  document.querySelector("#result-content").setAttribute("aria-busy", String(busy));
  document.querySelector("#result-repeat").setAttribute("aria-disabled", String(busy));
  resultCancel.hidden = !["object", "ocr", "currency", "expiry"].includes(activeFeature);
  resultCancel.setAttribute("aria-disabled", String(!busy || !current?.managed));
  if (resultRetry === document.activeElement && !current?.retry) {
    (current?.managed ? resultCancel : document.querySelector("#results-title")).focus();
  }
  resultRetry.hidden = !current?.retry;
  const canReadDocument = Boolean(current?.documentText?.trim());
  const read = document.querySelector("#ocr-read");
  const copy = document.querySelector("#ocr-copy");
  const hideCopy = !canReadDocument || typeof navigator.clipboard?.writeText !== "function";
  if ((!canReadDocument && document.activeElement === read) ||
      (hideCopy && document.activeElement === copy) ||
      (resultCancel.hidden && document.activeElement === resultCancel)) {
    document.querySelector("#results-title").focus();
  }
  read.hidden = !canReadDocument;
  copy.hidden = hideCopy;

  const previous = lastValidResult?.feature === activeFeature && lastValidResult !== current
    ? lastValidResult.text : "";
  resultPrevious.hidden = !previous;
  resultPrevious.textContent = previous ? `Previous result: ${previous}` : "";
  document.querySelector("#result-warning-title").textContent = ["ocr", "expiry"].includes(activeFeature)
    ? "Recognition and image warnings" : "Image quality";
  if (renderedDetails === current) return;
  renderedDetails = current;
  const detections = current?.detections;
  document.querySelector("#result-objects").hidden = !detections;
  document.querySelector("#object-count").textContent = detections
    ? `${detections.count} ${detections.count === 1 ? "object" : "objects"} detected` : "";
  renderList("#object-list", detections?.objects.map(({ label, position, confidence }) =>
    `${label}, ${position} of image, ${confidenceFormat.format(confidence)} confidence`
  ) ?? []);
  const currency = current?.currency;
  document.querySelector("#currency-result").hidden = !currency;
  document.querySelector("#currency-denomination").textContent = currency ? `Denomination: INR ${currency.denomination}` : "";
  const currencyConfidence = document.querySelector("#currency-confidence");
  currencyConfidence.hidden = currency?.confidence == null;
  currencyConfidence.textContent = currencyConfidence.hidden ? "" : `Model confidence: ${confidenceFormat.format(currency.confidence)}`;
  const expiry = current?.expiry;
  document.querySelector("#expiry-result").hidden = !expiry;
  document.querySelector("#expiry-status").textContent = expiry?.status ?? "";
  document.querySelector("#expiry-reason").textContent = expiry?.reason ?? "";
  const date = document.querySelector("#expiry-date");
  date.hidden = !expiry?.date;
  date.textContent = expiry?.date ? `${expiry.label} date: ${expiry.date}` : "";
  const assumption = document.querySelector("#expiry-assumption");
  assumption.hidden = !expiry?.assumption;
  assumption.textContent = expiry?.assumption ?? "";
  document.querySelector("#expiry-candidates").hidden = !expiry?.candidates.length;
  renderList("#expiry-candidate-list", expiry?.candidates.map(candidate => {
    const parts = [`${candidate.label}: ${candidate.text}`];
    if (candidate.normalized) parts.push(`Normalized candidate: ${candidate.normalized}`);
    if (candidate.alternatives.length) parts.push(`Possible dates: ${candidate.alternatives.join(", ")}`);
    if (candidate.confidence != null) parts.push(`OCR confidence: ${confidenceFormat.format(candidate.confidence)}`);
    if (candidate.issue) parts.push(candidate.issue);
    return parts.join(". ");
  }) ?? []);
  document.querySelector("#ocr-document").hidden = !canReadDocument;
  const confidence = document.querySelector("#ocr-confidence");
  confidence.hidden = current?.confidence == null;
  confidence.textContent = confidence.hidden ? "" : `OCR confidence: ${confidenceFormat.format(current.confidence)}`;
  document.querySelector("#ocr-text").replaceChildren(...(current?.documentSegments ?? []).map(({ text, lang }) => {
    const span = document.createElement("span");
    span.textContent = text;
    if (lang) span.lang = lang;
    return span;
  }));
  const warnings = current?.warnings ?? [];
  document.querySelector("#result-quality").hidden = !warnings.length;
  document.querySelector("#result-warning-list").lang = current?.speechLocale ?? "en";
  renderList("#result-warning-list", warnings.map(warning => warning.message));
}

// A future analysis provider can publish a real result and an optional retry callback.
function setAnalysisResult({ feature = activeFeature, state, text = "", retry, announce = true,
  managed = false, speechLocale = null, spokenText = "", detections = null, warnings = [],
  documentText = null, documentSegments = null, speechSegments = null, confidence = null, currency = null, expiry = null } = {}) {
  if (feature !== activeFeature || !Object.hasOwn(featureMessages, feature) || !Object.hasOwn(analysisStates, state) ||
      typeof text !== "string") return false;
  analysisResult = { feature, state, text: text.trim() || analysisStates[state], retry: typeof retry === "function" ? retry : null,
    managed, speechLocale, spokenText, detections, warnings, documentText, documentSegments, speechSegments, confidence, currency, expiry };
  if (!managed && state === "success" && text.trim()) lastValidResult = analysisResult;
  renderAnalysis();
  const announceViaLiveRegion = document.dispatchEvent(new CustomEvent("visionassistant:result", {
    detail: analysisResult, cancelable: true
  }));
  if (announce && announceViaLiveRegion) announceAnalysisResult();
  else setResultAnnouncement("");
  return true;
}

function selectFeature(selectedButton, { source = "manual" } = {}) {
  featureButtons.forEach(button => button.setAttribute("aria-pressed", String(button === selectedButton)));
  activeFeature = selectedButton.dataset.feature;
  const label = selectedButton.children[1].textContent;
  resultFeature.textContent = label;
  renderAnalysis();
  statusMessage.textContent = `${label} selected.`;
  document.dispatchEvent(new CustomEvent("visionassistant:feature", {
    detail: { label, message: resultMessage.textContent, feature: activeFeature, source }
  }));
}

for (const button of featureButtons) button.addEventListener("click", () => selectFeature(button));
textSize.addEventListener("change", () => {
  if (sizeSteps.includes(textSize.value)) saveInterfacePreferences({ textSize: textSize.value });
});
contrast.addEventListener("click", () => saveInterfacePreferences({ highContrast: !preferences.highContrast }));
modeControl.addEventListener("change", () => {
  if (Object.hasOwn(interfaceModes, modeControl.value)) saveInterfacePreferences({ mode: modeControl.value });
});
themeControl.addEventListener("change", () => {
  if (["dark", "light"].includes(themeControl.value)) saveInterfacePreferences({ theme: themeControl.value });
});
for (const [key, control] of Object.entries(interfaceToggles)) {
  control.addEventListener("change", () => saveInterfacePreferences({ [key]: control.checked }));
}
document.querySelector("#settings-open").addEventListener("click", event => showSettings(event.currentTarget));
document.querySelector("#home-link").addEventListener("click", event => {
  event.preventDefault();
  showHome();
});
document.querySelector("#settings-close").addEventListener("click", () => closeSettings());
settingsDialog.addEventListener("close", () => {
  const opener = settingsOpener;
  settingsOpener = null;
  opener?.focus();
});
document.querySelector("#settings-help").addEventListener("click", showCommandHelp);
document.querySelector("#help-link").addEventListener("click", event => {
  event.preventDefault();
  showCommandHelp();
});
document.querySelector("#preferences-reset").addEventListener("click", () => {
  saveInterfacePreferences(interfaceDefaults);
  document.dispatchEvent(new CustomEvent("visionassistant:reset"));
  settingsStatus.textContent = "Preferences reset.";
});
document.querySelector("#result-retake").addEventListener("click", () => runCameraControl("retake"));
document.querySelector("#result-another-tool").addEventListener("click", () => {
  document.dispatchEvent(new CustomEvent("visionassistant:analysis-context-ended"));
  document.querySelector("#features-title").focus();
});
document.querySelector("#ocr-copy").addEventListener("click", async () => {
  const result = getActiveAnalysisResult();
  if (!result?.documentText || typeof navigator.clipboard?.writeText !== "function") return;
  let message = "Recognized text copied.";
  try {
    await navigator.clipboard.writeText(result.documentText);
  } catch {
    message = "Could not copy automatically. You can select the recognized text and copy it manually.";
  }
  if (getActiveAnalysisResult() === result) {
    setResultAnnouncement(message);
  }
});
resultRetry.addEventListener("click", async () => {
  const current = analysisResult;
  if (current?.feature !== activeFeature || !current.retry) return;
  if (current.managed) {
    await current.retry();
    return;
  }
  setAnalysisResult({ feature: current.feature, state: "processing" });
  const pending = analysisResult;
  try {
    await current.retry();
  } catch {
    if (getActiveAnalysisResult() === pending) {
      setAnalysisResult({ feature: current.feature, state: "networkError", retry: current.retry });
    }
  }
});
document.addEventListener("visionassistant:image", event => {
  hasAnalysisImage = Boolean(event.detail);
  analysisResult = null;
  setResultAnnouncement("");
  renderAnalysis();
});

function clearManagedAnalysisResult() {
  if (analysisResult?.managed) {
    analysisResult = null;
    setResultAnnouncement("");
    renderAnalysis();
  }
}

applyPreferences();
renderAnalysis();
