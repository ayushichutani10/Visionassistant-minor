"use strict";

const featureMessages = {
  object: "No results. Object detection requires camera access and inference.",
  ocr: "No results. Reading text requires camera access and OCR processing.",
  currency: "No results. Currency recognition requires camera access and inference.",
  expiry: "No results. Expiry date detection requires camera access and processing.",
  voice: "Voice assistant placeholder. Microphone access and voice recognition are unavailable."
};

const featureButtons = [...document.querySelectorAll("[data-feature]")];
const resultFeature = document.querySelector("#result-feature strong");
const resultMessage = document.querySelector("#result-message");
const statusMessage = document.querySelector("#status-message");
const textSize = document.querySelector("#text-size");
const contrast = document.querySelector("#contrast");
const contrastState = document.querySelector("#contrast-state");
const preferenceKey = "visionassistant.accessibility";
let preferences = { textSize: "standard", highContrast: false };

try {
  const saved = JSON.parse(localStorage.getItem(preferenceKey));
  if (saved && [...textSize.options].some(option => option.value === saved.textSize)) {
    preferences.textSize = saved.textSize;
  }
  preferences.highContrast = saved?.highContrast === true;
} catch {
  // The dashboard can still apply preferences during this visit.
}

function applyPreferences() {
  document.documentElement.dataset.textSize = preferences.textSize;
  document.documentElement.dataset.contrast = preferences.highContrast ? "high" : "default";
  textSize.value = preferences.textSize;
  contrast.setAttribute("aria-pressed", String(preferences.highContrast));
  contrastState.textContent = preferences.highContrast ? "On" : "Off";
}

function savePreferences() {
  applyPreferences();
  try {
    localStorage.setItem(preferenceKey, JSON.stringify(preferences));
    statusMessage.textContent = "Accessibility preferences saved.";
  } catch {
    statusMessage.textContent = "Accessibility preferences applied for this visit. Storage is unavailable.";
  }
}

function selectFeature(selectedButton) {
  featureButtons.forEach(button => {
    button.setAttribute("aria-pressed", String(button === selectedButton));
  });

  const label = selectedButton.children[1].textContent;
  const message = featureMessages[selectedButton.dataset.feature];
  if (resultMessage.textContent !== message) {
    resultFeature.textContent = label;
    resultMessage.textContent = message;
  }
  statusMessage.textContent = "Feature selected.";
}

featureButtons.forEach(button => {
  button.addEventListener("click", () => selectFeature(button));
});

const voiceFeature = document.querySelector('[data-feature="voice"]');
document.querySelector("#microphone").addEventListener("click", () => {
  selectFeature(voiceFeature);
  statusMessage.textContent = "Microphone unavailable.";
});

textSize.addEventListener("change", () => {
  preferences.textSize = textSize.value;
  savePreferences();
});

contrast.addEventListener("click", () => {
  preferences.highContrast = !preferences.highContrast;
  savePreferences();
});

applyPreferences();
