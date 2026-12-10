import { commandRegistry, interpretCommand } from "./voice-commands.mjs";
import { voiceDiagnostic } from "./voice-diagnostics.mjs";
import { cameraResponse, responseText } from "./voice-responses.mjs";

export function parseVoiceCommand(transcript) {
  const { intents } = interpretCommand(transcript);
  return intents.length === 1 ? intents[0] : null;
}

const startButton = document.querySelector("#microphone");
const stopButton = document.querySelector("#voice-stop");
const status = document.querySelector("#voice-status");
const transcriptLine = document.querySelector("#voice-transcript-line");
const transcriptText = document.querySelector("#voice-transcript");
const language = document.querySelector("#speech-language");
const hinglish = document.querySelector("#hinglish-locale");
const hinglishSettings = document.querySelector("#hinglish-settings");
const voiceAvailability = document.querySelector("#speech-voice-availability");
const rate = document.querySelector("#speech-rate");
const automatic = document.querySelector("#speech-automatic");
const help = document.querySelector("#voice-help");
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const synthesis = window.speechSynthesis;
const Utterance = window.SpeechSynthesisUtterance;
const preferenceKey = "visionassistant.speech";
const cameraCommands = new Set(["start", "stop", "switch", "front", "back", "capture", "retake"]);
const features = new Set(["object", "ocr", "currency", "expiry"]);
const errors = {
  "not-allowed": "Microphone permission was denied. Allow access in your browser settings and try again.",
  "service-not-allowed": "The browser blocked the speech recognition service.",
  "audio-capture": "No microphone is available. Connect or enable a microphone and try again.",
  "no-speech": "No speech was heard. Select Start Listening to try again.",
  "nomatch": "Speech could not be recognized. Try again or open Voice command help.",
  "network": "The speech service could not connect. Check your connection and try again.",
  "language-not-supported": "This browser’s speech service does not support the selected locale. Try another language or Hinglish recognition base.",
  "language-unavailable": "This browser’s speech service cannot load the selected locale. Try another language or Hinglish recognition base."
};
let session = null;
let utterance = null;
let leaving = false;
let cameraCommand = null;

function setVoiceStatus(message) {
  if (status.textContent !== message) {
    status.textContent = message;
  }
}

function setMicrophoneState(message) {
  updateVoiceControls();
  setVoiceStatus(message);
}

function updateVoiceControls() {
  startButton.setAttribute("aria-disabled", String(leaving || !Recognition || !window.isSecureContext || !!session || !!cameraCommand));
  stopButton.setAttribute("aria-disabled", String(!session || session.stopping));
}

function playbackLocale(mode) {
  return mode === "hinglish" ? "en-IN" : mode;
}

function matchingVoice(locale) {
  const voices = synthesis?.getVoices() ?? [];
  const target = locale.toLowerCase();
  return voices.find(voice => voice.lang.toLowerCase() === target)
    ?? voices.find(voice => voice.lang.toLowerCase().split("-")[0] === target.split("-")[0])
    ?? null;
}

function updateLanguageSettings() {
  hinglishSettings.hidden = language.value !== "hinglish";
  const locale = playbackLocale(language.value);
  voiceAvailability.textContent = !synthesis || !Utterance
    ? "Speech playback is unavailable in this browser."
    : !matchingVoice(locale)
      ? `No matching ${locale} voice is listed. The browser may use its default voice or skip playback.`
      : language.value === "hinglish" ? "Hinglish responses use an English voice and pronunciation may vary." : "";
}

function updateAutomaticButton() {
  automatic.lastElementChild.textContent = automatic.getAttribute("aria-pressed") === "true" ? "On" : "Off";
}

try {
  const saved = JSON.parse(localStorage.getItem(preferenceKey));
  if ([...language.options].some(option => option.value === saved?.language)) {
    language.value = saved.language;
  }
  if ([...rate.options].some(option => option.value === saved?.rate)) {
    rate.value = saved.rate;
  }
  if ([...hinglish.options].some(option => option.value === saved?.hinglishLocale)) {
    hinglish.value = saved.hinglishLocale;
  }
  automatic.setAttribute("aria-pressed", String(saved?.automatic === true));
} catch {
  // The controls remain usable when storage is unavailable.
}
updateAutomaticButton();

function savePreferences() {
  try {
    localStorage.setItem(preferenceKey, JSON.stringify({
      language: language.value,
      rate: rate.value,
      hinglishLocale: hinglish.value,
      automatic: automatic.getAttribute("aria-pressed") === "true"
    }));
  } catch {
    // The changes apply for the current visit.
  }
}

export function stopSpeaking() {
  utterance = null;
  synthesis?.cancel();
}

export function speakText(text, { lang = playbackLocale(language.value) } = {}) {
  const message = text.trim();
  if (!synthesis || !Utterance || session || leaving || !message) {
    return false;
  }
  if (utterance?.text === message && utterance.lang === lang) {
    return true;
  }
  stopSpeaking();
  const next = new Utterance(message);
  next.lang = lang;
  next.rate = Number(rate.value);
  next.voice = matchingVoice(lang);
  next.onend = () => {
    if (utterance === next) {
      utterance = null;
    }
  };
  next.onerror = () => {
    if (utterance === next) {
      utterance = null;
      setVoiceStatus("Microphone off. Speech playback failed. Check your device's speech voices.");
    }
  };
  utterance = next;
  try {
    synthesis.speak(next);
    return true;
  } catch {
    utterance = null;
    return false;
  }
}

// Future result producers can render in the dashboard, then pass the same text here.
export function narrateResult(text, options) {
  return speakText(text, options);
}

function automaticSpeech(message) {
  if (automatic.getAttribute("aria-pressed") === "true") {
    speakText(message);
  }
}

function resultSpeech(label, message, feature, mode) {
  const selected = responseText(feature, mode);
  return selected && message.startsWith("No results.")
    ? `${selected} ${responseText("unavailableResult", mode)}`
    : `${label.trim()}. ${message.trim()}`;
}

function repeatResult(mode = language.value) {
  const label = document.querySelector("#result-feature").textContent;
  const message = document.querySelector("#result-message").textContent;
  const feature = document.querySelector('[data-feature][aria-pressed="true"]')?.dataset.feature;
  if (!narrateResult(resultSpeech(label, message, feature, mode), { lang: playbackLocale(mode) })) {
    setVoiceStatus(session
      ? "Microphone active. Stop listening before playing the result."
      : "Microphone off. Speech playback is unavailable. The current result is in the Results panel.");
  }
}

const helpCategories = [
  { label: "English commands", key: "en", lang: "en" },
  { label: "Hindi commands", key: "hi", lang: "hi" },
  { label: "Hinglish commands", key: "mixed", lang: "en-IN" }
];
for (const { label, key, lang } of helpCategories) {
  const group = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = label;
  const list = document.createElement("ul");
  list.lang = lang;
  for (const entry of commandRegistry) {
    const item = document.createElement("li");
    item.textContent = entry[key].slice(0, 2).join(" / ");
    list.append(item);
  }
  group.append(summary, list);
  document.querySelector("#voice-command-examples").append(group);
}

function readHelp(mode = language.value) {
  help.open = true;
  const key = mode === "hinglish" ? "mixed" : mode === "hi-IN" ? "hi" : "en";
  const examples = commandRegistry.map(entry => entry[key][0]).join(", ");
  if (!speakText(examples, { lang: playbackLocale(mode) })) {
    setVoiceStatus(session
      ? "Microphone active. Stop listening before playing the instructions."
      : "Microphone off. Speech playback is unavailable. Instructions are visible in Voice command help.");
  }
}

export async function runVoiceCommand(command, mode = language.value) {
  if (session || leaving || cameraCommand) {
    return false;
  }
  const intents = Array.isArray(command) ? command : [command];
  if (!intents.length || intents.some(intent => !cameraCommands.has(intent) &&
      !features.has(intent) && !["repeat", "quiet", "help"].includes(intent))) {
    return false;
  }
  if (intents[0] === "repeat") {
    repeatResult(mode);
    return true;
  }
  if (intents[0] === "quiet") {
    stopSpeaking();
    return true;
  }
  if (intents[0] === "help") {
    readHelp(mode);
    return true;
  }

  const workflow = new AbortController();
  cameraCommand = workflow;
  updateVoiceControls();
  const spoken = [];
  try {
    for (const intent of intents) {
      if (workflow.signal.aborted) {
        return false;
      }
      if (cameraCommands.has(intent)) {
        voiceDiagnostic("camera command started", { intent });
        const outcome = await runVoiceCameraAction(intent, workflow.signal);
        if (workflow.signal.aborted) {
          return false;
        }
        voiceDiagnostic("camera command completed", { intent, status: outcome.code });
        if (outcome.code !== "ready" || !intents.some(action => action === "capture" || action === "retake")) {
          spoken.push(cameraResponse(outcome, mode));
        }
        if (!["ready", "captured", "stopped"].includes(outcome.code)) {
          if (document.querySelector("#camera-message").textContent !== outcome.message) {
            setVoiceStatus(`Microphone off. ${outcome.message}`);
          }
          break;
        }
      } else {
        document.querySelector(`[data-feature="${intent}"]`).click();
        spoken.push(resultSpeech(document.querySelector("#result-feature").textContent,
          document.querySelector("#result-message").textContent, intent, mode));
      }
    }
    speakText(spoken.join(" "), { lang: playbackLocale(mode) });
    return true;
  } catch {
    if (!workflow.signal.aborted) {
      voiceDiagnostic("command execution failed", { intents });
      setVoiceStatus("Microphone off. The command could not be completed. Check the controls and try again.");
    }
    return false;
  } finally {
    if (cameraCommand === workflow) {
      cameraCommand = null;
      updateVoiceControls();
    }
  }
}

function finishListening(current) {
  if (session !== current) {
    return;
  }
  clearTimeout(current.timer);
  session = null;
  if (current.transcript && !current.message) {
    const { normalized, intents } = interpretCommand(current.transcript);
    voiceDiagnostic("command interpreted", { raw: current.transcript, normalized, intents });
    if (intents.length) {
      setMicrophoneState("Microphone off. Command recognized.");
      void runVoiceCommand(intents, current.mode);
      return;
    }
    const response = responseText("unknown", current.mode);
    setMicrophoneState("Microphone off. Command not recognized. Try again or open Voice command help.");
    speakText(response, { lang: playbackLocale(current.mode) });
    return;
  }
  const message = current.message ?? errors["no-speech"];
  setMicrophoneState(`Microphone off. ${message}`);
  if (!current.userStopped) {
    const code = current.errorCode ?? "no-speech";
    const key = ["language-not-supported", "language-unavailable"].includes(code) ? "language" : code;
    speakText(responseText(key, current.mode) || responseText("recognitionError", current.mode),
      { lang: playbackLocale(current.mode) });
  }
}

function stopListening(current, message, userStopped = false) {
  if (!current || session !== current || current.stopping) {
    return;
  }
  current.stopping = true;
  current.userStopped = userStopped;
  current.message = message;
  current.transcript = "";
  clearTimeout(current.timer);
  setMicrophoneState(userStopped ? "Stopping the microphone." : "Microphone stopping. No speech was heard.");
  if (!userStopped) {
    voiceDiagnostic("recognition error", { code: "no-speech", locale: current.recognition.lang });
  }
  current.recognition.abort();
}

function startListening() {
  if (session || cameraCommand || !Recognition || !window.isSecureContext || leaving) {
    return;
  }
  stopSpeaking();
  if (synthesis?.speaking || synthesis?.pending) {
    setVoiceStatus("Microphone off. Wait for speech playback to stop, then try Start Listening again.");
    return;
  }

  const mode = language.value;
  let current;
  try {
    const recognition = new Recognition();
    current = { recognition, mode };
    session = current;
    recognition.lang = mode === "hinglish" ? hinglish.value : mode;
    voiceDiagnostic("recognition starting", { mode, locale: recognition.lang });
    recognition.continuous = false;
    recognition.interimResults = false;
    transcriptText.textContent = "";
    transcriptText.lang = recognition.lang;
    transcriptLine.hidden = true;
    setMicrophoneState("Starting the microphone. Respond to the browser permission prompt if it appears.");

    recognition.onstart = () => {
      if (session !== current || current.stopping) {
        return;
      }
      setMicrophoneState("Microphone listening. Say one command.");
      current.timer = setTimeout(() => stopListening(current, errors["no-speech"]), 12000);
    };
    recognition.onresult = event => {
      if (session !== current || current.stopping || current.transcript) {
        return;
      }
      const result = event.results[event.resultIndex];
      if (result?.isFinal && result[0].transcript.trim()) {
        current.transcript = result[0].transcript;
        transcriptText.textContent = current.transcript;
        transcriptLine.hidden = false;
        recognition.stop();
      }
    };
    recognition.onnomatch = () => {
      if (session === current && !current.stopping) {
        current.message = errors.nomatch;
        current.errorCode = "unknown";
        voiceDiagnostic("recognition error", { code: "nomatch", locale: recognition.lang });
      }
    };
    recognition.onerror = event => {
      if (session === current && !current.stopping) {
        current.errorCode = event.error;
        current.message = Object.hasOwn(errors, event.error) ? errors[event.error]
          : "Speech recognition failed. Select Start Listening to try again.";
        voiceDiagnostic("recognition error", { code: event.error, locale: recognition.lang });
      }
    };
    recognition.onend = () => finishListening(current);
    recognition.start();
  } catch (error) {
    const message = error.name === "NotAllowedError" ? errors["not-allowed"]
      : "Speech recognition could not start. Check browser microphone settings and try again.";
    voiceDiagnostic("recognition error", { code: error.name, locale: current?.recognition.lang });
    if (current) {
      current.errorCode = error.name === "NotAllowedError" ? "not-allowed" : "recognitionError";
      current.message = message;
      finishListening(current);
    } else {
      setMicrophoneState(`Microphone off. ${message}`);
      speakText(message);
    }
  }
}

function resetMicrophoneStatus() {
  setMicrophoneState(!window.isSecureContext
    ? "Microphone off. Voice recognition requires HTTPS or localhost."
    : Recognition ? "Microphone off." : "Microphone off. This browser does not support speech recognition.");
}

startButton.addEventListener("click", startListening);
stopButton.addEventListener("click", () => stopListening(session, "Listening stopped.", true));
document.querySelector("#speech-repeat").addEventListener("click", () => repeatResult());
document.querySelector("#speech-stop").addEventListener("click", () => {
  stopSpeaking();
  if (!session) {
    setVoiceStatus("Microphone off. Speech playback stopped.");
  }
});
document.querySelector("#speech-help").addEventListener("click", () => readHelp());
language.addEventListener("change", () => {
  updateLanguageSettings();
  savePreferences();
});
hinglish.addEventListener("change", savePreferences);
synthesis?.addEventListener?.("voiceschanged", updateLanguageSettings);
updateLanguageSettings();
rate.addEventListener("change", savePreferences);
automatic.addEventListener("click", () => {
  const enabled = automatic.getAttribute("aria-pressed") !== "true";
  automatic.setAttribute("aria-pressed", String(enabled));
  updateAutomaticButton();
  savePreferences();
  if (enabled) {
    if (!session && !speakText("Automatic speech is on.")) {
      setVoiceStatus("Microphone off. This browser does not support speech playback.");
    }
  } else {
    stopSpeaking();
  }
});

document.addEventListener("visionassistant:feature", event => {
  const { label, message, feature } = event.detail;
  if (!cameraCommand) {
    automaticSpeech(resultSpeech(label, message, feature, language.value));
  }
});
document.addEventListener("visionassistant:camera", event => {
  voiceDiagnostic("camera state", { status: event.detail.code });
  if (!cameraCommand) {
    automaticSpeech(cameraResponse(event.detail, language.value));
  }
});
window.addEventListener("pagehide", () => {
  leaving = true;
  cameraCommand?.abort();
  cameraCommand = null;
  if (session) {
    const { recognition, timer } = session;
    session = null;
    clearTimeout(timer);
    recognition.abort();
  }
  stopSpeaking();
}, { capture: true });
window.addEventListener("pageshow", event => {
  if (event.persisted) {
    leaving = false;
    resetMicrophoneStatus();
  }
});
resetMicrophoneStatus();
