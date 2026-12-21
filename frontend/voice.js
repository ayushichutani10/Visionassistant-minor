import { interpretCommand } from "./voice-commands.mjs";
import { voiceDiagnostic } from "./voice-diagnostics.mjs";
import { cameraResponse, responseText } from "./voice-responses.mjs";
import { setupCommandHelp } from "./command-help.mjs";
import { setupOnboarding } from "./onboarding.mjs";
import { createFeedback, estimateImageQuality, imageQualityMessage } from "./feedback.mjs";
import { createHandsFreeSession } from "./hands-free.mjs";
import { navigationConfirmation, localizedLanguage } from "./navigation-responses.mjs";
import { isAnalysisFeature, setupImageAnalysis } from "./image-analysis.mjs";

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
const output = document.querySelector("#speech-output");
const handsToggle = document.querySelector("#hands-free");
const handsTimeout = document.querySelector("#hands-timeout");
const speechStatus = document.querySelector("#speech-status");
const operationStatus = document.querySelector("#operation-status");
const guidanceStatus = document.querySelector("#camera-guidance");
const settingsListen = document.querySelector("#settings-listen");
const settingsStop = document.querySelector("#settings-stop");
const sessionStop = document.querySelector("#session-stop");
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
let naturalQuery = null;
let lastAssistantSpeech = null;
let narratingAnalysisCapture = false;
let speechTimer;
let speechDeadline;
let pendingStart;
let lastQuality = "";
let lastQualityNarration = -Infinity;
const feedback = createFeedback(getInterfacePreferences);
const hands = createHandsFreeSession({
  onTimeout: () => endListening("Hands-free session ended after inactivity."),
  restart: () => beginListening(true)
});

function outputMode(recognitionMode = language.value) {
  return output.value === "follow" ? recognitionMode : output.value;
}

function cue(type) {
  if (leaving || document.hidden) return;
  feedback.cue(type, !session && !utterance && !synthesis?.speaking);
}

function setOperation(message = "") {
  operationStatus.hidden = !message;
  if (operationStatus.textContent !== message) operationStatus.textContent = message;
}

function scheduleRestart() {
  if (hands.active && !session && !pendingStart && !cameraCommand && !naturalQuery && !imageAnalysis.busy && !utterance &&
      !leaving && !document.hidden) hands.schedule();
}

function setVoiceStatus(message, error = false) {
  if (error) status.setAttribute("data-error", "");
  else status.removeAttribute("data-error");
  if (status.textContent !== message) {
    status.textContent = message;
    document.querySelector("#settings-microphone-status").textContent = message;
  }
  document.dispatchEvent(new CustomEvent("visionassistant:voice-status", {
    detail: { message, error, listening: Boolean(session?.listening && !session.stopping) }
  }));
}

function setMicrophoneState(message, error = false) {
  updateVoiceControls();
  setVoiceStatus(message, error);
}

function updateVoiceControls() {
  const busy = Boolean(session || pendingStart || hands.active || cameraCommand || naturalQuery || imageAnalysis.busy);
  const disabled = String(leaving || !Recognition || !window.isSecureContext || busy);
  const stopDisabled = String((!session || session.stopping) && !hands.active && !pendingStart);
  startButton.setAttribute("aria-disabled", disabled);
  settingsListen.setAttribute("aria-disabled", disabled);
  stopButton.setAttribute("aria-disabled", stopDisabled);
  settingsStop.setAttribute("aria-disabled", stopDisabled);
  if (stopDisabled === "true" && document.activeElement === sessionStop) startButton.focus();
  sessionStop.hidden = stopDisabled === "true";
  const listening = session?.listening && !session.stopping;
  startButton.setAttribute("data-stage", listening ? "listening" : "idle");
  const label = listening ? "Listening" : hands.active ? "Hands-Free Session Active"
    : handsToggle.checked ? "Start Hands-Free Session" : "Start Listening";
  document.querySelector("#microphone-label").textContent = label;
  settingsListen.textContent = label;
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
  const locale = playbackLocale(outputMode());
  document.querySelector("#voice-language-indicator").textContent =
    `Recognition: ${localizedLanguage(language.value)} · Speech: ${localizedLanguage(outputMode())}`;
  voiceAvailability.textContent = !synthesis || !Utterance
    ? "Speech playback is unavailable in this browser."
    : !matchingVoice(locale)
      ? `No matching ${locale} voice is listed. The result will remain available on screen.`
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
  if ([...output.options].some(option => option.value === saved?.output)) output.value = saved.output;
  if ([...handsTimeout.options].some(option => option.value === saved?.handsTimeout)) handsTimeout.value = saved.handsTimeout;
  handsToggle.checked = saved?.handsFree === true;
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
      automatic: automatic.getAttribute("aria-pressed") === "true",
      output: output.value,
      handsFree: handsToggle.checked,
      handsTimeout: handsTimeout.value
    }));
  } catch {
    // The changes apply for the current visit.
  }
}

export function stopSpeaking(kind) {
  if (kind && utterance?.kind !== kind) return;
  const previous = utterance;
  utterance = null;
  clearTimeout(speechTimer);
  clearTimeout(speechDeadline);
  synthesis?.cancel();
  if (synthesis?.paused) synthesis.resume();
  speechStatus.textContent = "Speech off.";
  previous?.onFinished?.("stopped");
  scheduleRestart();
}

export function speakText(text, {
  lang = playbackLocale(outputMode()), kind = "response", onFinished, segments, requireVoice = true
} = {}) {
  if (!synthesis || !Utterance || session || leaving || document.hidden) return false;
  const parts = (segments ?? [{ text, lang }]).flatMap(part => {
    if (!part.text.trim()) return [];
    // Bound the individual utterances for long OCR passages, while leaving
    // the original document text unchanged in the shared result.
    const chunks = part.document && part.text.length > 280
      ? part.text.match(/.{1,280}(?:\s+|$)|\S+\s*/gsu) : [part.text];
    return chunks.filter(chunk => chunk.trim()).map(chunk => ({ ...part, text: chunk }));
  });
  if (!parts.length) return false;
  const voices = parts.map(part => part.lang ? matchingVoice(part.lang) : part.document ? null : matchingVoice(lang));
  const hasVoiceList = (synthesis?.getVoices?.()?.length ?? 0) > 0;
  if (hasVoiceList && parts.some((part, index) => (part.document || requireVoice) && !voices[index])) {
    speechStatus.textContent = "A matching voice is unavailable. The result is in Results.";
    return false;
  }
  const key = JSON.stringify(parts.map(part => [part.text, part.lang ?? lang]));
  if (utterance?.key === key && utterance.kind === kind) return true;
  if (utterance) stopSpeaking();
  const job = { key, kind, onFinished };
  utterance = job;

  function finish(reason) {
    if (utterance !== job) return;
    clearTimeout(speechDeadline);
    utterance = null;
    speechStatus.textContent = reason === "end" ? "Speech off." : "Speech playback unavailable.";
    if (reason === "error") synthesis.cancel();
    if (reason === "error" && hands.active) {
      endListening("Speech playback failed. Start a new hands-free session to continue.");
    }
    onFinished?.(reason);
    scheduleRestart();
  }

  function play(index) {
    if (utterance !== job) return false;
    const part = parts[index];
    const segment = {};
    job.segment = segment;
    const isCurrent = () => utterance === job && job.segment === segment;
    const next = new Utterance(part.text.trim());
    next.lang = part.lang ?? lang;
    next.rate = Number(rate.value);
    next.voice = voices[index];
    next.onstart = () => {
      if (isCurrent()) speechStatus.textContent = "Speaking.";
    };
    next.onend = () => {
      if (!isCurrent()) return;
      clearTimeout(speechDeadline);
      job.segment = null;
      if (index + 1 === parts.length) finish("end");
      else play(index + 1);
    };
    next.onerror = () => { if (isCurrent()) finish("error"); };
    job.startDeadline = () => {
      if (!isCurrent()) return;
      clearTimeout(speechDeadline);
      speechDeadline = setTimeout(() => {
        if (!isCurrent()) return;
        if (hands.active) endListening("Speech playback did not finish. Start a new hands-free session to continue.");
        finish("error");
      }, Math.max(15000, part.text.length * 135));
    };
    try {
      job.startDeadline();
      synthesis.speak(next);
      return true;
    } catch {
      finish("error");
      return false;
    }
  }

  speechStatus.textContent = "Speech queued.";
  const delay = feedback.wait();
  if (delay) {
    speechTimer = setTimeout(() => play(0), delay);
    return true;
  }
  return play(0);
}

const onboarding = setupOnboarding({
  speak: speakText, stop: stopSpeaking,
  pause() {
    if (utterance?.kind !== "tutorial" || !synthesis?.speaking || typeof synthesis.pause !== "function") return false;
    synthesis.pause();
    clearTimeout(speechDeadline);
    speechStatus.textContent = "Speech paused.";
    return true;
  },
  resume() {
    if (utterance?.kind !== "tutorial" || !synthesis?.paused) return false;
    synthesis.resume();
    utterance?.startDeadline?.();
    speechStatus.textContent = "Speaking.";
    return true;
  }
});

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

const automaticallyPresented = new WeakMap();

function playAnalysisResult(result, { documentOnly = false, automaticRequest = false } = {}) {
  if (!result || result !== getActiveAnalysisResult() || result.state === "processing") return false;
  if (automaticRequest) {
    if (automaticallyPresented.has(result)) return automaticallyPresented.get(result);
    automaticallyPresented.set(result, false);
  }
  const text = documentOnly ? result.documentText : withImageWarnings(result.spokenText || result.text, result.warnings);
  const played = narrateResult(text, {
    lang: result.speechLocale ?? playbackLocale(outputMode()), kind: "analysis-result",
    segments: documentOnly ? result.documentSegments : result.speechSegments,
    onFinished: reason => {
      if (reason !== "error" || result !== getActiveAnalysisResult()) return;
      if (documentOnly) setResultAnnouncement("Playback failed. The recognized text is in Results.");
      else announceAnalysisResult(result);
    }
  });
  if (automaticRequest) automaticallyPresented.set(result, played);
  if (!played && documentOnly) {
    setResultAnnouncement(session ? "Stop listening before reading the document aloud."
      : "Document speech is unavailable. The recognized text is in Results.");
  }
  return played;
}

function repeatResult(mode = outputMode()) {
  if (lastAssistantSpeech) {
    const played = narrateResult(lastAssistantSpeech.text, {
      lang: lastAssistantSpeech.lang ?? playbackLocale(mode),
      segments: lastAssistantSpeech.segments,
      kind: "assistant-reply"
    });
    if (!played) {
      setVoiceStatus(session
        ? "Microphone active. Stop listening before playing the result."
        : "Microphone off. Speech playback is unavailable. The current reply is in the AI Assistant panel.");
    }
    return;
  }
  const result = getActiveAnalysisResult();
  if (result?.state === "processing") return;
  const played = result ? playAnalysisResult(result) : narrateResult(resultSpeech(
    document.querySelector("#result-feature").textContent,
    document.querySelector("#result-message").textContent,
    document.querySelector('[data-feature][aria-pressed="true"]')?.dataset.feature,
    mode
  ), { lang: playbackLocale(mode), kind: "analysis-result" });
  if (!played) {
    setVoiceStatus(session
      ? "Microphone active. Stop listening before playing the result."
      : "Microphone off. Speech playback is unavailable. The current result is in the Results panel.");
  }
}

const helpExamples = setupCommandHelp();

function readHelp(mode = outputMode()) {
  showCommandHelp();
  const preferred = mode === "hinglish" ? "mixed" : mode === "hi-IN" ? "hi" : "en";
  const { text, key } = helpExamples(preferred);
  if (!text) {
    setVoiceStatus("No command examples match these filters.");
  } else if (!speakText(text, { lang: key === "hi" ? "hi-IN" : key === "mixed" ? "en-IN" : "en-US" })) {
    setVoiceStatus(session
      ? "Microphone active. Stop listening before playing the instructions."
      : "Microphone off. Speech playback is unavailable. Instructions are visible in Voice command help.");
  }
}

const languageIntents = {
  bothHindi: "hi-IN", bothEnglish: "en-IN", bothUS: "en-US", bothHinglish: "hinglish",
  speakHindi: "hi-IN", speakEnglish: "en-IN", speakHinglish: "hinglish"
};

function runNavigation(intent, mode) {
  if (intent === "home") onboarding.closeToHome();
  const confirmation = applyInterfaceCommand(intent);
  if (confirmation !== null) {
    return navigationConfirmation(intent, mode, confirmation);
  }
  if (Object.hasOwn(languageIntents, intent)) {
    const selected = languageIntents[intent];
    if (intent.startsWith("both")) language.value = selected;
    output.value = selected;
    updateLanguageSettings();
    savePreferences();
    return navigationConfirmation(intent.startsWith("both") ? "bothLanguage" : "outputLanguage", selected);
  }
  if (intent === "slower" || intent === "faster") {
    const rates = [...rate.options].map(option => option.value);
    const next = rates.indexOf(rate.value) + (intent === "slower" ? -1 : 1);
    if (!rates[next]) return navigationConfirmation("rateLimit", mode);
    rate.value = rates[next];
    savePreferences();
  } else if (intent === "status") {
    const camera = document.querySelector("#camera-state").textContent;
    return `${status.textContent} ${camera}. ${document.querySelector("#result-state").textContent}.`;
  } else if (intent === "handsOn" || intent === "handsOff" || intent === "listenStop") {
    if (intent !== "listenStop") {
      handsToggle.checked = intent === "handsOn";
      savePreferences();
    }
    if (intent !== "handsOn") endListening("Listening stopped.");
    updateVoiceControls();
  } else if (intent === "tutorial" || intent === "instructions") {
    endListening("Listening stopped.");
    onboarding.open();
    onboarding.play();
    return "";
  } else {
    return null;
  }
  return navigationConfirmation(intent, mode);
}

export async function runVoiceCommand(command, mode = outputMode()) {
  if (session || leaving || cameraCommand || naturalQuery) {
    return false;
  }
  const intents = Array.isArray(command) ? command : [command];
  if (!intents.length) return false;
  if (intents.length === 1 && !cameraCommands.has(intents[0]) && !features.has(intents[0]) &&
      !["repeat", "quiet", "help"].includes(intents[0])) {
    const response = runNavigation(intents[0], mode);
    if (response === null) return false;
    if (response) {
      const message = outputMode();
      const announce = () => {
        if (!document.querySelector("#settings-dialog").open) setVoiceStatus(`Microphone off. ${response}`);
        else document.querySelector("#settings-status").textContent = response;
      };
      if (!speakText(response, {
        lang: playbackLocale(message), onFinished: reason => { if (reason === "error") announce(); }
      })) announce();
    }
    return true;
  }
  if (intents.some(intent => !cameraCommands.has(intent) && !features.has(intent)) &&
      !(intents.length === 1 && ["repeat", "quiet", "help"].includes(intents[0]))) return false;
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
  let analyze = false;
  const hasFeatureIntent = intents.some(intent => features.has(intent));
  const hasAnalysisIntent = intents.some(isAnalysisFeature);
  narratingAnalysisCapture = hasAnalysisIntent || (!hasFeatureIntent && imageAnalysis.armed);
  if (!hasAnalysisIntent) setOperation("Carrying out command.");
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
        if (outcome.code === "captured" && !hasFeatureIntent && imageAnalysis.armed) analyze = true;
        const analyzingCapture = outcome.code === "captured" && (analyze || hasAnalysisIntent);
        if (!analyzingCapture &&
            (outcome.code !== "ready" || !intents.some(action => action === "capture" || action === "retake"))) {
          spoken.push(cameraResponse(outcome, mode));
        }
        if (outcome.code === "captured" && !analyzingCapture) {
          const guidance = takeQualityNarration(mode);
          if (guidance) spoken.push(guidance);
        }
        if (!["ready", "captured", "stopped"].includes(outcome.code)) {
          if (document.querySelector("#camera-message").textContent !== outcome.message) {
            setVoiceStatus(`Microphone off. ${outcome.message}`, true);
          }
          break;
        }
      } else if (isAnalysisFeature(intent)) {
        selectFeature(document.querySelector(`[data-feature="${intent}"]`), { source: "voice" });
        analyze = true;
      } else {
        document.querySelector(`[data-feature="${intent}"]`).click();
        spoken.push(resultSpeech(document.querySelector("#result-feature").textContent,
          document.querySelector("#result-message").textContent, intent, mode));
      }
    }
    if (analyze) {
      const pending = imageAnalysis.start({ forceSpeech: true, locale: mode });
      if (pending) await pending;
    } else {
      const text = spoken.join(" ");
      if (text && !speakText(text, {
        lang: playbackLocale(mode), onFinished: reason => {
          if (reason === "error") setVoiceStatus(`Microphone off. ${text}`);
        }
      })) setVoiceStatus(`Microphone off. ${text}`);
    }
    return true;
  } catch {
    if (!workflow.signal.aborted) {
      voiceDiagnostic("command execution failed", { intents });
      setVoiceStatus("Microphone off. The command could not be completed. Check the controls and try again.", true);
    }
    return false;
  } finally {
    if (cameraCommand === workflow) {
      cameraCommand = null;
      narratingAnalysisCapture = false;
      setOperation();
      updateVoiceControls();
      scheduleRestart();
    }
  }
}

function finishListening(current) {
  if (session !== current) return;
  clearTimeout(current.timer);
  session = null;
  const mode = outputMode(current.mode);
  if (current.transcript && !current.message) {
    const { normalized, intents } = interpretCommand(current.transcript);
    voiceDiagnostic("command interpreted", { raw: current.transcript, normalized, intents });
    const companionActive = document.documentElement?.dataset?.companionActive === "true";
    const isVisualFeatureOnly = intents.length > 0 && intents.every(i => features.has(i));
    // Phase L20/L22: When the unified conversational assistant is active, visual questions
    // ("What is this", "Read this label", "What is in front of me", "Kya likha hai", etc.)
    // route to the LangGraph + Local VLM + Targeted OCR conversational agent instead of legacy
    // single-tool clicks, while local UI/camera controls remain deterministic and instant.
    if (intents.length && !(companionActive && isVisualFeatureOnly)) {
      hands.commandReceived();
      cue("recognized");
      setMicrophoneState("Microphone off. Command recognized.");
      void runVoiceCommand(intents, mode).finally(scheduleRestart);
      return;
    }
    const queryController = new AbortController();
    const queryEvent = new CustomEvent("visionassistant:voice-query", {
      cancelable: true,
      detail: {
        transcript: current.transcript,
        normalized,
        mode,
        signal: queryController.signal,
        setStatus(message, error = false) {
          setVoiceStatus(`Microphone off. ${message}`, error);
        },
        setOperation(message = "") {
          setOperation(message);
        },
        cue(type) {
          cue(type);
        },
        speak(text, { lang, segments, onFinished } = {}) {
          lastAssistantSpeech = { text, lang: lang ?? playbackLocale(mode), segments };
          const hasVoiceList = (synthesis?.getVoices?.()?.length ?? 0) > 0;
          return speakText(text, {
            lang: lang ?? playbackLocale(mode),
            segments,
            kind: "assistant-reply",
            requireVoice: hasVoiceList,
            onFinished
          });
        },
        async capturePhoto() {
          if (queryController.signal.aborted) return { code: "aborted", message: "Capture cancelled." };
          return runVoiceCameraAction("capture", queryController.signal);
        },
        accept(promise) {
          naturalQuery = queryController;
          hands.commandReceived();
          cue("recognized");
          updateVoiceControls();
          Promise.resolve(promise).finally(() => {
            if (naturalQuery === queryController) {
              naturalQuery = null;
              setOperation();
              updateVoiceControls();
              scheduleRestart();
            }
          });
        }
      }
    });
    document.dispatchEvent(queryEvent);
    if (queryEvent.defaultPrevented) {
      return;
    }
    hands.commandReceived();
    cue("error");
    setMicrophoneState("Microphone off. Command not recognized. Try again or open Voice command help.", true);
    speakText(responseText("unknown", mode), { lang: playbackLocale(mode) });
    scheduleRestart();
    return;
  }
  const code = current.errorCode ?? "no-speech";
  if (current.suspendedForSpeech) {
    setMicrophoneState("Microphone paused while assistant speaks.");
    return;
  }
  if (hands.active && !current.stopping && code === "no-speech" && hands.retrySilence()) {
    setMicrophoneState("Hands-free session active. Waiting for the next command.");
    scheduleRestart();
    return;
  }
  const wasHandsFree = hands.active || current.automatic;
  const message = current.message ?? errors["no-speech"];
  hands.end();
  cue(current.userStopped ? "stopped" : "error");
  setMicrophoneState(`Microphone off. ${message}${wasHandsFree && !current.userStopped ? " Start a new session to retry." : ""}`, !current.userStopped);
  if (!current.userStopped) {
    const key = ["language-not-supported", "language-unavailable"].includes(code) ? "language" : code;
    speakText(responseText(key, mode) || responseText("recognitionError", mode), { lang: playbackLocale(mode) });
  }
}

function endListening(message = "Listening stopped.", { immediate = false } = {}) {
  const restoreFocus = document.activeElement === sessionStop;
  hands.end();
  if (pendingStart !== undefined) {
    clearTimeout(pendingStart);
    pendingStart = undefined;
    feedback.cancel();
  }
  const current = session;
  if (immediate) session = null;
  if (current && !current.stopping) {
    current.stopping = true;
    current.userStopped = true;
    current.message = message;
    current.transcript = "";
    clearTimeout(current.timer);
    current.recognition.abort();
  }
  if (!session) cue("stopped");
  setMicrophoneState(session ? "Stopping the microphone." : `Microphone off. ${message}`);
  if (restoreFocus) startButton.focus();
}

function beginListening(automatic = false) {
  if (session || cameraCommand || naturalQuery || imageAnalysis.busy || pendingStart || !Recognition || !window.isSecureContext ||
      leaving || document.hidden || (automatic && !hands.active)) return;
  if (automatic && (utterance || synthesis?.speaking || synthesis?.pending)) {
    if (!utterance) endListening("Speech playback is still active. Start Hands-Free Session manually to continue.");
    return;
  }
  hands.awaitCommand();
  cue("listening");
  const delay = feedback.wait();
  if (delay) {
    pendingStart = setTimeout(() => {
      pendingStart = undefined;
      startRecognition(automatic);
    }, delay);
    setMicrophoneState("Preparing the microphone.");
  } else {
    startRecognition(automatic);
  }
}

function startRecognition(automatic) {
  if (session || leaving || document.hidden || (automatic && !hands.active)) return;
  if (cameraCommand || naturalQuery || imageAnalysis.busy) {
    updateVoiceControls();
    return;
  }
  if (utterance || synthesis?.speaking || synthesis?.pending) {
    endListening("Wait for speech playback to stop, then start listening again.");
    return;
  }
  const mode = language.value;
  let current;
  try {
    const recognition = new Recognition();
    current = { recognition, mode, automatic };
    session = current;
    recognition.lang = mode === "hinglish" ? hinglish.value : mode;
    voiceDiagnostic("recognition starting", { mode, locale: recognition.lang });
    recognition.continuous = false;
    recognition.interimResults = false;
    if (!automatic) {
      transcriptText.textContent = "";
      transcriptLine.hidden = true;
    }
    setMicrophoneState("Starting the microphone. Respond to the browser permission prompt if it appears.");

    recognition.onstart = () => {
      if (session !== current || current.stopping) return;
      current.listening = true;
      setMicrophoneState(hands.active ? "Microphone listening. Hands-free session active." : "Microphone listening. Say one command.");
      if (!hands.active) {
        current.timer = setTimeout(() => {
          current.stopping = true;
          current.errorCode = "no-speech";
          current.message = errors["no-speech"];
          current.transcript = "";
          setMicrophoneState("Microphone stopping. No speech was heard.");
          voiceDiagnostic("recognition error", { code: "no-speech", locale: recognition.lang });
          recognition.abort();
        }, 12000);
      }
    };
    recognition.onresult = event => {
      if (session !== current || current.stopping || current.transcript) return;
      const result = event.results[event.resultIndex];
      if (result?.isFinal && result[0].transcript.trim()) {
        current.transcript = result[0].transcript;
        transcriptText.lang = recognition.lang;
        transcriptText.textContent = current.transcript;
        transcriptLine.hidden = false;
        clearTimeout(current.timer);
        recognition.stop();
      }
    };
    recognition.onnomatch = () => {
      if (session !== current || current.stopping) return;
      current.message = errors.nomatch;
      current.errorCode = "unknown";
      voiceDiagnostic("recognition error", { code: "nomatch", locale: recognition.lang });
    };
    recognition.onerror = event => {
      if (session !== current || current.stopping) return;
      current.errorCode = event.error;
      current.message = Object.hasOwn(errors, event.error) ? errors[event.error]
        : "Speech recognition failed. Select Start Listening to try again.";
      if (automatic && ["not-allowed", "service-not-allowed", "aborted"].includes(event.error)) {
        current.message += " The browser may require you to start listening manually.";
      }
      voiceDiagnostic("recognition error", { code: event.error, locale: recognition.lang });
    };
    recognition.onend = () => finishListening(current);
    recognition.start();
  } catch (error) {
    const message = automatic ? "The browser could not restart recognition. Start Hands-Free Session manually to continue."
      : error.name === "NotAllowedError" ? errors["not-allowed"]
      : "Speech recognition could not start. Check browser microphone settings and try again.";
    voiceDiagnostic("recognition error", { code: error.name, locale: current?.recognition.lang });
    if (current) {
      current.errorCode = error.name === "NotAllowedError" ? "not-allowed" : "recognitionError";
      current.message = message;
      finishListening(current);
    } else {
      hands.end();
      setMicrophoneState(`Microphone off. ${message}`);
      speakText(message);
    }
  }
}

function startListening() {
  if (session || cameraCommand || naturalQuery || imageAnalysis.busy || pendingStart || hands.active || !Recognition ||
      !window.isSecureContext || leaving || document.hidden) return;
  stopSpeaking();
  feedback.unlock();
  if (synthesis?.speaking || synthesis?.pending) {
    // Browser speechSynthesis.cancel() can take one event-loop tick on macOS Chrome/Safari.
    setVoiceStatus("Microphone starting after stopping speech.");
    setTimeout(() => {
      if (session || cameraCommand || naturalQuery || imageAnalysis.busy || pendingStart || leaving || document.hidden) return;
      if (synthesis?.speaking || synthesis?.pending) {
        setVoiceStatus("Microphone off. Wait for speech playback to stop, then try Start Listening again.", true);
        return;
      }
      if (handsToggle.checked) hands.start(Number(handsTimeout.value));
      beginListening();
    }, 90);
    return;
  }
  if (handsToggle.checked) hands.start(Number(handsTimeout.value));
  beginListening();
}

function resetMicrophoneStatus() {
  setMicrophoneState(!window.isSecureContext
    ? "Microphone off. Voice recognition requires HTTPS or localhost."
    : Recognition ? "Microphone off." : "Microphone off. This browser does not support speech recognition.");
}

startButton.addEventListener("click", startListening);
settingsListen.addEventListener("click", startListening);
for (const button of [stopButton, settingsStop, sessionStop]) {
  button.addEventListener("click", () => {
    if (session || pendingStart || hands.active) endListening();
  });
}
for (const id of ["#speech-repeat", "#result-repeat"]) {
  document.querySelector(id).addEventListener("click", () => repeatResult());
}
document.querySelector("#ocr-read").addEventListener("click", () => {
  const result = getActiveAnalysisResult();
  if (result?.documentText?.trim()) playAnalysisResult(result, { documentOnly: true });
});
for (const id of ["#speech-stop", "#result-stop", "#settings-speech-stop"]) {
  document.querySelector(id).addEventListener("click", () => {
    stopSpeaking();
    if (!session) setVoiceStatus("Microphone off. Speech playback stopped.");
  });
}
document.querySelector("#speech-help").addEventListener("click", () => readHelp());
for (const control of [language, output, hinglish, rate, handsTimeout]) {
  control.addEventListener("change", () => {
    updateLanguageSettings();
    savePreferences();
  });
}
handsToggle.addEventListener("change", () => {
  if (!handsToggle.checked && hands.active) endListening();
  updateVoiceControls();
  savePreferences();
});
synthesis?.addEventListener?.("voiceschanged", updateLanguageSettings);
updateLanguageSettings();
automatic.addEventListener("click", () => {
  const enabled = automatic.getAttribute("aria-pressed") !== "true";
  automatic.setAttribute("aria-pressed", String(enabled));
  updateAutomaticButton();
  savePreferences();
  if (enabled) {
    if (!session && !speakText("Automatic speech is on.")) setVoiceStatus("Microphone off. Speech playback is unavailable.");
  } else {
    stopSpeaking();
  }
});
document.addEventListener("visionassistant:reset", () => {
  endListening("Preferences reset.");
  stopSpeaking();
  language.value = "en-IN";
  output.value = "follow";
  hinglish.value = "hi-IN";
  rate.value = "1";
  handsToggle.checked = false;
  handsTimeout.value = "30000";
  automatic.setAttribute("aria-pressed", "false");
  updateAutomaticButton();
  updateLanguageSettings();
  updateVoiceControls();
  savePreferences();
});

function takeQualityNarration(mode) {
  if (!lastQuality || Date.now() - lastQualityNarration < 5000) return "";
  lastQualityNarration = Date.now();
  return imageQualityMessage(lastQuality, mode);
}

document.addEventListener("pointerdown", feedback.unlock);
document.addEventListener("keydown", feedback.unlock);
document.addEventListener("visionassistant:preferences", event => {
  if (event.detail.audio) feedback.unlock();
  else feedback.cancel();
  if (!event.detail.guidance) {
    lastQuality = "";
    guidanceStatus.hidden = true;
  }
});
document.addEventListener("visionassistant:image", () => {
  lastQuality = "";
  guidanceStatus.hidden = true;
});
document.addEventListener("visionassistant:quality", event => {
  if (!getInterfacePreferences().guidance || imageAnalysis.busy || narratingAnalysisCapture) return;
  lastQuality = estimateImageQuality(event.detail);
  const message = imageQualityMessage(lastQuality, outputMode());
  guidanceStatus.textContent = message ? `Approximate quality estimate. ${message}` : "";
  guidanceStatus.hidden = !message;
});
document.addEventListener("visionassistant:feature", event => {
  const { label, message, feature } = event.detail;
  cue("success");
  if (!cameraCommand && !isAnalysisFeature(feature)) automaticSpeech(resultSpeech(label, message, feature, outputMode()));
});
document.addEventListener("visionassistant:camera-progress", event => {
  if (event.detail === "capturing") cue("processing");
});
document.addEventListener("visionassistant:camera", event => {
  const { code } = event.detail;
  voiceDiagnostic("camera state", { status: code });
  if (code === "ready" || code === "captured" || code === "stopped") cue(code);
  else if (!["off", "noAlternative"].includes(code)) cue("error");
  if (!cameraCommand && !(code === "captured" && imageAnalysis.busy)) {
    const mode = outputMode();
    const guidance = code === "captured" && automatic.getAttribute("aria-pressed") === "true"
      ? takeQualityNarration(mode) : "";
    const announcement = document.querySelector("#camera-announcement");
    const visualText = [event.detail.message, code === "captured" && !guidanceStatus.hidden
      ? guidanceStatus.textContent : ""].filter(Boolean).join(" ");
    const announce = () => {
      if (cameraOutcome === event.detail) announcement.textContent = visualText;
    };
    if (automatic.getAttribute("aria-pressed") === "true" &&
        speakText([cameraResponse(event.detail, mode), guidance].filter(Boolean).join(" "), {
          onFinished: reason => { if (reason === "error") announce(); }
        })) {
      announcement.textContent = "";
    } else announce();
  } else document.querySelector("#camera-announcement").textContent = "";
});
document.addEventListener("visionassistant:result", event => {
  lastAssistantSpeech = null;
  const { state, managed } = event.detail;
  if (state === "processing") {
    cue("processing");
    if (managed) updateVoiceControls();
  }
  else if (["success", "noResult", "lowConfidence"].includes(state)) cue("success");
  else if (!["noImage", "cancelled"].includes(state)) cue("error");
  if (!managed && automatic.getAttribute("aria-pressed") === "true" &&
      playAnalysisResult(event.detail, { automaticRequest: true })) event.preventDefault();
});
document.addEventListener("visionassistant:tutorial", () => {
  if (hands.active || session || pendingStart) endListening();
});

// Phase L20/L27: Suspend & resume conversational microphone cleanly across TTS playback
// without destroying the active hands-free session (`hands.end()`).
let micSuspendedTimer = null;
document.addEventListener("visionassistant:mic-suspend", () => {
  clearTimeout(micSuspendedTimer);
  if (pendingStart !== undefined) {
    clearTimeout(pendingStart);
    pendingStart = undefined;
  }
  const current = session;
  if (current && !current.stopping) {
    current.stopping = true;
    current.suspendedForSpeech = true;
    current.transcript = "";
    clearTimeout(current.timer);
    try { current.recognition.abort(); } catch { /* ignore */ }
  }
});
document.addEventListener("visionassistant:mic-resume", () => {
  clearTimeout(micSuspendedTimer);
  if (!hands.active || leaving || document.hidden) return;
  micSuspendedTimer = setTimeout(() => {
    if (!hands.active || session || pendingStart || naturalQuery || cameraCommand || imageAnalysis.busy) return;
    if (utterance || synthesis?.speaking || synthesis?.pending) return;
    beginListening(true);
  }, 220);
});
document.addEventListener("visionassistant:start-conversational-listening", () => {
  if (!Recognition || !window.isSecureContext || leaving || document.hidden) return;
  if (session || pendingStart || naturalQuery || cameraCommand || imageAnalysis.busy) return;
  if (!hands.active) {
    hands.start(Math.max(Number(handsTimeout?.value || 60000), 60000));
  }
  if (utterance || synthesis?.speaking || synthesis?.pending) return;
  beginListening(true);
});
document.addEventListener("visionassistant:stop-conversational-listening", () => {
  clearTimeout(micSuspendedTimer);
  if (session || pendingStart || hands.active) {
    endListening("Conversational listening stopped.");
  }
});

function cleanUpSpeech(message) {
  endListening(message, { immediate: true });
  cameraCommand?.abort();
  cameraCommand = null;
  naturalQuery?.abort();
  naturalQuery = null;
  narratingAnalysisCapture = false;
  setOperation();
  stopSpeaking();
  feedback.suspend();
  updateVoiceControls();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) cleanUpSpeech("Listening ended because the page was hidden.");
});
window.addEventListener("pagehide", () => {
  leaving = true;
  cleanUpSpeech("Listening ended.");
}, { capture: true });
window.addEventListener("pageshow", event => {
  if (event.persisted) {
    leaving = false;
    resetMicrophoneStatus();
  }
});
const imageAnalysis = setupImageAnalysis({
  selectedLanguage: outputMode,
  deferCapture: () => Boolean(cameraCommand),
  stopNarration: () => stopSpeaking("analysis-result"),
  onIdle() {
    updateVoiceControls();
    scheduleRestart();
  },
  narrate(result, force) {
    if (!force && automatic.getAttribute("aria-pressed") !== "true") return false;
    return playAnalysisResult(result, { automaticRequest: true });
  }
});
resetMicrophoneStatus();
