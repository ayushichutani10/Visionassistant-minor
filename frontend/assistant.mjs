import { apiClient, validateBackendBaseUrl } from "./api-client.mjs";
import {
  agentClient,
  AgentClientError,
  BACKEND_URL_STORAGE_KEY,
  resolveConfiguredBackendUrl
} from "./agent-client.mjs";
import { createAssistantController, ASSISTANT_STATES } from "./assistant-controller.mjs";
import { autoCaptureFrame, guidanceText } from "./auto-capture.mjs";
import { clearOverlayCanvas, renderEvidenceOverlay } from "./camera-overlay.mjs";
import {
  createBrowserHapticProvider,
  createConnectivityMonitor,
  detectDeviceCapabilities,
  parseLaunchParams
} from "./device-providers.mjs";
import { parseDirectVoiceControl, recordBoundedWavClip } from "./speech-input.mjs";
import { createSpeechService, normalizeSpeechLocale } from "./speech-service.mjs";
import { createForegroundWakeWord, stripWakePhrase } from "./wake-word.mjs";

const COMPANION_PREFS_KEY = "visionassistant.companion";
const DEFAULT_COMPANION_PREFS = {
  volume: 1,
  preferredVoice: "",
  awarenessMode: "conversational",
  liveVisionVerbosity: "changes",
  autoCapture: true,
  continuousConversation: true,
  wakeWord: false
};

const READING_QUERY_RE = /\b(?:read|written|label|bottle|text|ingredient|direction|instruction|mrp|price|expir|pack|packet|smaller text|heading|sign|menu|receipt|medicine|likha|padho|vaasi|padi)\b|लिखा|पढ़|पढ़|எழுத|படி/i;
const CURRENCY_QUERY_RE = /\b(?:currenc(?:y|ies)|bank ?notes?|money|cash|denominations?|rupees?|kitn[ae] (?:rupaye |rupay |rupe |rs )?(?:ka|ke|ki) (?:note|not)|kaun ?sa note|(?:what|which) (?:rupee )?note|(?:value|worth) of (?:this|the|that) note|(?:10|20|50|100|200|500|2000) (?:rupee|rs|inr|ka|ke|rooba|roobai) (?:note|not|nottu|notta)|roobai|nottu)\b|मुद्रा|नोट|रुपये|रुपए|पैसे|நோட்டு|ரூபாய்|பணம்/i;

function recordDiagnosticEvent(entry) {
  try {
    const store = globalThis.__VISION_DIAGNOSTICS__ ?? (globalThis.__VISION_DIAGNOSTICS__ = []);
    store.push({ at: new Date().toISOString(), ...entry });
    if (store.length > 30) store.splice(0, store.length - 30);
  } catch {
    // Non-fatal in locked environments.
  }
}

const LOCALIZED_VOICE_STATUS = {
  en: {
    acknowledgement: "Let me check.",
    acknowledgementCurrency: "Let me check. Please hold one note in front of the camera.",
    processing: "Let me check.",
    capturedAnalyzing: "Photo captured. Let me identify the object.",
    capturedReading: "Photo captured. Let me read that.",
    capturedCurrency: "Photo captured. Checking the denomination.",
    stillChecking: "I'm still checking. Please wait a moment.",
    timeout: "I'm taking longer than expected. You can ask me to try again.",
    capturing: "No photo captured yet. Starting the camera to take a photo for your request.",
    captureFallback: "You can also select Upload Photo to choose an image.",
    offline: "I cannot connect to the visual assistant right now.",
    cancelled: "Action cancelled.",
    wakeOnly: "I'm listening. What can I help you with?",
    disabledFallback: "Using single-photo analysis because the conversational assistant is disabled.",
    cameraDenied: "Camera permission was denied. You can allow camera access in browser settings or tap Upload Photo to analyze an image instead.",
    micDenied: "Microphone permission was denied. Allow microphone access in settings, or type your question in Manual Tools.",
    helpSpoken: "You can say: What is in my hand, Read this label, Check expiry date, Check framing, Watch for bottle, Try again, Repeat, or Stop."
  },
  hi: {
    acknowledgement: "मैं देख रहा हूँ।",
    acknowledgementCurrency: "मैं देख रहा हूँ। कृपया कैमरे के सामने एक पूरा नोट पकड़ें।",
    processing: "मैं देख रहा हूँ।",
    capturedAnalyzing: "तस्वीर ले ली गई है। मैं वस्तु की पहचान कर रहा हूँ।",
    capturedReading: "तस्वीर ले ली गई है। मैं इसे पढ़ रहा हूँ।",
    capturedCurrency: "तस्वीर ले ली गई है। नोट का मूल्य जाँचा जा रहा है।",
    stillChecking: "मैं अभी जाँच रहा हूँ। कृपया एक पल प्रतीक्षा करें।",
    timeout: "इसमें अपेक्षा से अधिक समय लग रहा है। आप फिर से कोशिश करने के लिए कह सकते हैं।",
    capturing: "अभी कोई फोटो नहीं है। आपके अनुरोध के लिए कैमरा चालू किया जा रहा है।",
    captureFallback: "आप फोटो अपलोड करने का विकल्प भी चुन सकते हैं।",
    offline: "मैं अभी विज़ुअल असिस्टेंट से कनेक्ट नहीं हो पा रहा हूँ।",
    cancelled: "कार्रवाई रद्द कर दी गई है।",
    wakeOnly: "मैं सुन रहा हूँ। मैं आपकी क्या मदद कर सकता हूँ?",
    disabledFallback: "संवादात्मक सहायक बंद है, इसलिए एकल-फोटो विश्लेषण का उपयोग किया जा रहा है।",
    cameraDenied: "कैमरा अनुमति नहीं मिली। ब्राउज़र सेटिंग में कैमरा अनुमति दें या फोटो अपलोड करें।",
    micDenied: "माइक्रोफ़ोन अनुमति नहीं मिली। सेटिंग में अनुमति दें या मैनुअल टूल में प्रश्न टाइप करें।",
    helpSpoken: "आप पूछ सकते हैं: मेरे हाथ में क्या है, यह लेबल पढ़ो, एक्सपायरी डेट बताओ, फ्रेम जाँचो, फिर से कोशिश करो, दोहराओ, या रुको।"
  },
  ta: {
    acknowledgement: "பார்க்கிறேன்.",
    acknowledgementCurrency: "பார்க்கிறேன். தயவுசெய்து கேமராவின் முன் ஒரு முழு நோட்டைப் பிடிக்கவும்.",
    processing: "பார்க்கிறேன்.",
    capturedAnalyzing: "படம் எடுக்கப்பட்டது. பொருளை அடையாளம் காண்கிறேன்.",
    capturedReading: "படம் எடுக்கப்பட்டது. அதை வாசிக்கிறேன்.",
    capturedCurrency: "படம் எடுக்கப்பட்டது. நோட்டின் மதிப்பைச் சரிபார்க்கிறேன்.",
    stillChecking: "நான் இன்னும் சரிபார்க்கிறேன். சிறிது காத்திருங்கள்.",
    timeout: "எதிர்பார்த்ததை விட அதிக நேரம் எடுக்கிறது. மீண்டும் முயற்சிக்கச் சொல்லலாம்.",
    capturing: "இன்னும் படம் எடுக்கப்படவில்லை. உங்கள் கோரிக்கைக்காக கேமராவைத் தொடங்குகிறேன்.",
    captureFallback: "படத்தை பதிவேற்றும் விருப்பத்தையும் பயன்படுத்தலாம்.",
    offline: "இப்போது காட்சி உதவியாளருடன் இணைக்க முடியவில்லை.",
    cancelled: "செயல் ரத்து செய்யப்பட்டது.",
    wakeOnly: "நான் கேட்கிறேன். நான் என்ன உதவ வேண்டும்?",
    disabledFallback: "உரையாடல் உதவியாளர் முடக்கப்பட்டுள்ளது; ஒற்றை-பட பகுப்பாய்வைப் பயன்படுத்துகிறேன்.",
    cameraDenied: "கேமரா அனுமதி மறுக்கப்பட்டது. உலாவி அமைப்புகளில் அனுமதிக்கவும் அல்லது படத்தை பதிவேற்றவும்.",
    micDenied: "மைக்ரோஃபோன் அனுமதி மறுக்கப்பட்டது. அமைப்புகளில் அனுமதிக்கவும் அல்லது கேள்வியை தட்டச்சு செய்யவும்.",
    helpSpoken: "நீங்கள் கேட்கலாம்: என் கையில் என்ன இருக்கிறது, இதை வாசி, காலாவதி தேதி, கேமரா நிலை, மீண்டும் முயற்சி செய், மீண்டும் சொல், அல்லது நிறுத்து."
  }
};

function mapLocaleToBackendLang(locale) {
  if (locale === "hi-IN" || locale === "hinglish" || locale === "hi") return "hi";
  if (locale === "ta-IN" || locale === "ta") return "ta";
  return "en";
}

function selectedExplicitLanguage() {
  const output = document.querySelector("#speech-output")?.value;
  if (!output || output === "follow") return null;
  return mapLocaleToBackendLang(output);
}

function selectedAcceptLanguage(overrideMode = null) {
  const output = document.querySelector("#speech-output")?.value;
  const recognition = overrideMode || document.querySelector("#speech-language")?.value || "en-IN";
  const chosen = !output || output === "follow" ? recognition : output;
  return mapLocaleToBackendLang(chosen);
}

function inferStatusLanguage(transcript, fallbackLang = "en") {
  if (/\p{Script=Tamil}/u.test(transcript)) return "ta";
  if (/\p{Script=Devanagari}/u.test(transcript)) return "hi";
  if (/\b(?:yah|yeh|ye|kya|hai|hain|mein|dikh|saamne|samne|likha|padho|batao|nahi|nahin|rakha|kab)\b/i.test(transcript)) {
    return "hi";
  }
  if (/\b(?:idhu|ithu|indha|intha|enna|irukku|iruku|padam|padathula|sollu|vaasi|padi)\b/i.test(transcript)) {
    return "ta";
  }
  return fallbackLang;
}

function selectedSpeechRate() {
  const value = Number.parseFloat(document.querySelector("#speech-rate")?.value ?? "1");
  return Number.isFinite(value) && value >= 0.5 && value <= 2 ? value : 1;
}

function isAutomaticSpeechEnabled() {
  return document.querySelector("#speech-automatic")?.getAttribute("aria-pressed") === "true";
}

function selectedOcrProfile() {
  return document.querySelector("#ocr-profile")?.value || "en,hi,ta";
}

function isCameraVideoLive() {
  const video = document.querySelector("#camera-video");
  return Boolean(video && !video.hidden && video.srcObject && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0);
}

function enableVoiceFirstSpeechDefault() {
  const mode = document.documentElement?.getAttribute?.("data-mode") ?? "voice";
  if (mode !== "voice") return;
  let savedExplicitOff = false;
  try {
    const raw = globalThis.localStorage?.getItem?.("visionassistant.speech");
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Object.hasOwn(parsed, "automatic") && parsed.automatic === false) {
        savedExplicitOff = true;
      }
    }
  } catch {
    // Storage unavailable; proceed with Voice First audio-on default.
  }
  const automaticBtn = document.querySelector("#speech-automatic");
  if (!savedExplicitOff && automaticBtn) {
    automaticBtn.setAttribute("aria-pressed", "true");
    if (automaticBtn.lastElementChild) automaticBtn.lastElementChild.textContent = "On";
  }
}

export function setupAssistant({
  client = agentClient,
  legacyClient = apiClient,
  getPhoto = () => (typeof globalThis.getCapturedCameraImage === "function" ? globalThis.getCapturedCameraImage() : null),
  autoProbe = true,
  enableStreaming = false
} = {}) {
  const panel = document.querySelector("#assistant-panel");
  const companionHome = document.querySelector("#companion-home");
  if (!panel && !companionHome) return null;

  // Enable spoken responses by default in Voice First mode unless explicitly muted.
  enableVoiceFirstSpeechDefault();

  const queryInput = document.querySelector("#assistant-query");
  const sendPhotoBtn = document.querySelector("#assistant-send-photo");
  const sendFollowupBtn = document.querySelector("#assistant-send-followup");
  const useVoiceBtn = document.querySelector("#assistant-use-voice");
  const speakBtn = document.querySelector("#assistant-speak");
  const stopSpeechBtn = document.querySelector("#assistant-stop-speech");
  const cancelBtn = document.querySelector("#assistant-cancel");
  const retryBtn = document.querySelector("#assistant-retry");
  const clearBtn = document.querySelector("#assistant-clear");
  const newSessionBtn = document.querySelector("#assistant-new-session");
  const sessionBadge = document.querySelector("#assistant-session-badge");
  const capabilityNote = document.querySelector("#assistant-capability-note");
  const outputBox = document.querySelector("#assistant-output");
  const statusLine = document.querySelector("#assistant-status");
  const responseBox = document.querySelector("#assistant-response");
  const warningsBox = document.querySelector("#assistant-warnings-box");
  const warningsList = document.querySelector("#assistant-warnings");
  const historyDetails = document.querySelector("#assistant-history-details");
  const historyList = document.querySelector("#assistant-history");
  const turnCount = document.querySelector("#assistant-turn-count");
  const announcement = document.querySelector("#assistant-announcement");
  const backendBadge = document.querySelector("#backend-badge");
  const backendUrlInput = document.querySelector("#backend-url");
  const backendSaveBtn = document.querySelector("#backend-save");
  const backendCheckBtn = document.querySelector("#backend-check");
  const backendReadinessStatus = document.querySelector("#backend-readiness-status");

  // Phase R2 minimal Voice First home controls
  const assistToggleBtn = document.querySelector("#assist-toggle");
  const assistToggleLabel = document.querySelector("#assist-toggle-label");
  const assistAskBtn = document.querySelector("#assist-ask");
  const assistRepeatBtn = document.querySelector("#assist-repeat");
  const assistAudioCheckBtn = document.querySelector("#assist-audio-check");
  const assistGuidanceBtn = document.querySelector("#assist-guidance");
  const assistUploadBtn = document.querySelector("#assist-upload");
  const assistCancelBtn = document.querySelector("#assist-cancel");
  const assistHelpBtn = document.querySelector("#assist-help");
  const assistAudioRecoverBtn = document.querySelector("#assist-audio-recover");
  const assistPauseBtn = document.querySelector("#assist-pause");
  const companionConnectivityBanner = document.querySelector("#companion-connectivity-banner");
  const companionConnectivityText = document.querySelector("#companion-connectivity-text");
  const companionShortcutBanner = document.querySelector("#companion-shortcut-banner");
  const companionShortcutText = document.querySelector("#companion-shortcut-text");
  const companionWatchBanner = document.querySelector("#companion-watch-banner");
  const companionWatchText = document.querySelector("#companion-watch-text");
  const assistClearWatchBtn = document.querySelector("#assist-clear-watch");
  const pwaInstallBtn = document.querySelector("#pwa-install-btn");
  const companionStateBadge = document.querySelector("#companion-state-badge");
  const companionServiceNote = document.querySelector("#companion-service-note");
  const companionCaptionText = document.querySelector("#companion-caption-text");
  const companionTranscriptBox = document.querySelector("#companion-transcript-box");
  const companionTranscriptText = document.querySelector("#companion-transcript-text");
  const companionHistoryDetails = document.querySelector("#companion-history-details");
  const companionHistoryList = document.querySelector("#companion-history-list");
  const companionTurnCount = document.querySelector("#companion-turn-count");
  const companionPreviewBar = document.querySelector("#companion-preview-bar");
  const companionLiveIndicator = document.querySelector("#companion-live-indicator");
  const speechMuteBtn = document.querySelector("#speech-mute-toggle");
  const manualDisclosure = document.querySelector("#manual-tools-disclosure");
  const workspaceCameraBadge = document.querySelector("#workspace-camera-badge");
  const workspaceCollapseBtn = document.querySelector("#workspace-collapse-btn");
  const workspaceBody = document.querySelector("#workspace-body");
  const workspacePlaceholder = document.querySelector("#workspace-placeholder");
  const workspaceVideo = document.querySelector("#workspace-video");
  const workspaceStillImage = document.querySelector("#workspace-still-image");
  const workspaceOverlay = document.querySelector("#workspace-overlay");
  const workspaceCaptureBanner = document.querySelector("#workspace-capture-banner");
  const workspaceThumbWrap = document.querySelector("#workspace-thumb-wrap");
  const workspaceLastFrame = document.querySelector("#workspace-last-frame");
  const workspaceTimestamp = document.querySelector("#workspace-timestamp");
  const workspaceAnalysisStatus = document.querySelector("#workspace-analysis-status");
  const workspaceModelUsed = document.querySelector("#workspace-model-used");
  const workspaceRegionMode = document.querySelector("#workspace-region-mode");
  const workspaceEvidenceSource = document.querySelector("#workspace-evidence-source");
  const workspaceFrameId = document.querySelector("#workspace-frame-id");
  const workspaceGuidance = document.querySelector("#workspace-guidance");
  const awarenessModeSelect = document.querySelector("#awareness-mode");
  const workspaceDetectionsList = document.querySelector("#workspace-detections-list");
  const workspaceTurnSource = document.querySelector("#workspace-turn-source");
  const workspaceIntent = document.querySelector("#workspace-intent");
  const workspaceLatency = document.querySelector("#workspace-latency");
  const workspaceMicState = document.querySelector("#workspace-mic-state");
  let workspaceThumbUrl = null;
  let workspaceMirrored = true;
  let lastDirectAnswerAt = 0;
  let activeVoiceTurnToken = 0;
  const quickSetupLang = document.querySelector("#quick-setup-language");
  const quickSetupAudio = document.querySelector("#quick-setup-audio");
  const speechVolumeSelect = document.querySelector("#speech-volume");
  const speechVoiceSelect = document.querySelector("#speech-voice");
  const liveVisionVerbositySelect = document.querySelector("#live-vision-verbosity");
  const autoCaptureToggle = document.querySelector("#auto-capture-toggle");
  const continuousToggle = document.querySelector("#continuous-conversation-toggle");
  const wakeWordToggle = document.querySelector("#wake-word-toggle");
  const wakeWordNote = document.querySelector("#wake-word-note");

  let companionPrefs = { ...DEFAULT_COMPANION_PREFS };
  try {
    const saved = JSON.parse(globalThis.localStorage?.getItem?.(COMPANION_PREFS_KEY) ?? "null");
    if (saved && typeof saved === "object") {
      if ([0.5, 0.75, 1].includes(Number(saved.volume))) companionPrefs.volume = Number(saved.volume);
      if (typeof saved.preferredVoice === "string") companionPrefs.preferredVoice = saved.preferredVoice;
      if (["quiet", "conversational", "awareness"].includes(saved.awarenessMode)) companionPrefs.awarenessMode = saved.awarenessMode;
      if (["changes", "detailed", "off"].includes(saved.liveVisionVerbosity)) companionPrefs.liveVisionVerbosity = saved.liveVisionVerbosity;
      if (typeof saved.autoCapture === "boolean") companionPrefs.autoCapture = saved.autoCapture;
      if (typeof saved.continuousConversation === "boolean") companionPrefs.continuousConversation = saved.continuousConversation;
      if (typeof saved.wakeWord === "boolean") companionPrefs.wakeWord = saved.wakeWord;
    }
  } catch {
    // Keep defaults if localStorage is unavailable.
  }

  function applyCompanionPrefsToDOM() {
    if (speechVolumeSelect) speechVolumeSelect.value = String(companionPrefs.volume);
    if (speechVoiceSelect) speechVoiceSelect.value = companionPrefs.preferredVoice;
    if (awarenessModeSelect) awarenessModeSelect.value = companionPrefs.awarenessMode;
    if (liveVisionVerbositySelect) liveVisionVerbositySelect.value = companionPrefs.liveVisionVerbosity;
    if (autoCaptureToggle) autoCaptureToggle.checked = companionPrefs.autoCapture;
    if (continuousToggle) continuousToggle.checked = companionPrefs.continuousConversation;
    if (wakeWordToggle) wakeWordToggle.checked = companionPrefs.wakeWord;
  }

  function saveCompanionPrefs(changes) {
    companionPrefs = { ...companionPrefs, ...changes };
    applyCompanionPrefsToDOM();
    try {
      globalThis.localStorage?.setItem?.(COMPANION_PREFS_KEY, JSON.stringify(companionPrefs));
    } catch {
      // Non-fatal if storage is blocked.
    }
  }

  let busy = false;
  let agentAvailable = true;
  let companionEndpointsReady = Boolean(enableStreaming);
  let activeWatchObject = null;
  let lastReply = null;
  let lastAnalyzedPhoto = null;
  let lastVoiceQuery = null;
  let pendingBlockedAudio = null;
  let history = [];
  let deferredInstallPrompt = null;
  let localSttAbortController = null;

  const deviceCapabilities = detectDeviceCapabilities(globalThis);
  const hapticProvider = createBrowserHapticProvider({
    navigatorObj: globalThis.navigator,
    enabled: true
  });
  const connectivityMonitor = createConnectivityMonitor({ navigatorObj: globalThis.navigator });

  function refreshConnectivityBanner() {
    if (!companionConnectivityBanner || !companionConnectivityText) return;
    const summary = connectivityMonitor.getSummary();
    const showWarning = !summary.online || !summary.backendReachable;
    companionConnectivityBanner.hidden = !showWarning;
    if (showWarning) {
      companionConnectivityText.textContent = summary.statusMessage;
    }
  }

  function setWatchObject(target) {
    const clean = typeof target === "string" && target.trim() ? target.trim().slice(0, 40) : null;
    activeWatchObject = clean;
    if (companionWatchBanner && companionWatchText) {
      companionWatchBanner.hidden = !clean;
      if (clean) companionWatchText.textContent = `Watching for: ${clean}`;
    }
  }

  function isHapticsCurrentlyEnabled() {
    const toggle = document.querySelector("#haptic-feedback");
    const enabled = toggle ? toggle.checked !== false : true;
    hapticProvider.setEnabled(enabled);
    return enabled;
  }

  const speechService = createSpeechService({
    getRate: selectedSpeechRate,
    getVolume: () => companionPrefs.volume,
    getPreferredVoiceName: () => companionPrefs.preferredVoice,
    startWatchdogMs: deviceCapabilities.isIOS ? 2500 : 0,
    onBeforeSpeak: () => {
      wakeWord.pause();
      if (assistAudioRecoverBtn) assistAudioRecoverBtn.hidden = true;
      pendingBlockedAudio = null;
      // Phase L20/L27: Suspend active mic cleanly without destroying hands-free listening!
      document.dispatchEvent(new CustomEvent("visionassistant:mic-suspend"));
      if (workspaceMicState) workspaceMicState.textContent = "Paused (assistant speaking)";
    },
    onAfterSpeak: () => {
      if (companionPrefs.wakeWord) wakeWord.resume();
      if (controller.isActive() && !busy && companionPrefs.continuousConversation) {
        document.dispatchEvent(new CustomEvent("visionassistant:mic-resume"));
      }
    },
    onAudioBlocked: payload => {
      pendingBlockedAudio = payload;
      if (assistAudioRecoverBtn) {
        assistAudioRecoverBtn.hidden = false;
        assistAudioRecoverBtn.focus?.();
      }
      if (companionServiceNote) companionServiceNote.textContent = "Tap to hear reply";
    },
    onStatusChange: state => {
      if (!companionServiceNote) return;
      if (state === "muted") companionServiceNote.textContent = "Audio muted";
      else if (state === "speaking") companionServiceNote.textContent = "Speaking";
      else if (state === "blocked") companionServiceNote.textContent = "Tap to hear reply";
      else if (state === "unavailable") companionServiceNote.textContent = "Screen-reader caption mode";
      else companionServiceNote.textContent = "Audio ready";
    }
  });

  function populateVoiceChoices() {
    if (!speechVoiceSelect) return;
    const voices = speechService.listVoices();
    const existing = new Set([""]);
    const options = [Object.assign(document.createElement("option"), { value: "", textContent: "Automatic (match language)" })];
    for (const v of voices) {
      if (!v.name || existing.has(v.name)) continue;
      if (!/^(?:en|hi|ta)\b/i.test(v.lang)) continue;
      existing.add(v.name);
      const opt = document.createElement("option");
      opt.value = v.name;
      opt.textContent = `${v.name} (${v.lang})`;
      options.push(opt);
    }
    speechVoiceSelect.replaceChildren(...options);
    if (existing.has(companionPrefs.preferredVoice)) speechVoiceSelect.value = companionPrefs.preferredVoice;
  }
  populateVoiceChoices();
  globalThis.speechSynthesis?.addEventListener?.("voiceschanged", populateVoiceChoices);

  const wakeWord = createForegroundWakeWord({
    canListen: () => !busy && !speechService.isSpeaking() && !document.hidden,
    getLocale: () => document.querySelector("#speech-language")?.value || "en-IN",
    onWake: ({ remainder }) => {
      if (remainder) {
        void controller.askQuestion(remainder);
      } else {
        assistAskBtn?.click();
      }
    },
    onStatus: st => {
      if (!wakeWordNote) return;
      if (st === "permission_blocked") wakeWordNote.textContent = "Microphone permission blocked. Wake-word listener turned off.";
      else if (st === "listening_foreground") wakeWordNote.textContent = "Listening in foreground for “Hey Vision”.";
      else if (st === "off") wakeWordNote.textContent = "Works only while this page is open in the foreground. For phone-level activation, use Siri Shortcuts or Back Tap.";
    }
  });

  function updateCompanionCaption(text, lang = "en-IN") {
    if (!companionCaptionText || !text) return;
    companionCaptionText.textContent = text;
    companionCaptionText.lang = normalizeSpeechLocale(lang);
  }

  function showUserTranscript(transcript) {
    if (!companionTranscriptBox || !companionTranscriptText) return;
    if (transcript && transcript.trim()) {
      companionTranscriptText.textContent = transcript.trim();
      companionTranscriptBox.hidden = false;
    }
  }

  function formatTimestamp() {
    try {
      return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch {
      return "";
    }
  }

  function clearWorkspaceThumb() {
    if (workspaceThumbUrl) {
      try { URL.revokeObjectURL(workspaceThumbUrl); } catch { /* ignore */ }
      workspaceThumbUrl = null;
    }
    if (workspaceLastFrame) workspaceLastFrame.removeAttribute("src");
    if (workspaceStillImage) {
      workspaceStillImage.removeAttribute("src");
      workspaceStillImage.hidden = true;
    }
    if (workspaceThumbWrap) workspaceThumbWrap.hidden = true;
  }

  function showWorkspaceCapturedFrame(blob, { banner = "Analysing captured frame…", status = "Analysing fresh frame…", model = "—" } = {}) {
    if (blob && workspaceLastFrame && workspaceThumbWrap) {
      if (workspaceThumbUrl) {
        try { URL.revokeObjectURL(workspaceThumbUrl); } catch { /* ignore */ }
      }
      workspaceThumbUrl = URL.createObjectURL(blob);
      workspaceLastFrame.src = workspaceThumbUrl;
      workspaceThumbWrap.hidden = false;
      if (workspaceStillImage && !isCameraVideoLive()) {
        workspaceStillImage.src = workspaceThumbUrl;
        workspaceStillImage.hidden = false;
        if (workspacePlaceholder) workspacePlaceholder.hidden = true;
      }
      if (workspaceTimestamp) workspaceTimestamp.textContent = `Captured ${formatTimestamp()}`;
    }
    if (workspaceCaptureBanner) workspaceCaptureBanner.textContent = banner;
    if (workspaceAnalysisStatus) workspaceAnalysisStatus.textContent = status;
    if (workspaceModelUsed) workspaceModelUsed.textContent = model;
  }

  function updateWorkspaceEvidence({
    imageSize = null,
    objects = [],
    focusRegion = null,
    handRegions = [],
    modelUsed = null,
    statusText = "Analysis complete",
    bannerText = "Analysis complete",
    warnings = [],
    evidenceSource = null,
    frameId = null,
    cameraGuidance = null
  } = {}) {
    if (workspaceCaptureBanner) workspaceCaptureBanner.textContent = bannerText;
    if (workspaceAnalysisStatus) workspaceAnalysisStatus.textContent = statusText;
    if (workspaceModelUsed && modelUsed) workspaceModelUsed.textContent = modelUsed;
    if (workspaceEvidenceSource) {
      const SOURCE_LABELS = {
        ocr_text: "OCR-extracted text",
        object_detector: "Object detector",
        currency_classifier: "Experimental currency classifier",
        vlm_description: "Local VLM visual reasoning",
        estimated_attribute: "Estimated visual attribute",
        uncertain: "Uncertain / guidance"
      };
      workspaceEvidenceSource.textContent = SOURCE_LABELS[evidenceSource] ?? (evidenceSource || "—");
    }
    if (workspaceFrameId) {
      workspaceFrameId.textContent = frameId ? `(frame ${frameId})` : "";
    }
    if (workspaceRegionMode) {
      workspaceRegionMode.textContent = focusRegion
        ? (handRegions?.length ? "Hand-aware focus region" : "Selected foreground region")
        : "Full frame";
    }
    const WARNING_LABELS = {
      objects_uncertain: "Some object identifications are uncertain.",
      blurry: "Image appears slightly blurry. Hold steady for clearer detail.",
      too_dark: "Lighting is dim. Move towards brighter light if possible.",
      too_bright: "Lighting is very bright and may wash out details.",
      glare: "Bright glare detected. Tilt the object slightly to reduce reflection.",
      obstructed_lens: "Part of the camera lens may be covered.",
      low_text_confidence: "Printed text was difficult to read clearly."
    };
    if (workspaceGuidance) {
      const warnText = [
        cameraGuidance,
        ...(warnings || []).map(w => {
          const raw = typeof w === "string" ? w : w?.message;
          return WARNING_LABELS[raw] ?? raw;
        })
      ]
        .filter(Boolean)
        .join(" ");
      workspaceGuidance.hidden = !warnText;
      workspaceGuidance.textContent = warnText;
    }
    if (workspaceDetectionsList) {
      const items = (objects || []).slice(0, 5).map(obj => {
        const li = document.createElement("li");
        const pct = Number.isFinite(obj.confidence) ? `${Math.round(obj.confidence * 100)}%` : "";
        const uncertain = Number(obj.confidence) < 0.65 ? " (uncertain)" : "";
        li.textContent = `${obj.label}${obj.position ? ` (${obj.position})` : ""}${pct ? ` — ${pct}` : ""}${uncertain}`;
        return li;
      });
      workspaceDetectionsList.replaceChildren(...items);
    }
    if (workspaceOverlay) {
      if (imageSize && (objects?.length || focusRegion || handRegions?.length)) {
        renderEvidenceOverlay(workspaceOverlay, {
          imageSize,
          objects,
          focusRegion,
          handRegions,
          mirrored: isCameraVideoLive() ? workspaceMirrored : false
        });
      } else {
        clearOverlayCanvas(workspaceOverlay);
      }
    }
  }

  function syncWorkspaceCamera() {
    const sourceVideo = document.querySelector("#camera-video");
    const stream = sourceVideo?.srcObject ?? null;
    const live = Boolean(stream && sourceVideo && !sourceVideo.hidden);
    if (workspaceCameraBadge) {
      workspaceCameraBadge.textContent = live ? "Camera active" : "Camera off";
      workspaceCameraBadge.setAttribute("data-active", String(live));
    }
    if (workspacePlaceholder) {
      const hasStill = Boolean(workspaceStillImage && !workspaceStillImage.hidden && workspaceStillImage.getAttribute("src"));
      workspacePlaceholder.hidden = live || hasStill;
    }
    if (workspaceStillImage && live) {
      workspaceStillImage.hidden = true;
    }
    if (workspaceVideo) {
      workspaceVideo.hidden = !live;
      if (live) {
        const facing = stream.getVideoTracks?.()[0]?.getSettings?.()?.facingMode;
        workspaceMirrored = facing !== "environment";
        workspaceVideo.setAttribute("data-mirrored", String(workspaceMirrored));
        if (workspaceVideo.srcObject !== stream) {
          workspaceVideo.srcObject = stream;
          workspaceVideo.play?.().catch?.(() => {});
        }
        if (workspaceCaptureBanner && workspaceCaptureBanner.textContent === "Idle") {
          workspaceCaptureBanner.textContent = "Live preview";
        }
      } else {
        workspaceVideo.srcObject = null;
        clearOverlayCanvas(workspaceOverlay);
        if (workspaceCaptureBanner) workspaceCaptureBanner.textContent = "Idle";
      }
    }
  }

  function syncDisclosureToMode() {
    if (!manualDisclosure) return;
    const mode = document.documentElement?.getAttribute?.("data-mode") ?? "voice";
    manualDisclosure.open = mode !== "voice";
  }

  const controller = createAssistantController({
    agentClient: client,
    legacyClient,
    speechService,
    startCamera: async () => {
      if (isCameraVideoLive()) return true;
      if (typeof globalThis.startCamera === "function") {
        return Boolean(await globalThis.startCamera());
      }
      const startBtn = document.querySelector("#camera-start");
      if (startBtn && startBtn.getAttribute("aria-disabled") !== "true") {
        startBtn.click();
      }
      return isCameraVideoLive();
    },
    stopCamera: () => {
      if (typeof globalThis.stopCamera === "function") globalThis.stopCamera();
    },
    isCameraLive: isCameraVideoLive,
    getCurrentPhoto: getPhoto,
    getVideoElement: () => document.querySelector("#camera-video"),
    getLanguage: () => selectedAcceptLanguage(),
    getExplicitLanguage: selectedExplicitLanguage,
    getOcrProfile: selectedOcrProfile,
    getLiveVisionVerbosity: () => companionPrefs.liveVisionVerbosity,
    getAwarenessMode: () => companionPrefs.awarenessMode,
    getWatchObject: () => activeWatchObject,
    isCameraMirrored: () => isCameraVideoLive() ? workspaceMirrored : false,
    useCompanionObserve: () => companionEndpointsReady && agentAvailable,
    isAutoCaptureEnabled: () => companionPrefs.autoCapture,
    isContinuousListeningEnabled: () => companionPrefs.continuousConversation,
    startConversationalListening: () => {
      document.dispatchEvent(new CustomEvent("visionassistant:start-conversational-listening"));
      if (workspaceMicState) workspaceMicState.textContent = "Listening (conversational)";
    },
    stopConversationalListening: () => {
      document.dispatchEvent(new CustomEvent("visionassistant:stop-conversational-listening"));
      if (workspaceMicState) workspaceMicState.textContent = "Off";
    },
    startFollowupListening: () => {
      document.dispatchEvent(new CustomEvent("visionassistant:start-conversational-listening"));
      if (workspaceMicState) workspaceMicState.textContent = "Listening for follow-up";
    },
    isHapticsEnabled: isHapticsCurrentlyEnabled,
    hapticProvider,
    onGuidanceResult: ({ blob, guidance }) => {
      showWorkspaceCapturedFrame(blob, {
        banner: guidance.capture_ready ? "Framing ready" : "Adjust framing",
        status: guidance.spoken_guidance || (guidance.capture_ready ? "Framing ready" : "Adjust camera"),
        model: "Companion Guidance"
      });
      if (workspaceGuidance) {
        workspaceGuidance.hidden = false;
        workspaceGuidance.textContent = guidance.spoken_guidance || "";
      }
    },
    onStateChange: ({ state, label, active, detail }) => {
      if (document.documentElement?.dataset) {
        document.documentElement.dataset.companionActive = String(Boolean(active));
      }
      recordDiagnosticEvent({ stage: "state_change", state, active });
      if (companionStateBadge) companionStateBadge.textContent = label;
      if (assistToggleBtn) assistToggleBtn.setAttribute("aria-pressed", String(active));
      if (assistToggleLabel) assistToggleLabel.textContent = active ? "Stop Assistance" : "Start Assistance";
      if (companionPreviewBar) companionPreviewBar.hidden = !active;
      if (companionLiveIndicator) {
        companionLiveIndicator.textContent =
          companionPrefs.awarenessMode === "awareness"
            ? (state === ASSISTANT_STATES.PAUSED ? "Awareness paused" : "Awareness mode active")
            : companionPrefs.awarenessMode === "quiet"
              ? "Quiet mode (ask anytime)"
              : "Conversational mode (listening)";
      }
      if (assistPauseBtn) {
        assistPauseBtn.textContent = state === ASSISTANT_STATES.PAUSED ? "Resume" : "Pause";
      }
      if (detail && [ASSISTANT_STATES.STARTING, ASSISTANT_STATES.LISTENING, ASSISTANT_STATES.CAMERA_GUIDANCE, ASSISTANT_STATES.RECOVERY].includes(state)) {
        updateCompanionCaption(detail, selectedAcceptLanguage());
      }
    },
    onReply: ({ text, speechLocale, language }) => {
      updateCompanionCaption(text, speechLocale ?? language ?? "en-IN");
      if (announcement) announcement.textContent = text;
    },
    onLiveObservation: ({ blob, objects, imageSize, warnings, source }) => {
      if (busy || companionPrefs.awarenessMode !== "awareness" || Date.now() - lastDirectAnswerAt < 12000) return;
      const modelLabel = source === "companion-observe" ? "Companion Observe (YOLO11n)" : "YOLO11n (Live Vision)";
      if (workspaceTurnSource) workspaceTurnSource.textContent = "Passive Awareness Observation";
      showWorkspaceCapturedFrame(blob, {
        banner: "Awareness observation",
        status: objects.length ? `Observed ${objects.length} object(s)` : "No confident objects in frame",
        model: modelLabel
      });
      updateWorkspaceEvidence({
        imageSize,
        objects,
        modelUsed: modelLabel,
        statusText: objects.length ? `Observed ${objects.length} object(s)` : "No confident objects in frame",
        bannerText: "Awareness observation",
        warnings
      });
    }
  });

  function applyBackendUrl(url, { persist = false } = {}) {
    const validated = validateBackendBaseUrl(url);
    legacyClient.setBaseUrl(validated);
    client.setBaseUrl(validated);
    lastAnalyzedPhoto = null;
    if (backendUrlInput) backendUrlInput.value = validated;
    if (persist) {
      try {
        globalThis.localStorage?.setItem(BACKEND_URL_STORAGE_KEY, validated);
      } catch {
        // Storage may be disabled; keep in-memory URL for this visit.
      }
    }
    updateSessionUI();
    return validated;
  }

  function stopSpeaking() {
    speechService.cancel("stopped");
  }

  function setStatus(text, { error = false, announce = true } = {}) {
    if (statusLine) {
      statusLine.textContent = text;
      if (error) statusLine.setAttribute("data-error", "");
      else statusLine.removeAttribute("data-error");
    }
    if (announce && announcement) announcement.textContent = text;
  }

  function updateSessionUI() {
    const info = client.getSessionInfo();
    if (sessionBadge) {
      sessionBadge.textContent = info.active
        ? `Session active (rev ${info.revision})`
        : "No active session";
    }
    outputBox?.setAttribute("aria-busy", String(busy));
    sendPhotoBtn?.setAttribute("aria-disabled", String(busy || !agentAvailable));
    sendFollowupBtn?.setAttribute("aria-disabled", String(busy || !agentAvailable));
    clearBtn?.setAttribute("aria-disabled", String(busy || !info.active));
    newSessionBtn?.setAttribute("aria-disabled", String(busy || !agentAvailable));
    speakBtn?.setAttribute("aria-disabled", String(busy || !lastReply?.speechSegments?.length));
    if (cancelBtn) cancelBtn.hidden = !busy;
    if (assistCancelBtn) assistCancelBtn.hidden = !busy && !speechService.isSpeaking() && !localSttAbortController;
    if (retryBtn) retryBtn.hidden = busy || !info.hasPendingRetry;
  }

  function renderHistory() {
    if (turnCount) turnCount.textContent = String(history.length);
    if (historyDetails) historyDetails.hidden = !history.length;
    if (companionTurnCount) companionTurnCount.textContent = String(history.length);
    if (companionHistoryDetails) companionHistoryDetails.hidden = !history.length;
    const buildItems = () => history.map(entry => {
      const li = document.createElement("li");
      const strong = document.createElement("strong");
      strong.textContent = `${entry.kind === "analyze" ? "Visual" : "Follow-up"}: `;
      const qSpan = document.createElement("span");
      qSpan.textContent = `${entry.query} — `;
      const aSpan = document.createElement("span");
      aSpan.textContent = entry.response;
      li.append(strong, qSpan, aSpan);
      return li;
    });
    if (historyList) historyList.replaceChildren(...buildItems());
    if (companionHistoryList) companionHistoryList.replaceChildren(...buildItems());
  }

  function renderReply(reply, queryText, kind, { skipOwnSpeech = false } = {}) {
    lastReply = reply;
    lastDirectAnswerAt = Date.now();
    const { result, speechSegments, speechLocale } = reply;
    const statusLabels = {
      completed: "Reply ready",
      partial: "Partial result available",
      no_result: "No clear result found",
      recapture_required: "Clearer photo needed",
      clarification_required: "Clarification needed",
      image_required: "Photo required",
      unsupported: "Unsupported request",
      unavailable: "Service temporarily unavailable",
      timeout: "Request timed out",
      error: "Assistant error"
    };
    const isErrorStatus = ["unavailable", "timeout", "error"].includes(result.status);
    setStatus(
      `${statusLabels[result.status] ?? "Reply ready"}${result.replayed ? " (replayed)" : ""}.`,
      { error: isErrorStatus, announce: false }
    );
    updateCompanionCaption(result.response_text, speechLocale ?? "en-IN");
    const detObs = (result.observations || []).find(obs => obs.tool === "detect_objects");
    if (result.image_size || detObs || result.model_used) {
      updateWorkspaceEvidence({
        imageSize: result.image_size ?? null,
        objects: detObs?.objects ?? [],
        focusRegion: result.focus_region ?? null,
        handRegions: result.hand_regions ?? [],
        modelUsed: result.model_used ?? (detObs ? "YOLO11n" : "LangGraph Agent"),
        statusText: `${statusLabels[result.status] ?? "Reply ready"}`,
        bannerText: result.status === "completed" ? "Last analysed frame" : (statusLabels[result.status] ?? "Updated"),
        warnings: result.warnings ?? [],
        evidenceSource: result.evidence_source ?? null,
        frameId: result.frame_id ?? null,
        cameraGuidance: result.camera_guidance ?? null
      });
    }

    if (responseBox) {
      responseBox.hidden = false;
      responseBox.lang = speechLocale ?? "en-IN";
      const nodes = [];
      let currentSourceBlock = null;
      for (const seg of speechSegments) {
        if (seg.kind === "source") {
          if (!currentSourceBlock) {
            currentSourceBlock = document.createElement("blockquote");
            currentSourceBlock.className = "assistant-source";
            nodes.push(currentSourceBlock);
          }
          const span = document.createElement("span");
          span.textContent = seg.text;
          if (seg.lang) span.lang = seg.lang;
          currentSourceBlock.append(span);
        } else {
          currentSourceBlock = null;
          const p = document.createElement("p");
          p.textContent = seg.text;
          if (seg.lang) p.lang = seg.lang;
          if (seg.kind === "warning") p.className = "assistant-warning-seg";
          nodes.push(p);
        }
      }
      responseBox.replaceChildren(...nodes);
    }

    const notices = [];
    if (Array.isArray(result.warnings)) {
      for (const w of result.warnings) {
        if (typeof w === "string" && w.trim()) notices.push(w.trim());
        else if (w?.message) notices.push(w.message);
      }
    }
    if (result.recapture?.reason) notices.push(`Recapture advice: ${result.recapture.reason}`);
    if (result.earlier_photo) notices.push("Answer uses the earlier photo from this session.");

    if (warningsBox && warningsList) {
      warningsBox.hidden = !notices.length;
      warningsList.replaceChildren(...notices.map(text => {
        const li = document.createElement("li");
        li.textContent = text;
        return li;
      }));
    }

    if (queryText) {
      history.push({ kind, query: queryText, response: result.response_text });
      if (history.length > 12) history = history.slice(-12);
      renderHistory();
    }

    if (announcement) announcement.textContent = result.response_text;
    if (!skipOwnSpeech && isAutomaticSpeechEnabled() && !document.hidden) {
      void speechService.speak(speechSegments, { lang: speechLocale ?? "en-IN", priority: "high", allowRepeat: true });
    }
    updateSessionUI();
  }

  function clearWorkspaceGuidance() {
    if (workspaceGuidance) {
      workspaceGuidance.hidden = true;
      workspaceGuidance.textContent = "";
    }
  }

  function resetWorkspaceTerminalState(bannerText = "Ready", statusText = "Ready for your next question.") {
    clearWorkspaceGuidance();
    if (workspaceCaptureBanner) workspaceCaptureBanner.textContent = bannerText;
    if (workspaceAnalysisStatus) workspaceAnalysisStatus.textContent = statusText;
  }

  function handleError(error, { lang = selectedAcceptLanguage() } = {}) {
    const strings = LOCALIZED_VOICE_STATUS[lang] ?? LOCALIZED_VOICE_STATUS.en;
    let displayMessage = strings.offline;
    if (error instanceof AgentClientError) {
      if (error.code === "agent_disabled") {
        agentAvailable = false;
        if (capabilityNote) {
          capabilityNote.textContent =
            "The conversational AI assistant is disabled on this server. Quick single-photo analysis remains available.";
        }
      }
      if (["timeout", "stream_timeout"].includes(error.code)) {
        displayMessage = strings.timeout;
      } else if (["network", "origin_denied"].includes(error.code)) {
        displayMessage = strings.offline;
      } else if (error.code === "cancelled") {
        displayMessage = strings.cancelled;
      } else {
        displayMessage = error.message || strings.offline;
      }
      setStatus(displayMessage, { error: error.code !== "cancelled" });
      updateCompanionCaption(displayMessage, lang);
      resetWorkspaceTerminalState(
        error.code === "cancelled" ? "Cancelled" : "Needs attention",
        displayMessage
      );
    } else {
      setStatus(displayMessage, { error: true });
      updateCompanionCaption(displayMessage, lang);
      resetWorkspaceTerminalState("Needs attention", displayMessage);
    }
    if (companionStateBadge) {
      companionStateBadge.textContent = error?.code === "cancelled" ? "Cancelled" : "Needs Attention";
    }
    updateSessionUI();
    return displayMessage;
  }

  function hasFreshAnalyzedPhoto(photo) {
    if (!photo || !lastAnalyzedPhoto) return false;
    const info = client.getSessionInfo();
    if (!info.active || lastAnalyzedPhoto.sessionId !== info.sessionId) return false;
    if (lastAnalyzedPhoto.blob !== photo) return false;
    const ttlMs = (info.evidenceSeconds ?? 120) * 1000;
    return Date.now() - lastAnalyzedPhoto.uploadedAt < ttlMs;
  }

  function markPhotoAnalyzed(photo) {
    const info = client.getSessionInfo();
    if (photo && info.active) {
      lastAnalyzedPhoto = { blob: photo, sessionId: info.sessionId, uploadedAt: Date.now() };
    }
  }

  async function analyzePhotoWithOptionalStream(params, { speakSentences = false, statusLocale = "en-IN" } = {}) {
    let streamedAnySentence = false;
    if (companionEndpointsReady && typeof client.analyzeStream === "function") {
      try {
        const reply = await client.analyzeStream({
          ...params,
          onStatus: info => {
            if (info?.model_used && workspaceModelUsed) {
              workspaceModelUsed.textContent = info.model_used;
            }
          },
          onSentence: sentence => {
            if (params.signal?.aborted || !sentence?.text) return;
            streamedAnySentence = true;
            const locale = normalizeSpeechLocale(sentence.language || statusLocale);
            updateCompanionCaption(sentence.text, locale);
            if (speakSentences && !speechService.isMuted() && !document.hidden) {
              void speechService.speak(sentence.text, {
                lang: locale,
                priority: "high",
                allowRepeat: true,
                remember: false
              });
            }
          }
        });
        return { reply, streamedAnySentence };
      } catch (err) {
        if (!err?.canFallbackToAnalyze || params.signal?.aborted) {
          throw err;
        }
        // Safe fallback to /api/v1/agent/analyze ONLY when /analyze/stream is unsupported
        // before inference executed (never duplicates inference or 401/403/409/504 errors).
      }
    }
    const reply = await client.analyze(params);
    return { reply, streamedAnySentence: false };
  }

  async function runLegacyVoiceFallback({ query, image, language, ocrLanguages, signal, detail }) {
    const response = await legacyClient.analyze({
      image,
      mode: "auto",
      query,
      language,
      ocrLanguages,
      signal
    });
    const spoken = response.body.spoken_response || response.body.message;
    const speechLocale = response.speechLocale ?? "en-IN";
    const syntheticReply = {
      status: response.status,
      speechLocale,
      speechSegments: [{ text: spoken, lang: speechLocale, document: false, kind: "guidance" }],
      result: {
        status: response.body.status === "clarification_required" ? "clarification_required" : "completed",
        response_text: spoken,
        warnings: response.body.quality?.warnings ?? [],
        earlier_photo: false,
        replayed: false
      }
    };
    renderReply(syntheticReply, query, image ? "analyze" : "followup", { skipOwnSpeech: true });
    detail.cue(response.body.status === "ok" ? "success" : "recognized");
    detail.setStatus(spoken);
    detail.speak(spoken, { lang: speechLocale, segments: syntheticReply.speechSegments });
    return syntheticReply;
  }

  /**
   * Natural-language voice bridge invoked when a spoken transcript does not match
   * one of the deterministic local control aliases in voice-commands.mjs.
   */
  async function handleVoiceQuery(detail) {
    if (busy) {
      detail.setStatus("An assistant request is already in progress.", true);
      return;
    }
    const rawQuery = detail.transcript.trim();
    if (!rawQuery) return;

    const { stripped, hadWakePhrase } = stripWakePhrase(rawQuery);
    const query = stripped;
    const explicitLanguage = selectedExplicitLanguage();
    const acceptLanguage = selectedAcceptLanguage(detail.mode);
    const statusLang = explicitLanguage ?? inferStatusLanguage(rawQuery, acceptLanguage);
    const strings = LOCALIZED_VOICE_STATUS[statusLang] ?? LOCALIZED_VOICE_STATUS.en;
    const statusLocale = ({ en: "en-IN", hi: "hi-IN", ta: "ta-IN" })[statusLang] ?? "en-IN";

    if (hadWakePhrase && !query) {
      updateCompanionCaption(strings.wakeOnly, statusLocale);
      detail.setStatus(strings.wakeOnly);
      if (!speechService.isMuted()) detail.speak(strings.wakeOnly, { lang: statusLocale });
      return;
    }
    if (!query) return;

    // Handle natural spoken Stop Assistance / Pause / Resume controls immediately.
    const lowered = query.toLowerCase();
    if (/^(?:stop assistance|stop assistant|end assistance|band karo)$/i.test(lowered)) {
      await controller.stopAssistance();
      return;
    }
    if (/^(?:start assistance|begin assistance)$/i.test(lowered)) {
      await controller.startAssistance();
      return;
    }

    if (queryInput) queryInput.value = query;
    showUserTranscript(query);

    // Phase L4.3 & L6.2: Natural voice interruption, speech rate, and awareness-mode controls.
    const directCtrl = parseDirectVoiceControl(query);
    if (directCtrl) {
      if (directCtrl.action === "try_again") {
        if (lastVoiceQuery) {
          return handleVoiceQuery({ ...detail, transcript: lastVoiceQuery });
        }
        const msg = "Tell me what you would like me to check.";
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "speak_slower" || directCtrl.action === "speak_faster") {
        const rateSel = document.querySelector("#speech-rate");
        const cur = Number(rateSel?.value || 1) || 1;
        const next = directCtrl.action === "speak_slower"
          ? Math.max(0.75, Math.round((cur - 0.15) * 100) / 100)
          : Math.min(1.5, Math.round((cur + 0.15) * 100) / 100);
        if (rateSel) rateSel.value = String(next);
        const msg = directCtrl.action === "speak_slower" ? "Speaking slower now." : "Speaking faster now.";
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "mode_quiet" || directCtrl.action === "mode_conversational" || directCtrl.action === "mode_awareness") {
        const mode = directCtrl.action.replace("mode_", "");
        saveCompanionPrefs({
          awarenessMode: mode,
          liveVisionVerbosity: mode === "quiet" ? "off" : mode === "awareness" ? "detailed" : "changes"
        });
        controller.liveVision.setAwarenessMode(mode);
        if (controller.isActive()) {
          if (mode === "awareness") controller.liveVision.start();
          else controller.liveVision.stop();
        }
        const msg = mode === "quiet"
          ? "Quiet mode enabled. I will only answer your direct questions."
          : mode === "awareness"
            ? "Awareness mode enabled. I will announce meaningful visible scene changes."
            : "Conversational mode enabled. Ask any question anytime.";
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "stop_assistance") {
        if (controller.isActive()) await controller.stopAssistance();
        return;
      }
      if (directCtrl.action === "pause") {
        controller.pauseObservation();
        return;
      }
      if (directCtrl.action === "resume") {
        controller.resumeObservation();
        return;
      }
      if (directCtrl.action === "check_framing") {
        try {
          await controller.checkFraming({ task: "general", includeObjects: true });
        } catch (err) {
          const msg = err?.message || "Could not check camera framing right now.";
          updateCompanionCaption(msg, statusLocale);
          detail.speak(msg, { lang: statusLocale });
        }
        return;
      }
      if (directCtrl.action === "retake") {
        const retakeBtn = document.querySelector("#camera-retake");
        if (retakeBtn && retakeBtn.getAttribute("aria-disabled") !== "true") {
          retakeBtn.click();
        } else if (typeof globalThis.runVoiceCameraAction === "function") {
          await globalThis.runVoiceCameraAction("retake", detail.signal);
        }
        const msg = "Ready for a new photo.";
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "help") {
        const helpLang = selectedAcceptLanguage(detail.mode);
        const msg = (LOCALIZED_VOICE_STATUS[helpLang] ?? LOCALIZED_VOICE_STATUS.en).helpSpoken;
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "watch_object" && directCtrl.target) {
        setWatchObject(directCtrl.target);
        saveCompanionPrefs({ awarenessMode: "awareness", liveVisionVerbosity: "changes" });
        controller.liveVision.setAwarenessMode("awareness");
        if (controller.isActive()) controller.liveVision.start();
        const msg = `Watching for ${directCtrl.target} in awareness mode.`;
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "clear_watch") {
        setWatchObject(null);
        const msg = "Stopped watching for a specific object.";
        updateCompanionCaption(msg, statusLocale);
        detail.speak(msg, { lang: statusLocale });
        return;
      }
      if (directCtrl.action === "stop") {
        stopSpeaking();
        client.cancel();
        localSttAbortController?.abort("cancelled");
        resetWorkspaceTerminalState("Cancelled", strings.cancelled);
        updateCompanionCaption(strings.cancelled, statusLocale);
        return;
      }
    }

    lastVoiceQuery = query;
    const ocrLanguages = selectedOcrProfile();
    const { signal } = detail;

    // Phase L20/L21: Invalidate & suspend background Live Vision immediately so passive
    // observation NEVER races with or overwrites a direct user question.
    const turnToken = ++activeVoiceTurnToken;
    const turnStartedAt = Date.now();
    const isCurrencyQuery = CURRENCY_QUERY_RE.test(query);
    const isReadingQuery = !isCurrencyQuery && READING_QUERY_RE.test(query);
    const ackPhrase = isCurrencyQuery ? strings.acknowledgementCurrency : strings.acknowledgement;
    const wasObserving = controller.isActive();
    controller.liveVision.invalidate();
    if (wasObserving) controller.pauseObservation();
    stopSpeaking();
    clearWorkspaceGuidance();
    busy = true;
    recordDiagnosticEvent({ stage: "voice_query_start", turnToken, currencyQuery: isCurrencyQuery, readingQuery: isReadingQuery, awarenessMode: companionPrefs.awarenessMode });
    if (workspaceTurnSource) workspaceTurnSource.textContent = "Conversational Request";
    if (workspaceIntent) {
      workspaceIntent.textContent = isCurrencyQuery
        ? "Currency recognition (Experimental)"
        : isReadingQuery ? "Targeted reading / OCR" : "Conversational visual Q&A";
    }
    setStatus(ackPhrase, { announce: false });
    updateCompanionCaption(ackPhrase, statusLocale);
    if (companionStateBadge) companionStateBadge.textContent = "Checking";
    detail.setOperation(ackPhrase);
    detail.setStatus(ackPhrase);
    if (isCurrencyQuery && !speechService.isMuted()) {
      void speechService.speak(ackPhrase, { lang: statusLocale, priority: "high", remember: false });
    }
    updateSessionUI();

    const slowProgressTimer = setTimeout(() => {
      if (!busy || signal.aborted || turnToken !== activeVoiceTurnToken) return;
      updateCompanionCaption(strings.stillChecking, statusLocale);
      if (workspaceAnalysisStatus) workspaceAnalysisStatus.textContent = strings.stillChecking;
      if (!speechService.isMuted()) {
        void speechService.speak(strings.stillChecking, { lang: statusLocale, priority: "ambient", remember: false });
      }
    }, 3500);

    let terminalError = false;
    try {
      let currentPhoto = getPhoto();
      const refersToPrevious = /\b(?:previous|earlier|repeat|again|in hindi|in tamil|in english|tell me again|read that again)\b/i.test(query);

      if (!agentAvailable) {
        detail.setOperation(strings.disabledFallback);
        await runLegacyVoiceFallback({
          query,
          image: currentPhoto,
          language: explicitLanguage ?? statusLang,
          ocrLanguages,
          signal,
          detail
        });
        return;
      }

      let reply;
      let turnKind;
      let streamedSpeech = false;

      // Phase L1.3 & L1.8: When the live camera is active and the user asks a direct visual
      // question (not an explicit previous-photo reference), capture a FRESH frame immediately!
      if (!refersToPrevious && isCameraVideoLive()) {
        clearOverlayCanvas(workspaceOverlay);
        if (workspaceCaptureBanner) workspaceCaptureBanner.textContent = "Capturing fresh frame…";
        if (companionStateBadge) companionStateBadge.textContent = "Capturing";
        const capture = await autoCaptureFrame({
          video: document.querySelector("#camera-video"),
          language: statusLang,
          signal,
          config: {
            maxAttempts: isReadingQuery ? 5 : 4,
            pollIntervalMs: 220,
            jpegQuality: isReadingQuery ? 0.94 : 0.88
          },
          onGuidance: ({ message }) => {
            updateCompanionCaption(message, statusLocale);
            if (workspaceGuidance) {
              workspaceGuidance.hidden = false;
              workspaceGuidance.textContent = message;
            }
            detail.setStatus(message);
          }
        });
        if (signal.aborted || turnToken !== activeVoiceTurnToken) return;
        // Clear any pre-capture framing warning immediately once the photo is captured!
        clearWorkspaceGuidance();
        if (isHapticsCurrentlyEnabled()) hapticProvider.trigger("captured");
        const capturedPhrase = isCurrencyQuery
          ? strings.capturedCurrency
          : isReadingQuery ? strings.capturedReading : strings.capturedAnalyzing;
        updateCompanionCaption(capturedPhrase, statusLocale);
        if (isCurrencyQuery && !speechService.isMuted()) {
          void speechService.speak(capturedPhrase, { lang: statusLocale, priority: "high", remember: false });
        }
        showWorkspaceCapturedFrame(capture.blob, {
          banner: isCurrencyQuery
            ? "Photo captured · Checking denomination…"
            : isReadingQuery ? "Photo captured · Reading…" : "Photo captured · Analysing…",
          status: capturedPhrase,
          model: isCurrencyQuery ? "EfficientNet-B0 Currency Classifier (Experimental)" : "Hybrid Visual Agent"
        });
        if (companionStateBadge) companionStateBadge.textContent = "Analysing";
        turnKind = "analyze";
        const streamed = await analyzePhotoWithOptionalStream({
          image: capture.blob,
          query,
          mode: "auto",
          language: explicitLanguage,
          acceptLanguage,
          ocrLanguages,
          mirrored: workspaceMirrored,
          signal
        }, { speakSentences: !speechService.isMuted(), statusLocale });
        reply = streamed.reply;
        streamedSpeech = streamed.streamedAnySentence;
        markPhotoAnalyzed(capture.blob);
      } else if (currentPhoto) {
        if (hasFreshAnalyzedPhoto(currentPhoto) && refersToPrevious) {
          turnKind = "followup";
          reply = await client.followup({
            query,
            mode: "auto",
            language: explicitLanguage,
            acceptLanguage,
            ocrLanguages,
            signal
          });
          if (reply.result.status === "image_required" && !signal.aborted) {
            showWorkspaceCapturedFrame(currentPhoto, { banner: "Analysing photo…", status: `Analysing: “${query}”` });
            turnKind = "analyze";
            const streamed = await analyzePhotoWithOptionalStream({
              image: currentPhoto,
              query,
              mode: "auto",
              language: explicitLanguage,
              acceptLanguage,
              ocrLanguages,
              mirrored: false,
              signal
            }, { speakSentences: !speechService.isMuted(), statusLocale });
            reply = streamed.reply;
            streamedSpeech = streamed.streamedAnySentence;
            markPhotoAnalyzed(currentPhoto);
          }
        } else if (hasFreshAnalyzedPhoto(currentPhoto)) {
          turnKind = "followup";
          reply = await client.followup({
            query,
            mode: "auto",
            language: explicitLanguage,
            acceptLanguage,
            ocrLanguages,
            signal
          });
          if (reply.result.status === "image_required" && !signal.aborted) {
            showWorkspaceCapturedFrame(currentPhoto, { banner: "Analysing photo…", status: `Analysing: “${query}”` });
            turnKind = "analyze";
            const streamed = await analyzePhotoWithOptionalStream({
              image: currentPhoto,
              query,
              mode: "auto",
              language: explicitLanguage,
              acceptLanguage,
              ocrLanguages,
              mirrored: false,
              signal
            }, { speakSentences: !speechService.isMuted(), statusLocale });
            reply = streamed.reply;
            streamedSpeech = streamed.streamedAnySentence;
            markPhotoAnalyzed(currentPhoto);
          }
        } else {
          showWorkspaceCapturedFrame(currentPhoto, { banner: "Analysing photo…", status: `Analysing: “${query}”` });
          turnKind = "analyze";
          const streamed = await analyzePhotoWithOptionalStream({
            image: currentPhoto,
            query,
            mode: "auto",
            language: explicitLanguage,
            acceptLanguage,
            ocrLanguages,
            mirrored: false,
            signal
          }, { speakSentences: !speechService.isMuted(), statusLocale });
          reply = streamed.reply;
          streamedSpeech = streamed.streamedAnySentence;
          markPhotoAnalyzed(currentPhoto);
        }
      } else {
        turnKind = "followup";
        reply = await client.followup({
          query,
          mode: "auto",
          language: explicitLanguage,
          acceptLanguage,
          ocrLanguages,
          signal
        });

        if (reply.result.status === "image_required" && !signal.aborted) {
          // If live camera preview is already streaming (e.g. during Start Assistance / Live Vision),
          // run quality-aware autoCaptureFrame with audible guidance!
          if (isCameraVideoLive()) {
            const capture = await autoCaptureFrame({
              video: document.querySelector("#camera-video"),
              language: statusLang,
              signal,
              onGuidance: ({ message }) => {
                updateCompanionCaption(message, statusLocale);
                detail.setStatus(message);
                detail.speak(message, { lang: statusLocale });
              }
            });
            if (signal.aborted) return;
            updateCompanionCaption(guidanceText("captured", statusLang), statusLocale);
            turnKind = "analyze";
            const streamed = await analyzePhotoWithOptionalStream({
              image: capture.blob,
              query,
              mode: "auto",
              language: explicitLanguage,
              acceptLanguage,
              ocrLanguages,
              mirrored: workspaceMirrored,
              signal
            }, { speakSentences: !speechService.isMuted(), statusLocale });
            reply = streamed.reply;
            streamedSpeech = streamed.streamedAnySentence;
            markPhotoAnalyzed(capture.blob);
          } else if (typeof detail.capturePhoto === "function") {
            setStatus(strings.capturing, { announce: false });
            updateCompanionCaption(strings.capturing, statusLocale);
            detail.setOperation(strings.capturing);
            detail.setStatus(strings.capturing);

            const outcome = await detail.capturePhoto();
            if (signal.aborted) return;

            currentPhoto = getPhoto();
            if (outcome?.code === "captured" && currentPhoto) {
              setStatus(strings.processing, { announce: false });
              detail.setOperation(strings.processing);
              turnKind = "analyze";
              const streamed = await analyzePhotoWithOptionalStream({
                image: currentPhoto,
                query,
                mode: "auto",
                language: explicitLanguage,
                acceptLanguage,
                ocrLanguages,
                mirrored: false,
                signal
              }, { speakSentences: !speechService.isMuted(), statusLocale });
              reply = streamed.reply;
              streamedSpeech = streamed.streamedAnySentence;
              markPhotoAnalyzed(currentPhoto);
            } else {
              const recovery = [outcome?.message, strings.captureFallback].filter(Boolean).join(" ");
              setStatus(recovery, { error: true });
              updateCompanionCaption(recovery, statusLocale);
              detail.cue("error");
              detail.setStatus(recovery, true);
              detail.speak(recovery, { lang: statusLocale });
              return;
            }
          }
        }
      }

      if (signal.aborted || turnToken !== activeVoiceTurnToken) return;
      const elapsedMs = Date.now() - turnStartedAt;
      if (workspaceTurnSource) workspaceTurnSource.textContent = "Conversational Answer";
      if (workspaceIntent) workspaceIntent.textContent = reply.result.query_category || reply.result.goal || "visual_qa";
      if (workspaceLatency) workspaceLatency.textContent = `${elapsedMs} ms`;
      recordDiagnosticEvent({
        stage: "voice_query_complete",
        turnToken,
        status: reply.result.status,
        intent: reply.result.query_category || reply.result.goal || null,
        modelUsed: reply.result.model_used || null,
        latencyMs: elapsedMs
      });
      renderReply(reply, query, turnKind, { skipOwnSpeech: true });
      const ok = ["completed", "partial"].includes(reply.result.status);
      detail.cue(ok ? "success" : "error");
      detail.setStatus(reply.result.response_text, !ok && ["error", "unavailable", "timeout"].includes(reply.result.status));
      if (!speechService.isMuted() && !streamedSpeech && reply.result.response_text?.trim()) {
        if (companionStateBadge) companionStateBadge.textContent = "Speaking";
        detail.speak(reply.result.response_text, {
          lang: reply.speechLocale,
          segments: reply.speechSegments
        });
      }
    } catch (error) {
      terminalError = true;
      if (signal.aborted || (error instanceof AgentClientError && error.code === "cancelled")) {
        resetWorkspaceTerminalState("Cancelled", strings.cancelled);
        return;
      }
      if (error instanceof AgentClientError && error.code === "agent_disabled") {
        agentAvailable = false;
        try {
          await runLegacyVoiceFallback({
            query,
            image: getPhoto(),
            language: explicitLanguage ?? statusLang,
            ocrLanguages,
            signal,
            detail
          });
          return;
        } catch (fallbackErr) {
          const spokenErr = handleError(fallbackErr, { lang: statusLang });
          detail.cue("error");
          detail.setStatus(spokenErr, true);
          if (!speechService.isMuted()) detail.speak(spokenErr, { lang: statusLocale });
          return;
        }
      }
      const spokenError = handleError(error, { lang: statusLang });
      detail.cue("error");
      detail.setStatus(spokenError, true);
      if (!speechService.isMuted()) detail.speak(spokenError, { lang: statusLocale });
    } finally {
      clearTimeout(slowProgressTimer);
      busy = false;
      updateSessionUI();
      if (wasObserving && controller.isActive()) {
        if (companionPrefs.awarenessMode === "awareness") {
          controller.resumeObservation();
        } else {
          if (companionStateBadge) companionStateBadge.textContent = "Listening for Follow-up";
          if (companionPrefs.continuousConversation) {
            document.dispatchEvent(new CustomEvent("visionassistant:mic-resume"));
          }
        }
      } else if (companionStateBadge && !controller.isActive() && !terminalError) {
        companionStateBadge.textContent = "Ready";
      }
    }
  }

  async function probeBackend() {
    const url = client.getBaseUrl();
    if (backendBadge) backendBadge.textContent = `Checking ${url}…`;
    if (backendReadinessStatus) backendReadinessStatus.textContent = `Checking ${url}…`;
    try {
      const [readyRes, caps] = await Promise.all([
        client.ready(),
        client.capabilities({ language: selectedAcceptLanguage() })
      ]);
      agentAvailable = caps.enabled === true;

      // Probe optional A1–A45 companion STT capability honestly (never claims offline STT unless true).
      let sttInfo = null;
      if (Object.hasOwn(caps, "vlm_enabled") && typeof client.sttStatus === "function") {
        try {
          sttInfo = await client.sttStatus();
          companionEndpointsReady = true;
        } catch {
          sttInfo = null;
        }
      }
      const sttOfflineCapable = Boolean(sttInfo?.available && sttInfo?.is_offline_capable);
      connectivityMonitor.updateBackendStatus({
        reachable: true,
        vlmAvailable: Boolean(caps.vlm_enabled),
        sttAvailable: sttOfflineCapable,
        sttProvider: sttInfo?.provider ?? null
      });
      refreshConnectivityBanner();

      const readyText = readyRes.body.ready
        ? "Ready"
        : readyRes.body.warmup_status === "warming" ? "Warming up models" : "Not ready";
      const currencyText = caps.currency ? "Currency (Experimental)" : "Currency disabled";
      const vlmText = caps.vlm_enabled ? `Local VLM: ${caps.vlm_model || "active"}` : "Local VLM offline (YOLO + OCR)";
      const sttText = sttOfflineCapable ? `Local STT: ${sttInfo.provider}` : "Browser speech";
      const agentText = caps.enabled ? "AI Assistant enabled" : "AI Assistant disabled (Quick Actions available)";
      const summary = `${readyText} · ${agentText} · ${vlmText} · ${sttText} · ${currencyText}`;
      if (backendBadge) backendBadge.textContent = summary;
      if (backendReadinessStatus) {
        backendReadinessStatus.textContent = `${url}: ${summary}. Max upload: ${Math.round((caps.max_upload_bytes || 10485760) / (1024 * 1024))} MB.`;
      }
      if (capabilityNote) {
        const currencyNote = caps.currency
          ? "Experimental Indian currency recognition (₹10–₹500, single note only; does not detect counterfeits or withdrawn ₹2000 notes) is enabled for controlled testing."
          : "Currency recognition is currently disabled.";
        capabilityNote.textContent = caps.enabled
          ? `Connected to ${url}. ${vlmText}. ${sttText}. Supports general visual Q&A, OCR, object detection, expiry checking, camera framing guidance, and multilingual voice follow-ups. ${currencyNote}`
          : `Connected to ${url}, but AGENT_ENABLED is false. Single-photo analysis remains available.`;
      }
      if (companionServiceNote && !speechService.isMuted()) {
        companionServiceNote.textContent = readyRes.body.ready
          ? (caps.vlm_enabled ? `Ready · ${caps.vlm_model || "Local VLM"} · Audio on` : "Ready · Audio on")
          : "Warming up…";
      }
    } catch (error) {
      connectivityMonitor.updateBackendStatus({ reachable: false, vlmAvailable: false, sttAvailable: false });
      refreshConnectivityBanner();
      const msg = error instanceof AgentClientError
        ? `Offline (${error.message})`
        : "Backend unreachable";
      if (backendBadge) backendBadge.textContent = msg;
      if (backendReadinessStatus) {
        backendReadinessStatus.textContent = `Could not reach ${url}. Start the local backend server or update the URL above.`;
      }
      if (companionServiceNote) companionServiceNote.textContent = "Server offline";
    }
    updateSessionUI();
  }

  async function runTurn(kind) {
    if (busy || !agentAvailable) return;
    const query = queryInput.value.trim();
    if (!query) {
      setStatus("Enter a question or instruction before sending.", { error: true });
      queryInput.focus();
      return;
    }
    const explicitLanguage = selectedExplicitLanguage();
    const acceptLanguage = selectedAcceptLanguage();
    const ocrLanguages = selectedOcrProfile();
    const image = getPhoto();

    if (kind === "analyze" && !image) {
      setStatus("No photo is available yet. Use Start Camera or Upload Photo first.", { error: true });
      return;
    }

    const wasObserving = controller.isActive();
    if (wasObserving) controller.pauseObservation();
    stopSpeaking();
    busy = true;
    setStatus(kind === "analyze" ? "Analyzing photo with AI assistant…" : "Sending follow-up question…");
    if (kind === "analyze" && image) {
      showWorkspaceCapturedFrame(image, {
        banner: "Analysing photo…",
        status: `Analysing: “${query}”`,
        model: "Hybrid Visual Agent"
      });
    }
    updateSessionUI();
    try {
      let reply;
      let streamedSpeech = false;
      if (kind === "analyze") {
        const streamed = await analyzePhotoWithOptionalStream({
          image,
          query,
          mode: "auto",
          language: explicitLanguage,
          acceptLanguage,
          ocrLanguages,
          mirrored: isCameraVideoLive() ? workspaceMirrored : false
        }, { speakSentences: isAutomaticSpeechEnabled() && !speechService.isMuted(), statusLocale: normalizeSpeechLocale(acceptLanguage) });
        reply = streamed.reply;
        streamedSpeech = streamed.streamedAnySentence;
        markPhotoAnalyzed(image);
      } else {
        reply = await client.followup({ query, mode: "auto", language: explicitLanguage, acceptLanguage, ocrLanguages });
      }
      renderReply(reply, query, kind, { skipOwnSpeech: streamedSpeech });
    } catch (error) {
      handleError(error);
    } finally {
      busy = false;
      updateSessionUI();
      if (wasObserving && controller.isActive()) controller.resumeObservation();
    }
  }

  // Primary Voice First Home Screen listeners
  assistToggleBtn?.addEventListener("click", async () => {
    speechService.unlock();
    if (controller.isActive()) {
      await controller.stopAssistance();
    } else {
      await controller.startAssistance();
    }
  });

  async function askViaLocalSttFallback() {
    const lang = selectedAcceptLanguage();
    const locale = normalizeSpeechLocale(lang);
    const abortCtrl = new AbortController();
    localSttAbortController = abortCtrl;
    updateSessionUI();
    try {
      updateCompanionCaption("Listening via local offline speech recognition (up to 5 seconds)…", locale);
      if (companionStateBadge) companionStateBadge.textContent = "Listening";
      const wavBlob = await recordBoundedWavClip({ durationMs: 5000, signal: abortCtrl.signal });
      if (abortCtrl.signal.aborted) return;
      updateCompanionCaption("Transcribing locally…", locale);
      const res = await client.transcribeAudio({ audio: wavBlob, language: lang, signal: abortCtrl.signal });
      if (res.is_silence || !res.transcript?.trim()) {
        const msg = "No speech was heard. Tap Ask Question and speak closer to the microphone.";
        updateCompanionCaption(msg, locale);
        void speechService.speak(msg, { lang: locale, priority: "high" });
        return;
      }
      if (res.noise_level === "noisy") {
        setStatus("Background noise was detected; transcription accuracy may vary.");
      }
      await controller.askQuestion(res.transcript.trim());
    } catch (err) {
      const msg = err?.message || "Local speech transcription failed. Type your question in Manual Tools.";
      updateCompanionCaption(msg, locale);
      void speechService.speak(msg, { lang: locale, priority: "high" });
    } finally {
      localSttAbortController = null;
      updateSessionUI();
    }
  }

  assistAskBtn?.addEventListener("click", () => {
    speechService.unlock();
    if (controller.isActive()) controller.pauseObservation();
    stopSpeaking();
    const micBtn = document.querySelector("#microphone");
    const webSpeechUsable = Boolean(micBtn && micBtn.getAttribute("aria-disabled") !== "true");
    if (webSpeechUsable && connectivityMonitor.isNetworkOnline()) {
      micBtn.click();
    } else if (connectivityMonitor.isLocalSttAvailable() && typeof client.transcribeAudio === "function") {
      void askViaLocalSttFallback();
    } else if (webSpeechUsable) {
      micBtn.click();
    } else {
      // If speech recognition is unsupported in this browser, open manual tools and focus query input.
      if (manualDisclosure) manualDisclosure.open = true;
      queryInput?.focus();
      const msg = "Speech recognition is unavailable in this browser. Type your question in the text box or upload a photo.";
      updateCompanionCaption(msg, selectedAcceptLanguage());
      void speechService.speak(msg, { lang: normalizeSpeechLocale(selectedAcceptLanguage()), priority: "high" });
    }
  });

  assistGuidanceBtn?.addEventListener("click", async () => {
    speechService.unlock();
    if (busy) return;
    stopSpeaking();
    clearWorkspaceGuidance();
    busy = true;
    updateSessionUI();
    try {
      await controller.checkFraming({ task: "general", includeObjects: true });
    } catch (error) {
      const msg = handleError(error);
      if (!speechService.isMuted()) {
        void speechService.speak(msg, { lang: normalizeSpeechLocale(selectedAcceptLanguage()), priority: "high" });
      }
    } finally {
      busy = false;
      updateSessionUI();
    }
  });

  assistHelpBtn?.addEventListener("click", () => {
    speechService.unlock();
    const lang = selectedAcceptLanguage();
    const locale = normalizeSpeechLocale(lang);
    const msg = (LOCALIZED_VOICE_STATUS[lang] ?? LOCALIZED_VOICE_STATUS.en).helpSpoken;
    updateCompanionCaption(msg, locale);
    if (!speechService.isMuted()) {
      void speechService.speak(msg, { lang: locale, priority: "high", allowRepeat: true });
    }
  });

  assistAudioRecoverBtn?.addEventListener("click", async () => {
    speechService.unlock();
    const payload = pendingBlockedAudio;
    pendingBlockedAudio = null;
    if (assistAudioRecoverBtn) assistAudioRecoverBtn.hidden = true;
    if (payload?.segments?.length) {
      await speechService.speak(payload.segments, { lang: payload.lang, priority: "high", allowRepeat: true, remember: false });
    } else if (lastReply?.speechSegments?.length) {
      await speechService.speak(lastReply.speechSegments, { lang: lastReply.speechLocale ?? "en-IN", priority: "high", allowRepeat: true });
    } else {
      await controller.repeatLastResponse();
    }
  });

  assistUploadBtn?.addEventListener("click", () => {
    const uploadInput = document.querySelector("#camera-upload");
    if (uploadInput) {
      uploadInput.click();
    } else {
      if (manualDisclosure) manualDisclosure.open = true;
      document.querySelector("#camera-upload-button")?.focus();
    }
  });

  assistCancelBtn?.addEventListener("click", () => {
    stopSpeaking();
    client.cancel();
    localSttAbortController?.abort("cancelled");
    if (isHapticsCurrentlyEnabled()) hapticProvider.trigger("stopped");
    const lang = selectedAcceptLanguage();
    const cancelledMsg = (LOCALIZED_VOICE_STATUS[lang] ?? LOCALIZED_VOICE_STATUS.en).cancelled;
    setStatus(cancelledMsg);
    resetWorkspaceTerminalState("Cancelled", cancelledMsg);
    updateCompanionCaption(cancelledMsg, lang);
    updateSessionUI();
  });

  assistClearWatchBtn?.addEventListener("click", () => {
    setWatchObject(null);
    updateCompanionCaption("Stopped watching for a specific object.", selectedAcceptLanguage());
  });

  assistRepeatBtn?.addEventListener("click", async () => {
    speechService.unlock();
    if (lastReply?.speechSegments?.length) {
      await speechService.speak(lastReply.speechSegments, {
        lang: lastReply.speechLocale ?? "en-IN",
        priority: "high",
        allowRepeat: true
      });
      return;
    }
    await controller.repeatLastResponse();
  });

  async function runAudioDiagnostic() {
    const lang = selectedAcceptLanguage();
    const diag = await speechService.runStartupDiagnostic(lang);
    const note = diag.spoken
      ? `Audio diagnostic finished (${diag.voiceName ?? diag.locale}).`
      : "Speech synthesis is unavailable or blocked. Captions and screen-reader announcements remain active.";
    if (companionServiceNote) companionServiceNote.textContent = diag.spoken ? "Audio verified" : "Caption mode";
    updateCompanionCaption(note, diag.locale);
  }

  assistAudioCheckBtn?.addEventListener("click", () => void runAudioDiagnostic());
  quickSetupAudio?.addEventListener("click", () => void runAudioDiagnostic());

  quickSetupLang?.addEventListener("change", () => {
    const chosen = quickSetupLang.value;
    const recSelect = document.querySelector("#speech-language");
    const outSelect = document.querySelector("#speech-output");
    if (chosen === "ta-IN") {
      if (outSelect) {
        outSelect.value = "ta-IN";
        outSelect.dispatchEvent(new Event("change"));
      }
    } else if (recSelect) {
      recSelect.value = chosen;
      recSelect.dispatchEvent(new Event("change"));
      if (outSelect) {
        outSelect.value = "follow";
        outSelect.dispatchEvent(new Event("change"));
      }
    }
    void runAudioDiagnostic();
  });

  assistPauseBtn?.addEventListener("click", () => {
    if (controller.getState() === ASSISTANT_STATES.PAUSED) controller.resumeObservation();
    else controller.pauseObservation();
  });

  speechMuteBtn?.addEventListener("click", () => {
    const nextMuted = !speechService.isMuted();
    speechService.setMuted(nextMuted);
    speechMuteBtn.setAttribute("aria-pressed", String(nextMuted));
    speechMuteBtn.textContent = nextMuted ? "Audio Muted" : "Audio On";
    const automaticBtn = document.querySelector("#speech-automatic");
    if (automaticBtn) {
      automaticBtn.setAttribute("aria-pressed", String(!nextMuted));
      if (automaticBtn.lastElementChild) automaticBtn.lastElementChild.textContent = nextMuted ? "Off" : "On";
    }
  });

  // Secondary / manual controls listeners
  sendPhotoBtn?.addEventListener("click", () => void runTurn("analyze"));
  sendFollowupBtn?.addEventListener("click", () => void runTurn("followup"));

  useVoiceBtn?.addEventListener("click", () => {
    const transcript = document.querySelector("#voice-transcript")?.textContent?.trim();
    if (!transcript) {
      setStatus("No voice transcript is available yet. Speak a command first or type your question.");
      return;
    }
    queryInput.value = transcript;
    queryInput.focus();
    setStatus("Copied the last recognized voice transcript into the question box.");
  });

  speakBtn?.addEventListener("click", () => {
    if (!lastReply?.speechSegments?.length) return;
    void speechService.speak(lastReply.speechSegments, {
      lang: lastReply.speechLocale ?? "en-IN",
      priority: "high",
      allowRepeat: true
    });
  });

  stopSpeechBtn?.addEventListener("click", () => {
    stopSpeaking();
    setStatus("Speech stopped.", { announce: false });
  });

  cancelBtn?.addEventListener("click", () => {
    if (client.cancel()) {
      setStatus("Assistant request cancelled. You can retry within 30 seconds or send a new question.");
    }
  });

  retryBtn?.addEventListener("click", async () => {
    if (busy) return;
    stopSpeaking();
    busy = true;
    setStatus("Retrying previous assistant request with the same request ID…");
    updateSessionUI();
    try {
      const reply = await client.retryLast();
      renderReply(reply, null, "retry");
    } catch (error) {
      handleError(error);
    } finally {
      busy = false;
      updateSessionUI();
    }
  });

  clearBtn?.addEventListener("click", async () => {
    if (busy || !client.getSessionInfo().active) return;
    busy = true;
    updateSessionUI();
    try {
      await client.clearSession({ language: selectedAcceptLanguage() });
      lastAnalyzedPhoto = null;
      lastReply = null;
      if (responseBox) responseBox.hidden = true;
      if (warningsBox) warningsBox.hidden = true;
      setStatus("Visual context cleared for the current session. Upload or capture a new photo to continue.");
    } catch (error) {
      handleError(error);
    } finally {
      busy = false;
      updateSessionUI();
    }
  });

  newSessionBtn?.addEventListener("click", async () => {
    if (busy || !agentAvailable) return;
    stopSpeaking();
    busy = true;
    updateSessionUI();
    try {
      if (client.getSessionInfo().active) {
        try {
          await client.deleteSession({ language: selectedAcceptLanguage() });
        } catch {
          client.resetLocalSession();
        }
      }
      await client.startSession({ language: selectedAcceptLanguage() });
      lastAnalyzedPhoto = null;
      history = [];
      lastReply = null;
      if (responseBox) responseBox.hidden = true;
      if (warningsBox) warningsBox.hidden = true;
      renderHistory();
      setStatus("Started a new private assistant session.");
    } catch (error) {
      handleError(error);
    } finally {
      busy = false;
      updateSessionUI();
    }
  });

  backendSaveBtn?.addEventListener("click", () => {
    try {
      const saved = applyBackendUrl(backendUrlInput.value.trim(), { persist: true });
      if (backendReadinessStatus) backendReadinessStatus.textContent = `Saved ${saved}. Checking readiness…`;
      void probeBackend();
    } catch (error) {
      if (backendReadinessStatus) {
        backendReadinessStatus.textContent = error?.message || "Invalid backend URL. Use http:// or https:// without credentials.";
      }
    }
  });

  backendCheckBtn?.addEventListener("click", () => void probeBackend());

  document.addEventListener("visionassistant:voice-query", event => {
    if (!event?.detail?.transcript?.trim()) return;
    event.preventDefault();
    event.detail.accept(handleVoiceQuery(event.detail));
  });

  document.addEventListener("visionassistant:preferences", () => {
    syncDisclosureToMode();
  });

  speechVolumeSelect?.addEventListener("change", () => saveCompanionPrefs({ volume: Number(speechVolumeSelect.value) || 1 }));
  speechVoiceSelect?.addEventListener("change", () => saveCompanionPrefs({ preferredVoice: speechVoiceSelect.value }));
  awarenessModeSelect?.addEventListener("change", () => {
    const mode = awarenessModeSelect.value;
    if (!["quiet", "conversational", "awareness"].includes(mode)) return;
    saveCompanionPrefs({
      awarenessMode: mode,
      liveVisionVerbosity: mode === "quiet" ? "off" : mode === "awareness" ? "detailed" : "changes"
    });
    controller.liveVision.setAwarenessMode(mode);
    if (controller.isActive()) {
      if (mode === "awareness") controller.liveVision.start();
      else controller.liveVision.stop();
    }
  });
  liveVisionVerbositySelect?.addEventListener("change", () => saveCompanionPrefs({ liveVisionVerbosity: liveVisionVerbositySelect.value }));
  autoCaptureToggle?.addEventListener("change", () => saveCompanionPrefs({ autoCapture: autoCaptureToggle.checked }));
  continuousToggle?.addEventListener("change", () => saveCompanionPrefs({ continuousConversation: continuousToggle.checked }));
  wakeWordToggle?.addEventListener("change", () => {
    const enabled = wakeWord.setEnabled(wakeWordToggle.checked);
    saveCompanionPrefs({ wakeWord: enabled });
  });

  document.addEventListener("visionassistant:reset", () => {
    wakeWord.setEnabled(false);
    saveCompanionPrefs({ ...DEFAULT_COMPANION_PREFS });
  });

  // Emergency instant stop via Escape key when no modal dialog is open (Phase K28).
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (document.querySelector("#settings-dialog")?.open || document.querySelector("#onboarding-dialog")?.open) return;
    if (controller.isActive() || speechService.isSpeaking() || busy) {
      stopSpeaking();
      client.cancel();
      wakeWord.pause();
      if (controller.isActive()) void controller.stopAssistance();
    }
  });

  document.addEventListener("visionassistant:camera-progress", () => {
    syncWorkspaceCamera();
  });

  document.addEventListener("visionassistant:camera", event => {
    syncWorkspaceCamera();
    const code = event?.detail?.code;
    if (code === "NotAllowedError" || code === "SecurityError" || code === "insecure") {
      const lang = selectedAcceptLanguage();
      const locale = normalizeSpeechLocale(lang);
      const guidance = (LOCALIZED_VOICE_STATUS[lang] ?? LOCALIZED_VOICE_STATUS.en).cameraDenied;
      updateCompanionCaption(guidance, locale);
      if (isHapticsCurrentlyEnabled()) hapticProvider.trigger("error");
      if (!speechService.isMuted()) {
        void speechService.speak(guidance, { lang: locale, priority: "high", allowRepeat: true });
      }
      assistUploadBtn?.focus?.();
    }
  });

  document.addEventListener("visionassistant:voice-status", event => {
    const info = event?.detail;
    if (!info) return;
    if (workspaceMicState) {
      workspaceMicState.textContent = info.listening ? "Listening" : (info.error ? `Error: ${info.message}` : "Standby");
    }
    if (info.listening && companionStateBadge && !busy) {
      companionStateBadge.textContent = "Listening";
      updateCompanionCaption("Listening… ask your question naturally.", selectedAcceptLanguage());
    } else if (info.error && !busy) {
      updateCompanionCaption(info.message, selectedAcceptLanguage());
      if (/permission|denied/i.test(String(info.message || ""))) {
        if (isHapticsCurrentlyEnabled()) hapticProvider.trigger("error");
        if (manualDisclosure) manualDisclosure.open = true;
        queryInput?.focus?.();
      }
    }
  });

  workspaceCollapseBtn?.addEventListener("click", () => {
    if (!workspaceBody) return;
    const nextCollapsed = !workspaceBody.hidden;
    workspaceBody.hidden = nextCollapsed;
    workspaceCollapseBtn.setAttribute("aria-expanded", String(!nextCollapsed));
    workspaceCollapseBtn.textContent = nextCollapsed ? "Show Camera" : "Collapse";
  });

  document.addEventListener("visionassistant:image", event => {
    if (!event.detail) {
      lastAnalyzedPhoto = null;
      clearOverlayCanvas(workspaceOverlay);
    } else {
      if (lastAnalyzedPhoto && lastAnalyzedPhoto.blob !== event.detail) {
        lastAnalyzedPhoto = null;
      }
      showWorkspaceCapturedFrame(event.detail, {
        banner: "Photo ready",
        status: "Photo captured / uploaded and ready for questions.",
        model: "—"
      });
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopSpeaking();
      wakeWord.pause();
      if (controller.isActive()) controller.pauseObservation();
    } else {
      syncWorkspaceCamera();
      if (!connectivityMonitor.isBackendReachable()) void probeBackend();
      if (companionPrefs.wakeWord) wakeWord.resume();
    }
  });
  globalThis.addEventListener?.("pagehide", () => {
    stopSpeaking();
    wakeWord.setEnabled(false);
    client.cancel();
    clearWorkspaceThumb();
    if (controller.isActive()) void controller.stopAssistance({ announce: false });
  });

  syncWorkspaceCamera();

  applyCompanionPrefsToDOM();
  if (companionPrefs.wakeWord) wakeWord.setEnabled(true);

  // Direct Voice First mobile shortcut launch (?launch=voice|live&mode=&lang=&source=&action=)
  const launch = parseLaunchParams(globalThis.location?.search ?? "");
  try {
    if (launch.requestedLanguage) {
      const langMap = { en: "en-IN", hi: "hi-IN", ta: "ta-IN" };
      const targetLocale = langMap[launch.requestedLanguage];
      const outSelect = document.querySelector("#speech-output");
      const recSelect = document.querySelector("#speech-language");
      if (targetLocale && outSelect) {
        outSelect.value = targetLocale;
        outSelect.dispatchEvent(new Event("change"));
      }
      if (launch.requestedLanguage !== "ta" && targetLocale && recSelect) {
        recSelect.value = targetLocale;
        recSelect.dispatchEvent(new Event("change"));
      }
      if (quickSetupLang && targetLocale) quickSetupLang.value = targetLocale;
    }
    if (launch.requestedAwarenessMode) {
      saveCompanionPrefs({
        awarenessMode: launch.requestedAwarenessMode,
        liveVisionVerbosity: launch.requestedAwarenessMode === "quiet" ? "off"
          : launch.requestedAwarenessMode === "awareness" ? "detailed" : "changes"
      });
      controller.liveVision.setAwarenessMode(launch.requestedAwarenessMode);
    }
    if (launch.experimentalWakeOptIn) {
      const enabled = wakeWord.setEnabled(true);
      saveCompanionPrefs({ wakeWord: enabled });
    }
    if (launch.autoFocusVoice) {
      const targetBtn = launch.requestedAction === "framing" && assistGuidanceBtn
        ? assistGuidanceBtn
        : assistToggleBtn;
      targetBtn?.focus?.();
      const sourceLabels = {
        siri: "Siri Shortcut",
        action_button: "iPhone Action Button",
        back_tap: "Back Tap",
        android_shortcut: "Android Shortcut",
        pwa_shortcut: "Home Screen shortcut",
        wearable_button: "Hardware shortcut"
      };
      const via = sourceLabels[launch.activationSource] || "Voice First shortcut";
      const shortcutMsg = launch.requestedAction === "framing"
        ? `Opened via ${via} for camera framing. Tap Check Framing or Start Assistance to activate the camera.`
        : `Opened via ${via}. Mobile browsers require one tap to activate camera and microphone — tap Start Assistance now.`;
      if (companionShortcutBanner && companionShortcutText) {
        companionShortcutText.textContent = shortcutMsg;
        companionShortcutBanner.hidden = false;
      }
      updateCompanionCaption(shortcutMsg, selectedAcceptLanguage());
    }
  } catch {
    // Ignore malformed query string.
  }

  // Connectivity listeners (honest offline/online detection)
  globalThis.addEventListener?.("online", () => {
    refreshConnectivityBanner();
    void probeBackend();
  });
  globalThis.addEventListener?.("offline", () => {
    refreshConnectivityBanner();
  });

  // Android Chrome PWA install prompt handling
  globalThis.addEventListener?.("beforeinstallprompt", event => {
    event.preventDefault();
    deferredInstallPrompt = event;
    if (pwaInstallBtn) pwaInstallBtn.hidden = false;
  });
  globalThis.addEventListener?.("appinstalled", () => {
    deferredInstallPrompt = null;
    if (pwaInstallBtn) pwaInstallBtn.hidden = true;
    setStatus("VisionAssistant installed on your device.");
  });
  pwaInstallBtn?.addEventListener("click", async () => {
    if (!deferredInstallPrompt) return;
    try {
      deferredInstallPrompt.prompt();
      await deferredInstallPrompt.userChoice;
    } catch {
      // User dismissed or browser blocked prompt.
    } finally {
      deferredInstallPrompt = null;
      pwaInstallBtn.hidden = true;
    }
  });

  // Safe Service Worker registration (static shell only; never caches /api/* or media)
  try {
    const proto = globalThis.location?.protocol;
    const host = globalThis.location?.hostname;
    const swEligible = proto === "https:" || host === "localhost" || host === "127.0.0.1";
    if (swEligible && globalThis.navigator?.serviceWorker && typeof globalThis.navigator.serviceWorker.register === "function") {
      void globalThis.navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => {
        // Non-fatal if SW registration is blocked by browser privacy mode.
      });
    }
  } catch {
    // Safe no-op in non-browser environments.
  }

  syncDisclosureToMode();
  const initialUrl = resolveConfiguredBackendUrl();
  applyBackendUrl(initialUrl, { persist: false });
  if (autoProbe) void probeBackend();

  return {
    probeBackend,
    applyBackendUrl,
    stopSpeaking,
    handleVoiceQuery,
    setWatchObject,
    getWatchObject: () => activeWatchObject,
    getLaunchContext: () => launch,
    getDeviceCapabilities: () => deviceCapabilities,
    getConnectivitySummary: () => connectivityMonitor.getSummary(),
    controller,
    speechService
  };
}

if (typeof document !== "undefined" && (document.querySelector?.("#assistant-panel") || document.querySelector?.("#companion-home"))) {
  setupAssistant();
}
