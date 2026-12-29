/**
 * Hardware-Independent Device, Activation, Haptic & Connectivity Providers (Phases L13–L16).
 *
 * Isolates browser-specific media, activation, haptic, and connectivity behavior behind
 * clean provider interfaces so the web PWA, future native iOS/Android wrappers, Bluetooth
 * headsets, and smart-glasses companions share one consistent accessibility contract.
 *
 * Honest capability reporting:
 * - Experimental wake-word matching is strictly foreground-only and opt-in (`isBackgroundCapable: false`).
 * - Browser haptics degrade cleanly to no-op on platforms without `navigator.vibrate` (such as iOS Safari).
 * - Connectivity monitoring never misrepresents cloud-backed browser Web Speech as offline-capable.
 */

export const ACTIVATION_MODES = Object.freeze({
  MANUAL: "manual",
  BROWSER_SHORTCUT: "browser_shortcut",
  DEEP_LINK: "deep_link",
  EXPERIMENTAL_WAKE_WORD: "experimental_wake_word",
  HARDWARE_BUTTON: "hardware_button"
});

export const HAPTIC_PATTERNS = Object.freeze({
  listening: [30],
  captured: [20, 40, 20],
  ready: [25],
  adjust: [30, 45, 30],
  warning: [90, 50, 90],
  object_found: [25, 35, 25],
  error: [80, 50, 80],
  stopped: [45]
});

const VALID_MODES = new Set(["quiet", "conversational", "awareness"]);
const VALID_LANGS = new Set(["en", "hi", "ta"]);
const VALID_SOURCES = new Set([
  "manual",
  "siri",
  "action_button",
  "back_tap",
  "android_shortcut",
  "wearable_button",
  "pwa_shortcut"
]);

/**
 * Parse launch query parameters for PWA shortcuts, iOS Shortcuts / Action Button / Back Tap,
 * Android App Shortcuts, and wearable deep links.
 * Never activates camera or microphone silently without explicit user/OS permission flow.
 */
export function parseLaunchParams(search = "") {
  const params = new URLSearchParams(String(search || "").startsWith("?") ? search : `?${search || ""}`);
  const launchRaw = (params.get("launch") || "").trim().toLowerCase();
  const modeRaw = (params.get("mode") || "").trim().toLowerCase();
  const langRaw = (params.get("lang") || "").trim().toLowerCase();
  const sourceRaw = (params.get("source") || "").trim().toLowerCase();
  const wakeRaw = (params.get("wake") || "").trim().toLowerCase();
  const actionRaw = (params.get("action") || "").trim().toLowerCase();
  const VALID_ACTIONS = new Set(["ask", "framing", "read"]);

  return {
    launchMode: launchRaw || null,
    autoFocusVoice: launchRaw === "voice" || launchRaw === "assistant" || launchRaw === "live",
    requestedAwarenessMode: VALID_MODES.has(modeRaw)
      ? modeRaw
      : (launchRaw === "live" ? "awareness" : null),
    requestedLanguage: VALID_LANGS.has(langRaw) ? langRaw : null,
    requestedAction: VALID_ACTIONS.has(actionRaw) ? actionRaw : null,
    activationSource: VALID_SOURCES.has(sourceRaw) ? sourceRaw : (launchRaw ? "pwa_shortcut" : "manual"),
    experimentalWakeOptIn: wakeRaw === "1" || wakeRaw === "true"
  };
}

/**
 * Honest platform capability snapshot for desktop, iPhone/iOS Safari, Android Chrome, and standalone PWA.
 */
export function detectDeviceCapabilities(env = globalThis) {
  const nav = env?.navigator || {};
  const win = env?.window || env || {};
  const ua = String(nav.userAgent || "");
  const isIOS = /iPhone|iPad|iPod/i.test(ua) || (nav.platform === "MacIntel" && Number(nav.maxTouchPoints || 0) > 1);
  const isAndroid = /Android/i.test(ua);
  const isMobile = isIOS || isAndroid || /Mobile/i.test(ua);
  const supportsCamera = Boolean(nav.mediaDevices && typeof nav.mediaDevices.getUserMedia === "function");
  const supportsWebSpeech = Boolean(win.SpeechRecognition || win.webkitSpeechRecognition);
  const supportsSpeechSynthesis = Boolean(win.speechSynthesis && typeof win.speechSynthesis.speak === "function");
  const supportsVibration = typeof nav.vibrate === "function" && !isIOS;
  const supportsWakeLock = Boolean(nav.wakeLock && typeof nav.wakeLock.request === "function");
  const isStandalonePWA = Boolean(
    nav.standalone === true ||
    (typeof win.matchMedia === "function" && win.matchMedia("(display-mode: standalone)")?.matches)
  );

  return {
    isIOS,
    isAndroid,
    isMobile,
    isStandalonePWA,
    supportsCamera,
    preferredCameraFacing: isMobile ? "environment" : "user",
    supportsWebSpeech,
    supportsSpeechSynthesis,
    supportsVibration,
    supportsWakeLock,
    speechRecognitionOfflineCapable: false,
    recommendedActivation: isIOS
      ? "iOS Shortcut / Action Button / Back Tap launching ?launch=voice"
      : isAndroid
        ? "Android App Shortcut or hardware volume/assistant button launching ?launch=voice"
        : "Space/Enter on Start Assistance or browser shortcut"
  };
}

/**
 * Haptic feedback provider with safe no-op degradation on unsupported platforms (e.g., iOS Safari).
 */
export function createBrowserHapticProvider({ navigatorObj = globalThis.navigator, enabled = true } = {}) {
  let isEnabled = Boolean(enabled);
  const supported = Boolean(navigatorObj && typeof navigatorObj.vibrate === "function");

  return {
    kind: "browser_haptics",
    isSupported: supported,
    isEnabled: () => isEnabled,
    setEnabled(next) {
      isEnabled = Boolean(next);
    },
    trigger(eventName) {
      if (!isEnabled || !supported) return false;
      const pattern = HAPTIC_PATTERNS[eventName];
      if (!pattern) return false;
      try {
        return Boolean(navigatorObj.vibrate(pattern));
      } catch {
        return false;
      }
    }
  };
}

/**
 * Hardware-independent CameraInputProvider for browser getUserMedia or simulated wearable/test streams.
 */
export function createBrowserCameraProvider({ navigatorObj = globalThis.navigator } = {}) {
  let activeStream = null;
  let facingMode = "environment";

  return {
    kind: "browser_camera",
    isSimulated: false,
    isSupported: Boolean(navigatorObj?.mediaDevices?.getUserMedia),
    getFacingMode: () => facingMode,
    isActive: () => Boolean(activeStream),

    async start({ preferredFacing = "environment", maxWidth = 1280, maxHeight = 720 } = {}) {
      if (!navigatorObj?.mediaDevices?.getUserMedia) {
        throw new Error("Camera access is not supported in this browser.");
      }
      facingMode = preferredFacing;
      const stream = await navigatorObj.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: preferredFacing },
          width: { ideal: maxWidth },
          height: { ideal: maxHeight }
        }
      });
      activeStream = stream;
      return stream;
    },

    stop() {
      if (activeStream && typeof activeStream.getTracks === "function") {
        for (const track of activeStream.getTracks()) {
          try {
            track.stop();
          } catch {
            // ignore track stop cleanup errors
          }
        }
      }
      activeStream = null;
    }
  };
}

export function createSimulatedCameraProvider({ frames = [], deviceId = "sim-glasses-cam-1" } = {}) {
  let active = false;
  let connected = true;
  let cursor = 0;

  return {
    kind: "simulated_wearable_camera",
    deviceId,
    isSimulated: true,
    isSupported: true,
    isActive: () => active && connected,
    isConnected: () => connected,

    async start() {
      if (!connected) throw new Error("Simulated wearable camera is disconnected.");
      active = true;
      return { deviceId, simulated: true };
    },

    stop() {
      active = false;
    },

    setConnected(next) {
      connected = Boolean(next);
      if (!connected) active = false;
    },

    captureNextFrame() {
      if (!active || !connected) return null;
      if (!frames.length) {
        return {
          frameId: `sim-frame-${++cursor}`,
          capturedAt: new Date().toISOString(),
          width: 640,
          height: 480,
          simulated: true
        };
      }
      const item = frames[cursor % frames.length];
      cursor += 1;
      return { ...item, capturedAt: new Date().toISOString(), simulated: true };
    }
  };
}

/**
 * Hardware-independent AudioOutputProvider supporting browser SpeechSynthesis or open-ear wearable audio.
 */
export function createSimulatedAudioOutputProvider({ openEarSafe = true } = {}) {
  const spoken = [];
  let speaking = false;

  return {
    kind: "simulated_open_ear_audio",
    isSimulated: true,
    openEarSafe,
    isSpeaking: () => speaking,
    history: () => spoken.slice(),

    speak(text, { lang = "en-IN", rate = 1.0 } = {}) {
      const cleaned = String(text || "").trim();
      if (!cleaned) return false;
      speaking = true;
      spoken.push({ text: cleaned, lang, rate, timestamp: new Date().toISOString() });
      speaking = false;
      return true;
    },

    cancel() {
      speaking = false;
    }
  };
}

/**
 * Experimental foreground-only opt-in wake-phrase detector ("Hey Vision" / "Vision Assistant").
 * Strictly foreground (`isBackgroundCapable: false`), cooldown-guarded to prevent false-positive
 * loops, and strips the wake phrase so trailing questions ("Hey Vision, what am I holding?")
 * route directly to the conversational assistant.
 */
const WAKE_PHRASE_RE = /^(?:hey\s+vision|hi\s+vision|ok\s+vision|vision\s+assistant|हे\s+विज़न|हे\s+विजन|ஹே\s+விஷன்)(?=$|[\s,.:!?-])[\s,.:!?-]*(.*)$/i;

export function createExperimentalWakeWordMatcher({
  enabled = false,
  cooldownMs = 1500,
  nowFn = () => Date.now()
} = {}) {
  let isEnabled = Boolean(enabled);
  let lastTriggerAt = -Infinity;

  return {
    mode: ACTIVATION_MODES.EXPERIMENTAL_WAKE_WORD,
    isExperimental: true,
    isBackgroundCapable: false,
    isEnabled: () => isEnabled,
    setEnabled(next) {
      isEnabled = Boolean(next);
    },
    evaluateTranscript(transcript) {
      if (!isEnabled) return { matched: false, reason: "disabled" };
      const cleaned = String(transcript || "").normalize("NFKC").trim();
      if (!cleaned) return { matched: false, reason: "empty" };
      const match = WAKE_PHRASE_RE.exec(cleaned);
      if (!match) return { matched: false, reason: "no_wake_phrase" };
      const now = nowFn();
      if (now - lastTriggerAt < cooldownMs) {
        return { matched: false, reason: "cooldown" };
      }
      lastTriggerAt = now;
      return {
        matched: true,
        trailingQuery: String(match[1] || "").trim(),
        activationMode: ACTIVATION_MODES.EXPERIMENTAL_WAKE_WORD
      };
    }
  };
}

/**
 * Connectivity & local-backend status monitor that clearly distinguishes network state from
 * local-vision availability.
 */
export function createConnectivityMonitor({ navigatorObj = globalThis.navigator } = {}) {
  let backendReachable = false;
  let localVlmAvailable = false;
  let localSttAvailable = false;
  let localSttProvider = null;

  return {
    isNetworkOnline: () => (typeof navigatorObj?.onLine === "boolean" ? navigatorObj.onLine : true),
    isBackendReachable: () => backendReachable,
    isLocalVlmAvailable: () => localVlmAvailable,
    isLocalSttAvailable: () => localSttAvailable,
    updateBackendStatus({ reachable, vlmAvailable = false, sttAvailable = false, sttProvider = null } = {}) {
      backendReachable = Boolean(reachable);
      localVlmAvailable = Boolean(vlmAvailable);
      localSttAvailable = Boolean(sttAvailable);
      localSttProvider = sttProvider ?? null;
    },
    getSummary() {
      const online = this.isNetworkOnline();
      return {
        online,
        backendReachable,
        localVlmAvailable,
        localSttAvailable,
        localSttProvider,
        browserSpeechAvailable: online,
        statusMessage: !backendReachable
          ? (online
            ? "VisionAssistant backend is unreachable. Start the server or verify the backend URL in Settings."
            : "Device is offline and the backend is unreachable. Cached interface is open; visual AI requires a reachable server.")
          : online
            ? (localSttAvailable
              ? `Connected to visual backend with offline-capable local STT (${localSttProvider || "whisper"}) and browser speech.`
              : "Connected to local visual backend and browser speech services.")
            : (localSttAvailable
              ? `Offline network: local visual analysis and local STT (${localSttProvider || "whisper"}) remain available.`
              : "Offline mode: local visual analysis remains available, but browser speech recognition may be unavailable.")
      };
    }
  };
}
