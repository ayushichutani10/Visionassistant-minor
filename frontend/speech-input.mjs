/**
 * Modular Speech Input Provider & Natural Interruption Control Parser (Phase L4).
 *
 * Abstracted so browser Web Speech API, future local Whisper runtimes, native iOS/Android
 * speech engines, Bluetooth microphones, and wearable microphones share one clean contract.
 * Explicitly declares `isOfflineCapable: false` for browser Web Speech API so the UI never
 * misrepresents cloud-backed browser speech recognition as offline.
 */

export const SPEECH_PROVIDER_KINDS = Object.freeze({
  BROWSER_WEB_SPEECH: "browser_web_speech",
  LOCAL_WHISPER: "local_whisper",
  NATIVE_MOBILE: "native_mobile",
  BLUETOOTH_MIC: "bluetooth_mic",
  WEARABLE_MIC: "wearable_mic"
});

const VOICE_CONTROL_PATTERNS = [
  { action: "stop_assistance", pattern: /^(?:stop assistance|end assistance|shut down|turn off assistant|सहायता बंद करो|உதவியை நிறுத்து)$/i },
  { action: "stop_camera", pattern: /^(?:stop camera|turn off camera|close camera|कैमरा बंद करो|கேமராவை நிறுத்து)$/i },
  { action: "stop_listening", pattern: /^(?:stop listening|mute mic|mic off|सुनना बंद करो|கேட்பதை நிறுத்து)$/i },
  { action: "stop", pattern: /^(?:stop|cancel|wait|hold on|रुको|रद्द करो|நிறுத்து|ரத்து செய்)$/i },
  { action: "repeat", pattern: /^(?:repeat|repeat that|say that again|read that again|फिर से बताओ|दोबारा बताओ|மீண்டும் சொல்லுங்கள்)$/i },
  { action: "speak_slower", pattern: /^(?:speak slower|slower|slow down|धीरे बोलो|மெதுவாக பேசுங்கள்)$/i },
  { action: "speak_faster", pattern: /^(?:speak faster|faster|speed up|तेज़ बोलो|வேகமாக பேசுங்கள்)$/i },
  { action: "pause", pattern: /^(?:pause|pause observing|रोकें|இடைநிறுத்து)$/i },
  { action: "resume", pattern: /^(?:resume|continue|resume observing|जारी रखो|தொடருங்கள்)$/i },
  { action: "mode_quiet", pattern: /^(?:quiet mode|be quiet|silent awareness|शांत मोड|அமைதி பயன்முறை)$/i },
  { action: "mode_conversational", pattern: /^(?:conversational mode|normal mode|conversation mode|बातचीत मोड|உரையாடல் பயன்முறை)$/i },
  { action: "mode_awareness", pattern: /^(?:awareness mode|live awareness|describe surroundings automatically|जागरूकता मोड|விழிப்புணர்வு பயன்முறை)$/i }
];

export function parseDirectVoiceControl(transcript) {
  const cleaned = String(transcript ?? "")
    .normalize("NFKC")
    .trim()
    .replace(/[.!?।]+$/g, "")
    .replace(/\s+/g, " ");
  if (!cleaned) return null;
  for (const { action, pattern } of VOICE_CONTROL_PATTERNS) {
    if (pattern.test(cleaned)) {
      return { action, transcript: cleaned };
    }
  }
  return null;
}

export function createBrowserSpeechInputProvider({
  RecognitionCtor = globalThis.SpeechRecognition ?? globalThis.webkitSpeechRecognition ?? null,
  onMicStateChange
} = {}) {
  let recognition = null;
  let active = false;

  return {
    kind: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH,
    isSupported: Boolean(RecognitionCtor),
    isOfflineCapable: false,
    usesVendorService: true,
    isActive: () => active,

    start({ lang = "en-IN", onFinalTranscript, onInterimTranscript, onError, onEnd } = {}) {
      if (!RecognitionCtor) {
        onError?.({ code: "unsupported", message: "Speech recognition is not supported in this browser." });
        return false;
      }
      if (active) return false;
      try {
        recognition = new RecognitionCtor();
        recognition.lang = lang;
        recognition.continuous = false;
        recognition.interimResults = true;
        recognition.maxAlternatives = 1;
        recognition.onstart = () => {
          active = true;
          onMicStateChange?.({ active: true, provider: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH });
        };
        recognition.onresult = event => {
          let finalText = "";
          let interimText = "";
          for (let i = event.resultIndex || 0; i < event.results.length; i += 1) {
            const seg = event.results[i]?.[0]?.transcript ?? "";
            if (event.results[i]?.isFinal) finalText += seg;
            else interimText += seg;
          }
          if (interimText.trim()) onInterimTranscript?.(interimText.trim());
          if (finalText.trim()) onFinalTranscript?.(finalText.trim());
        };
        recognition.onerror = ev => {
          onError?.({ code: ev?.error || "recognition_error", message: ev?.message || "Speech recognition error." });
        };
        recognition.onend = () => {
          active = false;
          recognition = null;
          onMicStateChange?.({ active: false, provider: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH });
          onEnd?.();
        };
        recognition.start();
        return true;
      } catch (err) {
        active = false;
        recognition = null;
        onError?.({ code: err?.name || "start_failed", message: err?.message || "Could not start microphone." });
        return false;
      }
    },

    stop() {
      if (!recognition) return;
      try {
        recognition.stop();
      } catch {
        // Ignore stop errors on already-ending recognition.
      }
    },

    abort() {
      if (!recognition) return;
      try {
        recognition.abort();
      } catch {
        // Ignore abort errors.
      } finally {
        active = false;
        recognition = null;
        onMicStateChange?.({ active: false, provider: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH });
      }
    }
  };
}

export function createAdapterSpeechInputProvider({
  kind = SPEECH_PROVIDER_KINDS.LOCAL_WHISPER,
  isOfflineCapable = true,
  startImpl,
  stopImpl
} = {}) {
  let active = false;
  return {
    kind,
    isSupported: typeof startImpl === "function",
    isOfflineCapable,
    usesVendorService: !isOfflineCapable,
    isActive: () => active,
    start(options = {}) {
      if (typeof startImpl !== "function") return false;
      active = true;
      return startImpl({
        ...options,
        onEnd: () => {
          active = false;
          options.onEnd?.();
        }
      });
    },
    stop() {
      active = false;
      stopImpl?.();
    },
    abort() {
      active = false;
      stopImpl?.({ abort: true });
    }
  };
}

/**
 * Phase L28: Pluggable Local Whisper STT provider contract.
 * Probes `/api/v1/agent/stt/status` honestly — never claims offline support when no local
 * Whisper runtime is installed on the host.
 */
export function createLocalWhisperSpeechInputProvider({
  backendUrl = "http://127.0.0.1:8000",
  fetchImpl = globalThis.fetch
} = {}) {
  let available = false;
  let providerName = null;

  return {
    kind: SPEECH_PROVIDER_KINDS.LOCAL_WHISPER,
    isOfflineCapable: () => available,
    usesVendorService: () => !available,
    providerName: () => providerName,

    async probe() {
      if (typeof fetchImpl !== "function") {
        available = false;
        return { available: false, is_offline_capable: false, fallback: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH };
      }
      try {
        const res = await fetchImpl(`${String(backendUrl).replace(/\/$/, "")}/api/v1/companion/stt/status`, {
          method: "GET",
          credentials: "omit",
          cache: "no-store"
        });
        if (!res.ok) {
          available = false;
          return { available: false, is_offline_capable: false, fallback: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH };
        }
        const body = await res.json();
        available = Boolean(body?.available && body?.is_offline_capable);
        providerName = body?.provider ?? null;
        return body;
      } catch {
        available = false;
        return { available: false, is_offline_capable: false, fallback: SPEECH_PROVIDER_KINDS.BROWSER_WEB_SPEECH };
      }
    }
  };
}
