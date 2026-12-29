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
  { action: "mode_awareness", pattern: /^(?:awareness mode|live awareness|describe surroundings automatically|जागरूकता मोड|விழிப்புணர்வு பயன்முறை)$/i },
  { action: "check_framing", pattern: /^(?:check framing|camera guidance|check camera|how is my camera|is it in frame|फ्रेम जाँचो|फ्रेम चेक करो|कैमरा सही है|கேமரா நிலை|படம் சரியாக உள்ளதா)$/i },
  { action: "retake", pattern: /^(?:retake|retake photo|take another photo|new photo|नया फोटो लो|दोबारा फोटो लो|phir se photo lo|மறுபடம் எடு|புதிய படம் எடு)$/i },
  { action: "try_again", pattern: /^(?:try again|check again|ask again|एक बार फिर कोशिश करो|फिर से जाँचो|phir se check karo|மீண்டும் முயற்சி செய்|மறுபடியும் பார்)$/i },
  { action: "help", pattern: /^(?:help|what can you do|voice help|commands|मदद|क्या कर सकते हो|madad|உதவி|என்ன செய்யலாம்)$/i },
  { action: "clear_watch", pattern: /^(?:stop watching|clear watch|cancel watch|देखना बंद करो|பார்ப்பதை நிறுத்து)$/i }
];

const WATCH_OBJECT_PATTERN = /^(?:watch for|look out for|alert me when you see|alert me for)\s+(?:a\s+|an\s+|the\s+|my\s+)?([a-zA-Z0-9\s-]{2,35})$/i;

const LEADING_WAKE_STRIP_RE = /^(?:(?:hey|hi|hello|ok|okay)\s+vision(?:\s+assistant)?|vision\s+assistant|vision|हे\s*वि(?:ज\u093c?|ज़)न|ஹே\s*விஷன்|ஏய்\s*விஷன்)(?:[\s,.:;!?-]+|$)/iu;

export function parseDirectVoiceControl(transcript) {
  let cleaned = String(transcript ?? "")
    .normalize("NFKC")
    .trim()
    .replace(/[.!?।]+$/g, "")
    .replace(/\s+/g, " ");
  if (!cleaned) return null;
  const wakeMatch = LEADING_WAKE_STRIP_RE.exec(cleaned);
  if (wakeMatch) {
    cleaned = cleaned.slice(wakeMatch[0].length).replace(/^[\s,.:;!?-]+/, "").trim();
  }
  if (!cleaned) return null;
  for (const { action, pattern } of VOICE_CONTROL_PATTERNS) {
    if (pattern.test(cleaned)) {
      return { action, transcript: cleaned };
    }
  }
  const watchMatch = WATCH_OBJECT_PATTERN.exec(cleaned);
  if (watchMatch) {
    return { action: "watch_object", target: watchMatch[1].trim().toLowerCase(), transcript: cleaned };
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
 * Encode mono Float32 PCM samples [-1, 1] into a standard 16-bit PCM WAV Blob
 * accepted by POST /api/v1/companion/stt/transcribe.
 */
export function encodePcm16Wav(samples, sampleRate = 16000) {
  const data = samples instanceof Float32Array ? samples : new Float32Array(samples ?? []);
  const dataBytes = data.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);
  let offset = 44;
  for (let i = 0; i < data.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/**
 * Bounded browser microphone WAV recorder for local Whisper STT fallback
 * when Web Speech API is unavailable or offline.
 */
export async function recordBoundedWavClip({
  durationMs = 5000,
  targetSampleRate = 16000,
  navigatorObj = globalThis.navigator,
  AudioContextCtor = globalThis.AudioContext ?? globalThis.webkitAudioContext ?? null,
  signal
} = {}) {
  if (!navigatorObj?.mediaDevices?.getUserMedia || !AudioContextCtor) {
    throw new Error("Microphone audio capture is unavailable in this browser.");
  }
  if (signal?.aborted) throw new Error("Recording cancelled.");
  const stream = await navigatorObj.mediaDevices.getUserMedia({ audio: true, video: false });
  const ctx = new AudioContextCtor();
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  let total = 0;
  processor.onaudioprocess = event => {
    const ch = event.inputBuffer.getChannelData(0);
    const copy = new Float32Array(ch.length);
    copy.set(ch);
    chunks.push(copy);
    total += copy.length;
  };
  source.connect(processor);
  processor.connect(ctx.destination);

  try {
    await new Promise(resolve => {
      const timer = setTimeout(resolve, Math.max(500, Math.min(durationMs, 15000)));
      signal?.addEventListener("abort", () => {
        clearTimeout(timer);
        resolve();
      }, { once: true });
    });
  } finally {
    processor.disconnect();
    source.disconnect();
    for (const track of stream.getTracks()) {
      try { track.stop(); } catch { /* ignore */ }
    }
    try { await ctx.close(); } catch { /* ignore */ }
  }
  const merged = new Float32Array(total);
  let pos = 0;
  for (const chunk of chunks) {
    merged.set(chunk, pos);
    pos += chunk.length;
  }
  // Simple downsample to targetSampleRate when ctx.sampleRate differs.
  const srcRate = ctx.sampleRate || targetSampleRate;
  if (srcRate === targetSampleRate || merged.length === 0) {
    return encodePcm16Wav(merged, srcRate);
  }
  const ratio = srcRate / targetSampleRate;
  const outLen = Math.max(1, Math.floor(merged.length / ratio));
  const resampled = new Float32Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    resampled[i] = merged[Math.min(merged.length - 1, Math.floor(i * ratio))];
  }
  return encodePcm16Wav(resampled, targetSampleRate);
}

/**
 * Phase L28: Pluggable Local Whisper STT provider contract.
 * Probes `/api/v1/companion/stt/status` honestly — never claims offline support when no local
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
