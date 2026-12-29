/**
 * Unified accessible speech output service (Phase R6).
 *
 * Guarantees spoken feedback by default in Voice First mode (subject to explicit
 * mute/stop), handles asynchronous browser voice loading, prioritizes direct
 * user answers over ambient Live Vision updates, prevents microphone self-echo,
 * suppresses duplicate announcements, and recovers cleanly from browser synthesis
 * timeouts or errors.
 */

const LOCALES = { en: "en-IN", hi: "hi-IN", ta: "ta-IN", hinglish: "en-IN" };

const DIAGNOSTIC_COPY = {
  en: "VisionAssistant audio is ready.",
  hi: "विज़न असिस्टेंट की आवाज़ तैयार है।",
  ta: "விஷன் அசிஸ்டன்ட் ஒலி தயாராக உள்ளது."
};

export function normalizeSpeechLocale(value) {
  if (!value || typeof value !== "string") return "en-IN";
  const key = value.trim().toLowerCase();
  if (LOCALES[key]) return LOCALES[key];
  if (key.startsWith("hi")) return "hi-IN";
  if (key.startsWith("ta")) return "ta-IN";
  if (key === "en-us") return "en-US";
  return "en-IN";
}

export function createSpeechService({
  synthesis = globalThis.speechSynthesis,
  Utterance = globalThis.SpeechSynthesisUtterance,
  now = () => Date.now(),
  getRate = () => 1,
  getVolume = () => 1,
  getPreferredVoiceName = () => "",
  dedupeWindowMs = 4500,
  startWatchdogMs = 0,
  onBeforeSpeak,
  onAfterSpeak,
  onStatusChange,
  onAudioBlocked
} = {}) {
  let muted = false;
  let speaking = false;
  let unlocked = false;
  let activeJob = null; // { id, priority, text, lang, segments, timer, startTimer, resolve }
  let jobCounter = 0;
  let lastSpoken = null; // { key, at, text, lang, segments }
  let voices = [];

  function unlock() {
    if (!synthesis || !Utterance || muted) return false;
    try {
      if (synthesis.paused && typeof synthesis.resume === "function") {
        synthesis.resume();
      }
      if (!unlocked && !speaking && !synthesis.speaking) {
        const prime = new Utterance(" ");
        prime.volume = 0;
        prime.rate = 10;
        synthesis.speak(prime);
        unlocked = true;
      }
      return true;
    } catch {
      return false;
    }
  }

  function refreshVoices() {
    try {
      const list = synthesis?.getVoices?.();
      if (Array.isArray(list)) voices = list;
    } catch {
      voices = [];
    }
    return voices;
  }

  refreshVoices();
  synthesis?.addEventListener?.("voiceschanged", refreshVoices);

  function selectVoice(locale) {
    const list = refreshVoices();
    if (!list.length) return null;
    const target = normalizeSpeechLocale(locale).toLowerCase();
    const base = target.split("-")[0];
    const preferred = String(getPreferredVoiceName?.() ?? "").trim();
    if (preferred) {
      const exactPreferred = list.find(v => v.name === preferred && String(v.lang).toLowerCase().startsWith(base));
      if (exactPreferred) return exactPreferred;
    }
    return (
      list.find(v => String(v.lang).toLowerCase() === target) ??
      list.find(v => String(v.lang).toLowerCase().startsWith(`${base}-`) || String(v.lang).toLowerCase() === base) ??
      null
    );
  }

  function normalizeSegments(input, fallbackLocale) {
    if (Array.isArray(input) && input.length) {
      const chunks = [];
      for (const seg of input) {
        const text = typeof seg?.text === "string" ? seg.text.trim() : "";
        if (!text) continue;
        const lang = seg.lang ? normalizeSpeechLocale(seg.lang) : normalizeSpeechLocale(fallbackLocale);
        if (text.length > 260) {
          const split = text.match(/.{1,260}(?:\s+|$)|\S+\s*/gsu) ?? [text];
          for (const part of split) {
            if (part.trim()) chunks.push({ text: part.trim(), lang, kind: seg.kind ?? "guidance" });
          }
        } else {
          chunks.push({ text, lang, kind: seg.kind ?? "guidance" });
        }
      }
      return chunks;
    }
    const text = typeof input === "string" ? input.trim() : "";
    if (!text) return [];
    return [{ text, lang: normalizeSpeechLocale(fallbackLocale), kind: "guidance" }];
  }

  function finishJob(job, reason) {
    if (activeJob !== job) return;
    clearTimeout(job.timer);
    clearTimeout(job.startTimer);
    activeJob = null;
    speaking = false;
    onStatusChange?.(reason === "end" ? "idle" : reason);
    try {
      onAfterSpeak?.(reason);
    } catch {
      // Never block resolution on observer error.
    }
    job.resolve({ spoken: reason === "end", reason });
  }

  function cancel(reason = "cancelled") {
    const job = activeJob;
    if (job) {
      clearTimeout(job.timer);
      clearTimeout(job.startTimer);
      activeJob = null;
    }
    speaking = false;
    try {
      synthesis?.cancel?.();
    } catch {
      // Ignore synthesis cancel errors.
    }
    if (job) {
      onStatusChange?.(reason);
      try {
        onAfterSpeak?.(reason);
      } catch {
        // Ignore observer errors.
      }
      job.resolve({ spoken: false, reason });
    }
  }

  /**
   * Speak text or typed speech_segments.
   * Returns a Promise resolving to { spoken: boolean, reason: string }.
   */
  function speak(content, {
    lang = "en-IN",
    priority = "high", // "high" | "ambient"
    allowRepeat = false,
    remember = true
  } = {}) {
    const locale = normalizeSpeechLocale(lang);
    const segments = normalizeSegments(content, locale);
    const joinedText = segments.map(s => s.text).join(" ").trim();
    if (!joinedText) return Promise.resolve({ spoken: false, reason: "empty" });

    const key = `${locale}:${joinedText}`;
    if (!allowRepeat && lastSpoken && lastSpoken.key === key && lastSpoken.spokenAt && (now() - lastSpoken.spokenAt) < dedupeWindowMs) {
      return Promise.resolve({ spoken: false, reason: "duplicate" });
    }

    if (remember) {
      lastSpoken = {
        key,
        at: now(),
        spokenAt: lastSpoken?.key === key ? lastSpoken.spokenAt : null,
        text: joinedText,
        lang: locale,
        segments
      };
    }

    if (muted) {
      onStatusChange?.("muted");
      return Promise.resolve({ spoken: false, reason: "muted" });
    }

    if (!synthesis || !Utterance) {
      onStatusChange?.("unavailable");
      return Promise.resolve({ spoken: false, reason: "unavailable" });
    }

    // Ambient updates never interrupt high-priority answers.
    if (priority === "ambient" && activeJob && activeJob.priority === "high") {
      return Promise.resolve({ spoken: false, reason: "preempted" });
    }

    if (activeJob) cancel("interrupted");

    // Stop microphone before speaking to prevent self-recognition echo.
    try {
      onBeforeSpeak?.();
    } catch {
      // Continue speaking even if hook throws.
    }

    const jobId = ++jobCounter;
    return new Promise(resolve => {
      const job = { id: jobId, priority, text: joinedText, lang: locale, segments, timer: null, startTimer: null, resolve };
      activeJob = job;
      speaking = true;
      onStatusChange?.("speaking");
      if (lastSpoken && lastSpoken.key === key) {
        lastSpoken.spokenAt = now();
      }

      const playIndex = index => {
        if (activeJob !== job) return;
        if (index >= segments.length) {
          finishJob(job, "end");
          return;
        }
        const seg = segments[index];
        let utter;
        try {
          utter = new Utterance(seg.text);
        } catch {
          finishJob(job, "error");
          return;
        }
        utter.lang = seg.lang;
        const rate = Number(getRate());
        utter.rate = Number.isFinite(rate) && rate >= 0.5 && rate <= 2 ? rate : 1;
        const vol = Number(getVolume());
        utter.volume = Number.isFinite(vol) && vol >= 0.1 && vol <= 1 ? vol : 1;
        const matched = selectVoice(seg.lang);
        if (matched) utter.voice = matched;

        clearTimeout(job.timer);
        clearTimeout(job.startTimer);
        let started = false;
        const timeoutMs = Math.max(12_000, seg.text.length * 140);
        job.timer = setTimeout(() => {
          if (activeJob !== job) return;
          try { synthesis?.cancel?.(); } catch { /* ignore */ }
          finishJob(job, "timeout");
        }, timeoutMs);

        if (startWatchdogMs > 0) {
          job.startTimer = setTimeout(() => {
            if (activeJob !== job || started) return;
            try { synthesis?.cancel?.(); } catch { /* ignore */ }
            onAudioBlocked?.({ text: joinedText, lang: locale, segments });
            finishJob(job, "blocked");
          }, startWatchdogMs);
        }

        utter.onstart = () => {
          started = true;
          unlocked = true;
          clearTimeout(job.startTimer);
        };
        utter.onend = () => {
          if (activeJob !== job) return;
          clearTimeout(job.timer);
          clearTimeout(job.startTimer);
          playIndex(index + 1);
        };
        utter.onerror = () => {
          if (activeJob !== job) return;
          clearTimeout(job.timer);
          clearTimeout(job.startTimer);
          onAudioBlocked?.({ text: joinedText, lang: locale, segments });
          finishJob(job, "error");
        };

        try {
          if (synthesis.paused && typeof synthesis.resume === "function") {
            synthesis.resume();
          }
          synthesis.speak(utter);
        } catch {
          onAudioBlocked?.({ text: joinedText, lang: locale, segments });
          finishJob(job, "error");
        }
      };

      playIndex(0);
    });
  }

  function repeatLast() {
    if (!lastSpoken) return Promise.resolve({ spoken: false, reason: "no_last_response" });
    return speak(lastSpoken.segments, {
      lang: lastSpoken.lang,
      priority: "high",
      allowRepeat: true,
      remember: false
    });
  }

  async function runStartupDiagnostic(language = "en") {
    const langKey = language.startsWith("hi") ? "hi" : language.startsWith("ta") ? "ta" : "en";
    const locale = LOCALES[langKey] ?? "en-IN";
    const list = refreshVoices();
    const matched = selectVoice(locale);
    const result = await speak(DIAGNOSTIC_COPY[langKey], {
      lang: locale,
      priority: "high",
      allowRepeat: true,
      remember: false
    });
    return {
      ...result,
      locale,
      voiceCount: list.length,
      voiceName: matched?.name ?? null
    };
  }

  return {
    speak,
    unlock,
    cancel,
    repeatLast,
    runStartupDiagnostic,
    isSpeaking: () => speaking,
    isMuted: () => muted,
    setMuted(nextMuted) {
      muted = Boolean(nextMuted);
      if (muted) cancel("muted");
      onStatusChange?.(muted ? "muted" : "idle");
      return muted;
    },
    listVoices: () => refreshVoices().map(v => ({ name: v.name, lang: v.lang })),
    getLastSpoken: () => (lastSpoken ? { text: lastSpoken.text, lang: lastSpoken.lang } : null),
    getVoiceSummary: (locale = "en-IN") => {
      const list = refreshVoices();
      const matched = selectVoice(locale);
      return { available: Boolean(synthesis && Utterance), voiceCount: list.length, matchedVoice: matched?.name ?? null };
    }
  };
}
