/**
 * Optional foreground-only "Hey Vision" wake-word prototype (Phase K18).
 *
 * Strictly opt-in and strictly foreground-only (requires active tab visibility
 * and browser SpeechRecognition support). Never runs in the background or when
 * the phone screen is locked; iOS Siri Shortcuts / Action Button / Back Tap
 * remain the sanctioned system-level activation path.
 */

const WAKE_PATTERNS = [
  /\b(?:hey|hi|hello|ok|okay)\s+vision(?:\s+assistant)?\b/i,
  /हे\s*वि(?:ज\u093c?|ज़)न/u,
  /ஹே\s*விஷன்/u,
  /ஏய்\s*விஷன்/u
];

const LEADING_WAKE_RE = /^(?:(?:hey|hi|hello|ok|okay)\s+vision(?:\s+assistant)?|vision\s+assistant|vision|हे\s*वि(?:ज\u093c?|ज़)न|ஹே\s*விஷன்|ஏய்\s*விஷன்)(?:[\s,.:;!?-]+|$)/iu;

export function stripWakePhrase(transcript) {
  if (typeof transcript !== "string") return { stripped: "", hadWakePhrase: false };
  const cleaned = transcript.normalize("NFKC").trim();
  if (!cleaned) return { stripped: "", hadWakePhrase: false };
  const match = LEADING_WAKE_RE.exec(cleaned);
  if (!match) return { stripped: cleaned, hadWakePhrase: false };
  const stripped = cleaned.slice(match[0].length).replace(/^[\s,.:;!?-]+/, "").trim();
  return { stripped, hadWakePhrase: true };
}

export function matchesWakePhrase(transcript) {
  if (typeof transcript !== "string") return { matched: false, remainder: "" };
  const cleaned = transcript.normalize("NFKC").trim();
  for (const pattern of WAKE_PATTERNS) {
    const match = pattern.exec(cleaned);
    if (match) {
      const remainder = cleaned.slice(match.index + match[0].length).replace(/^[\s,.:;!?-]+/, "").trim();
      return { matched: true, remainder };
    }
  }
  return { matched: false, remainder: "" };
}

export function createForegroundWakeWord({
  Recognition = globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition,
  canListen = () => true,
  getLocale = () => "en-IN",
  onWake,
  onStatus,
  now = () => Date.now(),
  cooldownMs = 5000
} = {}) {
  let enabled = false;
  let activeRec = null;
  let lastTriggerAt = -Infinity;
  let consecutiveErrors = 0;
  let restartTimer = null;

  function stopInstance() {
    clearTimeout(restartTimer);
    restartTimer = null;
    const rec = activeRec;
    activeRec = null;
    if (rec) {
      try { rec.abort(); } catch { /* ignore */ }
    }
  }

  function scheduleRestart(delayMs = 900) {
    if (!enabled) return;
    clearTimeout(restartTimer);
    restartTimer = setTimeout(() => {
      restartTimer = null;
      if (enabled && canListen() && !activeRec) startInstance();
    }, delayMs);
  }

  function startInstance() {
    if (!enabled || !Recognition || activeRec || !canListen()) return false;
    if (globalThis.document?.hidden) return false;
    try {
      const rec = new Recognition();
      activeRec = rec;
      rec.lang = getLocale();
      rec.continuous = false;
      rec.interimResults = false;

      rec.onresult = event => {
        const result = event.results?.[event.resultIndex];
        const transcript = result?.[0]?.transcript ?? "";
        const { matched, remainder } = matchesWakePhrase(transcript);
        if (matched && (now() - lastTriggerAt) >= cooldownMs) {
          lastTriggerAt = now();
          consecutiveErrors = 0;
          stopInstance();
          onWake?.({ transcript, remainder });
        }
      };

      rec.onerror = event => {
        const code = event?.error ?? "unknown";
        if (["not-allowed", "service-not-allowed", "audio-capture"].includes(code)) {
          enabled = false;
          stopInstance();
          onStatus?.("permission_blocked");
          return;
        }
        consecutiveErrors += 1;
        if (consecutiveErrors >= 4) {
          enabled = false;
          stopInstance();
          onStatus?.("paused_errors");
        }
      };

      rec.onend = () => {
        if (activeRec === rec) activeRec = null;
        if (enabled) scheduleRestart(consecutiveErrors ? 2000 : 800);
      };

      rec.start();
      onStatus?.("listening_foreground");
      return true;
    } catch {
      activeRec = null;
      onStatus?.("unavailable");
      return false;
    }
  }

  return {
    supported: Boolean(Recognition),
    setEnabled(next) {
      enabled = Boolean(next) && Boolean(Recognition);
      consecutiveErrors = 0;
      if (enabled) startInstance();
      else {
        stopInstance();
        onStatus?.("off");
      }
      return enabled;
    },
    pause() {
      stopInstance();
    },
    resume() {
      if (enabled) scheduleRestart(600);
    },
    isEnabled: () => enabled
  };
}
