const tones = {
  listening: [660], stopped: [440], recognized: [550, 740], ready: [520, 680],
  captured: [740, 920], processing: [460, 540], success: [590, 780], error: [340, 250]
};
const vibrations = { ready: [30], recognized: [25], captured: [30, 35, 65], success: [45], error: [80, 55, 80] };

export function createFeedback(getPreferences) {
  const AudioEngine = window.AudioContext || window.webkitAudioContext;
  const canVibrate = typeof navigator.vibrate === "function";
  document.querySelector("#feedback-support").textContent = [
    "Image quality estimates are approximate.",
    AudioEngine ? "" : "Audio cues are unavailable on this browser.",
    canVibrate ? "" : "Vibration is unavailable on this device."
  ].filter(Boolean).join(" ");
  let context;
  let active = [];
  let endsAt = 0;
  let lastVibrationAt = -Infinity;

  function unlock() {
    if (!getPreferences().audio || !AudioEngine) return;
    try {
      context ??= new AudioEngine();
      if (context.state === "suspended") context.resume().catch(() => {});
    } catch {
      // The visual and accessible statuses remain available.
    }
  }

  function cancel() {
    for (const sound of active) {
      try { sound.stop(); } catch { /* The sound already ended. */ }
    }
    active = [];
    endsAt = 0;
  }

  function cue(type, quiet) {
    const preferences = getPreferences();
    const now = Date.now();
    if (preferences.haptics && canVibrate && vibrations[type] && now - lastVibrationAt >= 120) {
      navigator.vibrate(vibrations[type]);
      lastVibrationAt = now;
    }
    if (!preferences.audio || !quiet || context?.state !== "running" || !tones[type]) return;
    const start = Math.max(context.currentTime, endsAt);
    if (start - context.currentTime > .18) return;
    for (const [index, frequency] of tones[type].entries()) {
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      const begin = start + index * .085;
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(.045, begin);
      gain.gain.exponentialRampToValueAtTime(.001, begin + .07);
      oscillator.connect(gain);
      gain.connect(context.destination);
      active.push(oscillator);
      oscillator.onended = () => {
        active = active.filter(sound => sound !== oscillator);
        oscillator.disconnect();
        gain.disconnect();
      };
      oscillator.start(begin);
      oscillator.stop(begin + .075);
    }
    endsAt = start + tones[type].length * .085;
  }

  return {
    unlock, cue, cancel,
    wait: () => context ? Math.max(0, Math.ceil((endsAt - context.currentTime) * 1000)) : 0,
    suspend() {
      cancel();
      if (canVibrate && getPreferences().haptics) navigator.vibrate(0);
      if (context?.state === "running") context.suspend().catch(() => {});
    }
  };
}

// Sampled scene estimates. They do not classify objects or assess safe navigation.
export function estimateImageQuality({ data, width, height }) {
  if (width < 3 || height < 3 || data.length < width * height * 4) return "invalid";
  const luminance = new Float32Array(width * height);
  let sum = 0;
  for (let i = 0; i < luminance.length; i++) {
    const offset = i * 4;
    luminance[i] = .2126 * data[offset] + .7152 * data[offset + 1] + .0722 * data[offset + 2];
    sum += luminance[i];
  }
  const mean = sum / luminance.length;
  if (mean < 45) return "dark";
  if (mean > 225) return "bright";
  let edge = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      edge += Math.abs(4 * luminance[i] - luminance[i-1] - luminance[i+1] - luminance[i-width] - luminance[i+width]);
    }
  }
  return edge / ((width - 2) * (height - 2)) < 5 ? "blur" : "clear";
}

const qualityMessages = {
  dark: ["The image may be too dark. Try adding light and retaking it.", "फोटो में रोशनी कम हो सकती है। रोशनी बढ़ाकर फिर से फोटो लें।", "Photo dark ho sakti hai. Roshni badha kar dobara photo lein."],
  bright: ["The image may be too bright. Reduce glare and try again.", "फोटो में रोशनी ज़्यादा हो सकती है। चमक कम करके फिर कोशिश करें।", "Photo zyada bright ho sakti hai. Glare kam karke dobara try karein."],
  blur: ["The image may be blurry or low-detail. Hold the camera steady and try again.", "फोटो धुंधली हो सकती है। कैमरा स्थिर रखकर फिर कोशिश करें।", "Photo blurry ho sakti hai. Camera steady rakh kar dobara try karein."],
  invalid: ["No usable image sample was available.", "जाँच के लिए फोटो का नमूना उपलब्ध नहीं था।", "Check ke liye photo sample available nahi tha."]
};

export function imageQualityMessage(estimate, mode) {
  const index = mode === "hi-IN" ? 1 : mode === "hinglish" ? 2 : 0;
  return qualityMessages[estimate]?.[index] ?? "";
}
