/**
 * Quality-aware automatic camera frame capture (Phase R5).
 *
 * Evaluates frame brightness, sharpness (Laplacian variance), and inter-frame
 * stability before encoding a JPEG frame for analysis. Provides localized
 * audible guidance and bounded retries without inventing unverified framing
 * or distance claims.
 */

export const AUTO_CAPTURE_DEFAULTS = {
  sampleWidth: 64,
  sampleHeight: 48,
  minBrightness: 42,
  maxBrightness: 235,
  minSharpness: 20,
  maxMotionDelta: 14,
  maxAttempts: 6,
  pollIntervalMs: 320,
  jpegQuality: 0.88
};

const GUIDANCE_COPY = {
  en: {
    too_dark: "The image is too dark. Please move towards better lighting.",
    too_bright: "The image is too bright. Please adjust the angle away from direct glare.",
    blurry: "The image looks blurry. Please hold your phone steady.",
    unstable: "Please hold your phone steady.",
    not_ready: "Waiting for the camera preview.",
    captured: "Image captured. Analyzing."
  },
  hi: {
    too_dark: "तस्वीर बहुत अंधेरी है। कृपया बेहतर रोशनी की ओर जाएँ।",
    too_bright: "तस्वीर बहुत अधिक चमकदार है। कृपया कैमरा थोड़ा घुमाएँ।",
    blurry: "तस्वीर धुंधली लग रही है। कृपया फ़ोन स्थिर रखें।",
    unstable: "कृपया फ़ोन को स्थिर रखें।",
    not_ready: "कैमरा तैयार होने की प्रतीक्षा है।",
    captured: "तस्वीर ले ली गई है। विश्लेषण हो रहा है।"
  },
  ta: {
    too_dark: "படம் மிகவும் இருட்டாக உள்ளது. நல்ல வெளிச்சத்திற்குச் செல்லவும்.",
    too_bright: "படம் அதிக வெளிச்சமாக உள்ளது. கோணத்தைச் சற்று மாற்றவும்.",
    blurry: "படம் மங்கலாக உள்ளது. தயவுசெய்து தொலைபேசியை அசையாமல் பிடிக்கவும்.",
    unstable: "தயவுசெய்து தொலைபேசியை அசையாமல் பிடிக்கவும்.",
    not_ready: "கேமரா தயாராகும் வரை காத்திருக்கிறோம்.",
    captured: "படம் எடுக்கப்பட்டது. பகுப்பாய்வு செய்கிறேன்."
  }
};

export function guidanceText(code, language = "en") {
  const lang = language.startsWith("hi") ? "hi" : language.startsWith("ta") ? "ta" : "en";
  return GUIDANCE_COPY[lang]?.[code] ?? GUIDANCE_COPY.en[code] ?? "";
}

/**
 * Compute lightweight grayscale metrics (mean brightness, Laplacian variance,
 * and grayscale buffer for motion stability / duplicate-frame comparison).
 */
export function evaluateFramePixels(imageData) {
  const { data, width, height } = imageData;
  const count = width * height;
  const gray = new Float32Array(count);
  let sum = 0;
  for (let i = 0, p = 0; i < count; i++, p += 4) {
    const luma = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    gray[i] = luma;
    sum += luma;
  }
  const brightness = count ? sum / count : 0;

  let lapSum = 0;
  let lapSqSum = 0;
  let interior = 0;
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - width] + gray[idx + width];
      lapSum += lap;
      lapSqSum += lap * lap;
      interior++;
    }
  }
  const lapMean = interior ? lapSum / interior : 0;
  const sharpness = interior ? Math.max(0, lapSqSum / interior - lapMean * lapMean) : 0;
  return { brightness, sharpness, gray };
}

export function computeFrameDelta(prevGray, nextGray) {
  if (!prevGray || !nextGray || prevGray.length !== nextGray.length) return Infinity;
  let total = 0;
  for (let i = 0; i < prevGray.length; i++) {
    total += Math.abs(prevGray[i] - nextGray[i]);
  }
  return prevGray.length ? total / prevGray.length : Infinity;
}

export function classifyFrameQuality({ brightness, sharpness, motionDelta = 0 }, config = AUTO_CAPTURE_DEFAULTS) {
  if (brightness < config.minBrightness) return { ok: false, issue: "too_dark" };
  if (brightness > config.maxBrightness) return { ok: false, issue: "too_bright" };
  if (Number.isFinite(motionDelta) && motionDelta > config.maxMotionDelta) return { ok: false, issue: "unstable" };
  if (sharpness < config.minSharpness) return { ok: false, issue: "blurry" };
  return { ok: true, issue: null };
}

function defaultSampleFrame(video, width, height) {
  if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

function defaultEncodeFrame(video, quality) {
  if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    return Promise.reject(new Error("Camera frame is not ready."));
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) return Promise.reject(new Error("Canvas unavailable."));
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => {
      if (blob && blob.size > 0) resolve(blob);
      else reject(new Error("Failed to encode JPEG frame."));
    }, "image/jpeg", quality);
  });
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Auto-capture cancelled.", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Auto-capture cancelled.", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Automatically capture a quality-verified JPEG frame from the live camera
 * with bounded retries and localized audible guidance.
 */
export async function autoCaptureFrame({
  video,
  language = "en",
  signal,
  onGuidance,
  sampleFrame = defaultSampleFrame,
  encodeFrame = defaultEncodeFrame,
  delay = sleep,
  config = AUTO_CAPTURE_DEFAULTS
} = {}) {
  const settings = { ...AUTO_CAPTURE_DEFAULTS, ...config };
  let prevGray = null;
  let lastGuidance = null;
  let bestIssue = null;
  let lastMetrics = null;

  for (let attempt = 1; attempt <= settings.maxAttempts; attempt++) {
    if (signal?.aborted) throw new DOMException("Auto-capture cancelled.", "AbortError");

    const imageData = sampleFrame(video, settings.sampleWidth, settings.sampleHeight);
    if (!imageData) {
      bestIssue = "not_ready";
      if (lastGuidance !== "not_ready") {
        lastGuidance = "not_ready";
        onGuidance?.({ issue: "not_ready", message: guidanceText("not_ready", language), attempt });
      }
      if (attempt < settings.maxAttempts) await delay(settings.pollIntervalMs, signal);
      continue;
    }

    const metrics = evaluateFramePixels(imageData);
    const motionDelta = prevGray ? computeFrameDelta(prevGray, metrics.gray) : 0;
    prevGray = metrics.gray;
    lastMetrics = { brightness: metrics.brightness, sharpness: metrics.sharpness, motionDelta };

    // Require at least one consecutive comparison when >1 attempt is allowed so we detect motion.
    const check = classifyFrameQuality(lastMetrics, settings);
    if (check.ok && (attempt >= 2 || settings.maxAttempts === 1)) {
      const blob = await encodeFrame(video, settings.jpegQuality);
      return {
        blob,
        attempts: attempt,
        qualityOk: true,
        issue: null,
        metrics: lastMetrics,
        gray: metrics.gray
      };
    }

    bestIssue = check.issue;
    if (check.issue && check.issue !== lastGuidance) {
      lastGuidance = check.issue;
      onGuidance?.({ issue: check.issue, message: guidanceText(check.issue, language), attempt });
    }
    if (attempt < settings.maxAttempts) {
      await delay(settings.pollIntervalMs, signal);
    }
  }

  // Bounded fallback: if camera is producing frames even under marginal lighting,
  // capture the latest frame and let the backend surface accurate quality warnings.
  if (bestIssue !== "not_ready") {
    const blob = await encodeFrame(video, settings.jpegQuality);
    return {
      blob,
      attempts: settings.maxAttempts,
      qualityOk: false,
      issue: bestIssue,
      metrics: lastMetrics,
      gray: prevGray
    };
  }
  throw new Error("Camera preview did not deliver a usable frame in time.");
}
