"use strict";

const cameraVideo = document.querySelector("#camera-video");
const cameraImage = document.querySelector("#camera-image");
const cameraPlaceholder = document.querySelector("#camera-placeholder");
const cameraState = document.querySelector("#camera-state");
const cameraMessage = document.querySelector("#camera-message");
const cameraControls = {
  start: document.querySelector("#camera-start"),
  stop: document.querySelector("#camera-stop"),
  switch: document.querySelector("#camera-switch"),
  capture: document.querySelector("#camera-capture"),
  retake: document.querySelector("#camera-retake")
};
const cameraUploadButton = document.querySelector("#camera-upload-button");
const cameraUploadInput = document.querySelector("#camera-upload");
const ALLOWED_UPLOAD_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

const preferredCamera = { facingMode: { ideal: "environment" } };
const cameraErrors = {
  NotAllowedError: "Camera permission was denied. Allow camera access in your browser settings, then select Start Camera.",
  NotFoundError: "No camera was found. Connect or enable a camera, then select Start Camera.",
  NotReadableError: "The camera may be in use or unavailable. Close other apps using it, then select Start Camera.",
  OverconstrainedError: "The selected camera is unavailable. Select Start Camera to use the default camera.",
  SecurityError: "Camera access is blocked by browser settings. Allow access, then select Start Camera."
};

let cameraStream = null;
let cameraRequest = null;
let pendingCameraAccess = null;
let capturedImageUrl = null;
let capturedImageBlob = null;
let captureRequest = null;
let cameraPhase = "off";
let cameraOutcome = { code: "off", message: "" };

function hasCameraFrame(video) {
  return video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;
}

// Returns an unmodified-aspect-ratio JPEG Blob for any feature that needs a camera frame.
async function captureImage(video, sampleFrame) {
  if (!hasCameraFrame(video)) {
    throw new Error("No camera frame is available.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas is unavailable.");
  }
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  sampleFrame?.(canvas);
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => {
      if (blob?.type === "image/jpeg") {
        resolve(blob);
      } else {
        reject(new Error("JPEG encoding failed."));
      }
    }, "image/jpeg", 0.9);
  });
}

function updateCameraControls() {
  const live = cameraPhase === "live";
  const reviewing = cameraPhase === "review";
  const available = {
    start: cameraPhase === "off" && !cameraRequest && !pendingCameraAccess,
    stop: cameraPhase !== "off",
    switch: live && !captureRequest,
    capture: live && !captureRequest && hasCameraFrame(cameraVideo),
    retake: reviewing
  };

  for (const [action, button] of Object.entries(cameraControls)) {
    button.setAttribute("aria-disabled", String(!available[action]));
  }
  document.querySelector("#result-retake").setAttribute("aria-disabled", String(!available.retake));
}

function setCameraState(phase, label, message, code = phase) {
  cameraOutcome = { code, message };
  cameraPhase = phase;
  cameraState.textContent = label;
  cameraVideo.hidden = phase !== "live" && phase !== "previewing";
  cameraImage.hidden = phase !== "review";
  cameraPlaceholder.hidden = !cameraVideo.hidden || !cameraImage.hidden;
  if (["off", "stopped", "opening", "previewing", "ready", "captured", "noAlternative"].includes(code)) {
    cameraMessage.removeAttribute("data-error");
  } else {
    cameraMessage.setAttribute("data-error", "");
  }
  if (cameraMessage.textContent !== message) {
    cameraMessage.textContent = message;
    if (phase !== "opening" && phase !== "previewing") {
      document.dispatchEvent(new CustomEvent("visionassistant:camera", { detail: cameraOutcome }));
    } else {
      document.querySelector("#camera-announcement").textContent = message;
    }
  }
  document.dispatchEvent(new CustomEvent("visionassistant:camera-progress", { detail: phase }));
  updateCameraControls();
}

function releaseCameraStream() {
  const stream = cameraStream;
  cameraStream = null;
  cameraVideo.srcObject = null;
  stream?.getTracks().forEach(track => track.stop());
}

function releaseCapturedImage() {
  captureRequest = null;
  const hadImage = Boolean(capturedImageBlob);
  capturedImageBlob = null;
  if (capturedImageUrl) {
    cameraImage.removeAttribute("src");
    URL.revokeObjectURL(capturedImageUrl);
    capturedImageUrl = null;
  }
  if (hadImage) document.dispatchEvent(new CustomEvent("visionassistant:image", { detail: null }));
}

function stopCamera(message = "Camera stopped. Select Start Camera to restart.", code = "stopped") {
  const waitingForPermission = cameraRequest?.openingDevice;
  cameraRequest?.abort();
  releaseCameraStream();
  releaseCapturedImage();
  setCameraState("off", "Camera off", waitingForPermission
    ? "Camera stopped. Dismiss or respond to the browser prompt before starting again."
    : message, code);
}

// The current JPEG remains available for a future feature pipeline until discarded.
function getCapturedCameraImage() {
  return capturedImageBlob;
}

async function withCameraDeadline(operation, signal, duration, timeoutCode) {
  let timer;
  let cancel;
  try {
    return await Promise.race([
      operation,
      new Promise((_, reject) => {
        cancel = () => reject(new DOMException("Camera operation canceled.", "AbortError"));
        if (signal.aborted) {
          cancel();
          return;
        }
        signal.addEventListener("abort", cancel, { once: true });
        timer = setTimeout(() => reject(new DOMException("Camera initialization timed out.", timeoutCode)), duration);
      })
    ]);
  } finally {
    clearTimeout(timer);
    if (cancel) {
      signal.removeEventListener("abort", cancel);
    }
  }
}

async function playCameraPreview(signal, freshFrame) {
  const frameEvents = ["loadeddata", "canplay", "resize", "playing", "timeupdate"];
  const previousTime = cameraVideo.currentTime;
  let checkFrame;
  let frameCallback;
  try {
    const frame = new Promise(resolve => {
      checkFrame = () => {
        if (hasCameraFrame(cameraVideo) && (!freshFrame || cameraVideo.currentTime > previousTime)) {
          resolve();
        }
      };
      if (freshFrame && typeof cameraVideo.requestVideoFrameCallback === "function") {
        frameCallback = cameraVideo.requestVideoFrameCallback(checkFrame);
      }
      for (const event of frameEvents) {
        cameraVideo.addEventListener(event, checkFrame);
      }
    });
    const playback = cameraVideo.play();
    checkFrame();
    await withCameraDeadline(Promise.all([playback, frame]), signal, 10000, "FrameTimeout");
  } finally {
    if (frameCallback !== undefined) {
      cameraVideo.cancelVideoFrameCallback(frameCallback);
    }
    for (const event of frameEvents) {
      cameraVideo.removeEventListener(event, checkFrame);
    }
  }
}

async function requestCameraStream(constraints, request) {
  const access = navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
  pendingCameraAccess = access;
  request.openingDevice = true;
  const stream = access.then(value => {
    if (request.signal.aborted) {
      value.getTracks().forEach(track => track.stop());
      return null;
    }
    return value;
  }).finally(() => {
    pendingCameraAccess = null;
    request.openingDevice = false;
    updateCameraControls();
  });
  return withCameraDeadline(stream, request.signal, 20000, "AccessTimeout");
}

async function startCamera({ switching = false, resuming = false, freshFrame = false, facing, fromVoice = false } = {}) {
  if (cameraRequest || pendingCameraAccess) {
    return;
  }
  if (!window.isSecureContext) {
    setCameraState("off", "Camera unavailable", "Camera access requires HTTPS or localhost. Open the dashboard there and try again.", "insecure");
    return;
  }
  if (typeof navigator.mediaDevices?.getUserMedia !== "function") {
    setCameraState("off", "Camera unavailable", "This browser does not support camera access. Try another browser with camera support.", "unsupported");
    return;
  }

  const request = new AbortController();
  const { signal } = request;
  cameraRequest = request;
  setCameraState(resuming || switching ? "previewing" : "opening", "Camera starting", switching
    ? "Switching cameras."
    : resuming ? "Resuming the live preview." : "Starting the camera. Respond to the browser permission prompt if it appears.");

  try {
    if (!resuming) {
      const constraints = facing ? { facingMode: { exact: facing } }
        : switching ? await getNextCameraConstraints() : preferredCamera;
      if (signal.aborted) {
        return;
      }
      if (!constraints) {
        setCameraState("live", "Camera live", "No other camera is available.", "noAlternative");
        return;
      }
      releaseCameraStream();
      setCameraState("opening", "Camera starting", cameraMessage.textContent);
      const stream = await requestCameraStream(constraints, request);
      if (signal.aborted) {
        stream?.getTracks().forEach(track => track.stop());
        return;
      }
      cameraStream = stream;
      const track = stream.getVideoTracks()[0];
      if (!track || track.readyState === "ended") {
        throw new Error("No live video track.");
      }
      track.addEventListener("ended", () => {
        if (cameraStream === stream) {
          stopCamera("Camera disconnected. Reconnect it, then select Start Camera.", "disconnected");
        }
      }, { once: true });
      cameraVideo.srcObject = stream;
    }

    setCameraState("previewing", "Camera starting", cameraMessage.textContent);
    await playCameraPreview(signal, freshFrame);
    if (!signal.aborted) {
      setCameraState("live", "Camera live", "Live preview ready. Select Capture Image to take a photo.", "ready");
      return true;
    }
  } catch (error) {
    if (!signal.aborted) {
      request.abort();
      releaseCameraStream();
      releaseCapturedImage();
      const messages = {
        FrameTimeout: "The camera did not deliver a usable video frame in time. Select Start Camera to try again.",
        AccessTimeout: "Camera access timed out. Respond to or dismiss the browser prompt, then select Start Camera."
      };
      const manualAccess = fromVoice && ["NotAllowedError", "SecurityError"].includes(error.name);
      setCameraState("off", "Camera unavailable", manualAccess
        ? "Allow camera access, then select Start Camera manually and try your voice command again."
        : messages[error.name] ?? cameraErrors[error.name]
        ?? "The camera could not start. Check that it is connected, then select Start Camera to try again.", error.name);
    }
  } finally {
    cameraRequest = null;
    updateCameraControls();
  }
}

async function getNextCameraConstraints() {
  const settings = cameraStream.getVideoTracks()[0].getSettings();
  let devices;
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    devices = null;
  }

  const cameras = devices?.filter(device => device.kind === "videoinput");
  if (cameras?.length < 2) {
    return null;
  }
  const identifiable = cameras?.filter(camera => camera.deviceId) ?? [];
  const current = identifiable.findIndex(camera => camera.deviceId === settings.deviceId);
  if (identifiable.length > 1 && current !== -1) {
    const next = identifiable[(current + 1) % identifiable.length];
    return { deviceId: { exact: next.deviceId } };
  }
  if (settings.facingMode === "user" || settings.facingMode === "environment") {
    return { facingMode: { exact: settings.facingMode === "user" ? "environment" : "user" } };
  }
  return null;
}

async function showCapturedImage() {
  const stream = cameraStream;
  let sample;
  const request = captureImage(cameraVideo, getInterfacePreferences().guidance
    ? canvas => {
      try {
        const thumbnail = document.createElement("canvas");
        thumbnail.width = 48;
        thumbnail.height = 36;
        const context = thumbnail.getContext("2d", { willReadFrequently: true });
        context.drawImage(canvas, 0, 0, thumbnail.width, thumbnail.height);
        sample = context.getImageData(0, 0, thumbnail.width, thumbnail.height);
      } catch {
        // Guidance is optional. Capture still succeeds if pixel sampling is unavailable.
      }
    }
    : undefined);
  captureRequest = request;
  updateCameraControls();
  cameraState.textContent = "Capturing image";
  cameraMessage.textContent = "Capturing image.";
  document.querySelector("#camera-announcement").textContent = cameraMessage.textContent;
  document.dispatchEvent(new CustomEvent("visionassistant:camera-progress", { detail: "capturing" }));

  try {
    const blob = await request;
    if (captureRequest !== request || cameraStream !== stream) {
      return;
    }
    const imageUrl = URL.createObjectURL(blob);
    if (capturedImageUrl) {
      URL.revokeObjectURL(capturedImageUrl);
    }
    capturedImageBlob = blob;
    capturedImageUrl = imageUrl;
    cameraImage.src = imageUrl;
    document.dispatchEvent(new CustomEvent("visionassistant:image", { detail: blob }));
    if (sample) document.dispatchEvent(new CustomEvent("visionassistant:quality", { detail: sample }));
    setCameraState("review", "Image captured", "Image captured. Select Retake Image to return to the live preview.", "captured");
    return true;
  } catch {
    if (captureRequest === request) {
      setCameraState(capturedImageBlob ? "review" : "live", "Capture failed", "The image could not be captured. Select Capture Image or Retake Image to try again.", "captureFailed");
    }
  } finally {
    if (captureRequest === request) {
      captureRequest = null;
      updateCameraControls();
    }
  }
}

const cameraActions = {
  start: () => startCamera(),
  stop: () => stopCamera(),
  switch: () => startCamera({ switching: true }),
  capture: showCapturedImage,
  retake: () => {
    releaseCapturedImage();
    if (!cameraStream) {
      setCameraState("off", "Camera off", "Photo cleared. Select Start Camera or Upload Photo to choose a new image.", "off");
      return;
    }
    return startCamera({ resuming: true });
  }
};

function loadUploadedPhoto(file) {
  if (!file) return false;
  if (file.type && !ALLOWED_UPLOAD_TYPES.has(file.type)) {
    setCameraState(capturedImageBlob ? "review" : "off", "Unsupported image",
      "Unsupported file format. Please upload a JPEG, PNG, or WebP photo.", "unsupportedUpload");
    return false;
  }
  if (file.size === 0) {
    setCameraState(capturedImageBlob ? "review" : "off", "Empty image",
      "The selected file is empty. Please choose another photo.", "emptyUpload");
    return false;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    setCameraState(capturedImageBlob ? "review" : "off", "Image too large",
      "The selected photo exceeds the 10 MB limit. Please choose a smaller image.", "oversizedUpload");
    return false;
  }
  cameraRequest?.abort();
  releaseCameraStream();
  const imageUrl = URL.createObjectURL(file);
  if (capturedImageUrl) URL.revokeObjectURL(capturedImageUrl);
  capturedImageBlob = file;
  capturedImageUrl = imageUrl;
  cameraImage.src = imageUrl;
  document.dispatchEvent(new CustomEvent("visionassistant:image", { detail: file }));
  setCameraState("review", "Photo uploaded",
    "Photo uploaded and ready for analysis. Choose a quick action or ask the AI assistant.", "captured");
  return true;
}

if (cameraUploadButton && cameraUploadInput) {
  cameraUploadButton.addEventListener("click", () => cameraUploadInput.click());
  cameraUploadInput.addEventListener("change", () => {
    const file = cameraUploadInput.files?.[0];
    cameraUploadInput.value = "";
    if (file) loadUploadedPhoto(file);
  });
}
async function runCameraControl(action) {
  if (cameraControls[action]?.getAttribute("aria-disabled") !== "false") {
    return false;
  }
  await cameraActions[action]();
  return true;
}

for (const [action, button] of Object.entries(cameraControls)) {
  button.addEventListener("click", () => runCameraControl(action));
}

cameraVideo.addEventListener("loadeddata", updateCameraControls);
cameraVideo.addEventListener("resize", updateCameraControls);
window.addEventListener("pagehide", () => stopCamera());
updateCameraControls();

// Voice workflows share the same camera lifecycle and JPEG capture as the buttons.
async function runVoiceCameraAction(action, signal) {
  if (signal.aborted || cameraRequest || pendingCameraAccess || captureRequest) {
    return { code: "busy", message: "The camera is busy. Wait for the current action to finish and try again." };
  }

  if (action === "stop") {
    stopCamera();
    return cameraOutcome;
  }

  if (action === "front" || action === "back") {
    const facing = action === "front" ? "user" : "environment";
    const currentFacing = cameraStream?.getVideoTracks()[0]?.getSettings().facingMode;
    if (cameraPhase === "live" && currentFacing === facing) {
      return { code: "ready", message: "The requested camera is already ready." };
    }
    releaseCapturedImage();
    await startCamera({ facing, fromVoice: true });
    return cameraOutcome;
  }

  if (action === "switch") {
    if (cameraPhase !== "live") {
      return { code: "unavailable", message: "Start the camera before switching cameras." };
    }
    await startCamera({ switching: true, fromVoice: true });
    return cameraOutcome;
  }

  if (action === "start" && cameraPhase === "live" && hasCameraFrame(cameraVideo)) {
    return { code: "ready", message: "The camera is already ready." };
  }
  if (action === "capture" && cameraPhase === "review") {
    return { code: "alreadyCaptured", message: "An image is already captured. Say Retake Image to take a new photo." };
  }

  if (cameraPhase === "off") {
    await startCamera({ fromVoice: true });
  } else if (cameraPhase === "review" || !hasCameraFrame(cameraVideo)) {
    await startCamera({ resuming: true, freshFrame: action === "retake", fromVoice: true });
  }

  if (!signal.aborted && cameraPhase === "live" && (action === "capture" || action === "retake")) {
    if (!await runCameraControl("capture")) {
      return { code: "captureFailed", message: "A camera frame is unavailable. Wait for the preview and try again." };
    }
  }
  return cameraOutcome;
}
