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
let capturedImageUrl = null;
let captureRequest = null;
let cameraPhase = "off";

function hasCameraFrame(video) {
  return video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;
}

// Returns an unmodified-aspect-ratio JPEG Blob for any feature that needs a camera frame.
async function captureImage(video) {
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
    start: cameraPhase === "off" && !cameraRequest,
    stop: cameraPhase !== "off",
    switch: live && !captureRequest,
    capture: live && !captureRequest && hasCameraFrame(cameraVideo),
    retake: reviewing
  };

  for (const [action, button] of Object.entries(cameraControls)) {
    button.setAttribute("aria-disabled", String(!available[action]));
  }
}

function setCameraState(phase, label, message) {
  cameraPhase = phase;
  cameraState.textContent = label;
  cameraVideo.hidden = phase !== "live" && phase !== "previewing";
  cameraImage.hidden = phase !== "review";
  cameraPlaceholder.hidden = !cameraVideo.hidden || !cameraImage.hidden;
  if (cameraMessage.textContent !== message) {
    cameraMessage.textContent = message;
  }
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
  if (capturedImageUrl) {
    cameraImage.removeAttribute("src");
    URL.revokeObjectURL(capturedImageUrl);
    capturedImageUrl = null;
  }
}

function stopCamera(message = "Camera stopped. Select Start Camera to restart.") {
  const waitingForPermission = cameraRequest?.openingDevice;
  if (waitingForPermission) {
    cameraRequest.canceledWhileOpening = true;
  }
  cameraRequest?.abort();
  releaseCameraStream();
  releaseCapturedImage();
  setCameraState("off", "Camera off", waitingForPermission
    ? "Camera stopped. Dismiss or respond to the browser prompt before starting again."
    : message);
}

async function playCameraPreview(signal) {
  let timeout;
  let cancel;
  try {
    await Promise.race([
      cameraVideo.play(),
      new Promise((_, reject) => {
        cancel = () => reject(new Error("Camera preview canceled."));
        signal.addEventListener("abort", cancel, { once: true });
        timeout = setTimeout(() => reject(new Error("Camera preview timed out.")), 10000);
      })
    ]);
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener("abort", cancel);
  }
}

async function startCamera({ switching = false, resuming = false } = {}) {
  if (cameraRequest) {
    return;
  }
  if (!window.isSecureContext) {
    setCameraState("off", "Camera unavailable", "Camera access requires HTTPS or localhost. Open the dashboard there and try again.");
    return;
  }
  if (typeof navigator.mediaDevices?.getUserMedia !== "function") {
    setCameraState("off", "Camera unavailable", "This browser does not support camera access. Try another browser with camera support.");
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
      const constraints = switching ? await getNextCameraConstraints() : preferredCamera;
      if (signal.aborted) {
        return;
      }
      if (!constraints) {
        setCameraState("live", "Camera live", "No other camera is available.");
        return;
      }
      releaseCameraStream();
      setCameraState("opening", "Camera starting", cameraMessage.textContent);
      request.openingDevice = true;
      const stream = await navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
      request.openingDevice = false;
      if (signal.aborted) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      cameraStream = stream;
      const track = stream.getVideoTracks()[0];
      if (!track || track.readyState === "ended") {
        throw new Error("No live video track.");
      }
      track.addEventListener("ended", () => {
        if (cameraStream === stream) {
          stopCamera("Camera disconnected. Reconnect it, then select Start Camera.");
        }
      }, { once: true });
      cameraVideo.srcObject = stream;
    }

    setCameraState("previewing", "Camera starting", cameraMessage.textContent);
    await playCameraPreview(signal);
    if (!signal.aborted) {
      setCameraState("live", "Camera live", "Live preview ready. Select Capture Image to take a photo.");
    }
  } catch (error) {
    if (!signal.aborted) {
      releaseCameraStream();
      setCameraState("off", "Camera unavailable", cameraErrors[error.name]
        ?? "The camera could not start. Check that it is connected, then select Start Camera to try again.");
    }
  } finally {
    cameraRequest = null;
    if (request.canceledWhileOpening) {
      setCameraState("off", "Camera off", "Camera stopped. Select Start Camera to restart.");
    }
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
  const request = captureImage(cameraVideo);
  captureRequest = request;
  updateCameraControls();

  try {
    const blob = await request;
    if (captureRequest !== request || cameraStream !== stream) {
      return;
    }
    capturedImageUrl = URL.createObjectURL(blob);
    cameraImage.src = capturedImageUrl;
    setCameraState("review", "Image captured", "Image captured. Select Retake Image to return to the live preview.");
  } catch {
    if (captureRequest === request) {
      setCameraState("live", "Camera live", "The image could not be captured. Select Capture Image to try again.");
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
    return startCamera({ resuming: true });
  }
};
for (const [action, button] of Object.entries(cameraControls)) {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-disabled") === "false") {
      cameraActions[action]();
    }
  });
}

cameraVideo.addEventListener("loadeddata", updateCameraControls);
cameraVideo.addEventListener("resize", updateCameraControls);
window.addEventListener("pagehide", () => stopCamera());
updateCameraControls();
