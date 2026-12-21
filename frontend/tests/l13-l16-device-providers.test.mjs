import test from "node:test";
import assert from "node:assert/strict";

import {
  ACTIVATION_MODES,
  createBrowserHapticProvider,
  createConnectivityMonitor,
  createExperimentalWakeWordMatcher,
  createSimulatedAudioOutputProvider,
  createSimulatedCameraProvider,
  detectDeviceCapabilities,
  parseLaunchParams
} from "../device-providers.mjs";

test("L13-L14 launch parameter parser handles iOS Shortcuts, Action Button, and Android shortcuts", () => {
  const parsed = parseLaunchParams("?launch=voice&mode=awareness&lang=hi&source=action_button&wake=true");
  assert.equal(parsed.autoFocusVoice, true);
  assert.equal(parsed.requestedAwarenessMode, "awareness");
  assert.equal(parsed.requestedLanguage, "hi");
  assert.equal(parsed.activationSource, "action_button");
  assert.equal(parsed.experimentalWakeOptIn, true);

  const fallback = parseLaunchParams("?mode=invalid&lang=xx");
  assert.equal(fallback.autoFocusVoice, false);
  assert.equal(fallback.requestedAwarenessMode, null);
  assert.equal(fallback.requestedLanguage, null);
  assert.equal(fallback.activationSource, "manual");
});

test("L13 device capability detection reports honest iOS Safari vs Android vs Desktop capabilities", () => {
  const ios = detectDeviceCapabilities({
    navigator: {
      userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
      mediaDevices: { getUserMedia() {} },
      vibrate() { return true; }
    },
    window: { speechSynthesis: { speak() {} }, webkitSpeechRecognition: function () {} }
  });
  assert.equal(ios.isIOS, true);
  assert.equal(ios.isMobile, true);
  assert.equal(ios.preferredCameraFacing, "environment");
  assert.equal(ios.supportsVibration, false);
  assert.equal(ios.speechRecognitionOfflineCapable, false);

  const android = detectDeviceCapabilities({
    navigator: {
      userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 Chrome/131.0 Mobile Safari/537.36",
      mediaDevices: { getUserMedia() {} },
      vibrate() { return true; }
    },
    window: { speechSynthesis: { speak() {} }, SpeechRecognition: function () {} }
  });
  assert.equal(android.isAndroid, true);
  assert.equal(android.supportsVibration, true);
});

test("L15 experimental wake-word matcher is opt-in, foreground-only, multilingual, and cooldown-guarded", () => {
  let clock = 10_000;
  const matcher = createExperimentalWakeWordMatcher({ enabled: false, cooldownMs: 1500, nowFn: () => clock });
  assert.equal(matcher.mode, ACTIVATION_MODES.EXPERIMENTAL_WAKE_WORD);
  assert.equal(matcher.isBackgroundCapable, false);
  assert.equal(matcher.evaluateTranscript("Hey Vision, what am I holding?").matched, false);

  matcher.setEnabled(true);
  const hit = matcher.evaluateTranscript("Hey Vision, what am I holding?");
  assert.equal(hit.matched, true);
  assert.equal(hit.trailingQuery, "what am I holding?");

  // Cooldown prevents accidental rapid re-trigger
  clock += 500;
  assert.equal(matcher.evaluateTranscript("Hey Vision, read this").reason, "cooldown");

  // Hindi wake phrase works after cooldown
  clock += 1600;
  const hiHit = matcher.evaluateTranscript("हे विज़न इसमें क्या है");
  assert.equal(hiHit.matched, true);
  assert.equal(hiHit.trailingQuery, "इसमें क्या है");
});

test("L13-L16 haptics, simulated wearable camera/audio, and connectivity monitor behave honestly", async () => {
  const vibrated = [];
  const haptics = createBrowserHapticProvider({
    navigatorObj: { vibrate(p) { vibrated.push(p); return true; } }
  });
  assert.equal(haptics.trigger("listening"), true);
  assert.deepEqual(vibrated[0], [30]);

  const noHaptics = createBrowserHapticProvider({ navigatorObj: {} });
  assert.equal(noHaptics.isSupported, false);
  assert.equal(noHaptics.trigger("listening"), false);

  const cam = createSimulatedCameraProvider({ frames: [{ frameId: "sim-1", width: 640, height: 480 }] });
  assert.equal(cam.isSimulated, true);
  await cam.start();
  assert.equal(cam.captureNextFrame().frameId, "sim-1");
  cam.setConnected(false);
  assert.equal(cam.captureNextFrame(), null);

  const audio = createSimulatedAudioOutputProvider({ openEarSafe: true });
  assert.equal(audio.isSimulated, true);
  assert.equal(audio.speak("I can see a black pair of glasses."), true);
  assert.equal(audio.history().length, 1);

  const conn = createConnectivityMonitor({ navigatorObj: { onLine: false } });
  conn.updateBackendStatus({ reachable: true, vlmAvailable: true });
  const summary = conn.getSummary();
  assert.equal(summary.backendReachable, true);
  assert.equal(summary.browserSpeechAvailable, false);
  assert.match(summary.statusMessage, /browser speech recognition may be unavailable/i);
});
