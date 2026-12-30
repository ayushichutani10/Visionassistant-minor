/**
 * VisionAssistant Static App-Shell Service Worker (Phase F3).
 *
 * Security & privacy invariants (MUST NEVER BE VIOLATED):
 * 1. NEVER cache /api/* or /health* endpoints.
 * 2. NEVER cache requests carrying Authorization headers or non-GET methods.
 * 3. NEVER cache user photographs, audio clips, or assistant responses.
 * 4. Precaches ONLY static UI shell files so the app launches quickly and
 *    renders an honest offline status banner when the network/backend is down.
 */

const SHELL_CACHE = "visionassistant-shell-v3";
const SHELL_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./manifest.json",
  "./favicon.svg",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/apple-touch-icon-180.png",
  "./app.js",
  "./camera.js",
  "./voice.js",
  "./assistant.mjs",
  "./assistant-controller.mjs",
  "./agent-client.mjs",
  "./api-client.mjs",
  "./auto-capture.mjs",
  "./camera-overlay.mjs",
  "./command-help.mjs",
  "./currency.mjs",
  "./device-providers.mjs",
  "./expiry.mjs",
  "./feedback.mjs",
  "./hands-free.mjs",
  "./image-analysis.mjs",
  "./live-vision.mjs",
  "./navigation-responses.mjs",
  "./ocr.mjs",
  "./onboarding.mjs",
  "./speech-input.mjs",
  "./speech-service.mjs",
  "./voice-commands.mjs",
  "./voice-diagnostics.mjs",
  "./voice-responses.mjs",
  "./wake-word.mjs"
];

function shouldBypassCache(request) {
  if (request.method !== "GET") return true;
  if (request.headers?.has?.("Authorization")) return true;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return true;
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/health")) return true;
  return false;
}

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then(cache =>
      Promise.allSettled(SHELL_ASSETS.map(asset => cache.add(asset)))
    ).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== SHELL_CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  if (shouldBypassCache(event.request)) {
    return; // Network-only for all API, health, auth, cross-origin, and write requests.
  }
  const url = new URL(event.request.url);
  event.respondWith(
    fetch(event.request)
      .then(response => {
        if (response && response.ok && response.type === "basic") {
          const clone = response.clone();
          void caches.open(SHELL_CACHE).then(cache => cache.put(event.request, clone));
        }
        return response;
      })
      .catch(async () => {
        const cached = await caches.match(event.request);
        if (cached) return cached;
        if (event.request.mode === "navigate" || url.pathname.endsWith("/") || url.pathname.endsWith("/voice")) {
          const shell = await caches.match("./index.html");
          if (shell) return shell;
        }
        return new Response("Offline: VisionAssistant static shell is unavailable.", {
          status: 503,
          headers: { "Content-Type": "text/plain; charset=utf-8" }
        });
      })
  );
});
