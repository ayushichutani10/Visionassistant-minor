// Reserved for a future service worker. Kept unregistered by design.
// Security invariant: never cache /api/v1/*, /health*, Authorization tokens,
// session responses, or user photographs in Cache Storage.
self.addEventListener("fetch", event => {
  const url = new URL(event.request.url);
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/health")) {
    return; // Always bypass cache and go directly to network.
  }
});
