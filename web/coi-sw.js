// Cross-origin isolation for static hosting (GitHub Pages cannot set headers).
//
// ONNX Runtime Web runs multi-threaded WebAssembly only when the page is
// crossOriginIsolated, which needs the COOP / COEP response headers. This
// service worker adds them to this site's own responses; cross-origin
// requests (the ONNX Runtime CDN, Hugging Face) are CORS requests and pass
// through untouched. Opt out with ?coi=0.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (new URL(req.url).origin !== self.location.origin) return;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  e.respondWith(
    fetch(req).then((resp) => {
      if (resp.status === 0 || resp.type === "opaqueredirect") return resp;
      const headers = new Headers(resp.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers });
    }),
  );
});
