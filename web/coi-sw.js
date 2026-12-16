// Service worker: cross-origin isolation + offline app (PWA).
//
// 1. Cross-origin isolation for static hosting (GitHub Pages cannot set
//    headers). ONNX Runtime Web runs multi-threaded WebAssembly only when the
//    page is crossOriginIsolated, which needs the COOP / COEP response headers;
//    they are added to this site's own responses. Opt out with ?coi=0.
// 2. Offline: the app shell (page, scripts, catalog, sample video) is cached
//    network-first, so an online visit always gets the current version and an
//    offline one the last; the ONNX Runtime files (versioned CDN URLs) are
//    cached cache-first. Models live in their own cache, written by
//    js/loader.js (downloaded once, SHA-256 checked), and are not touched here.

const SHELL = "mlmc-shell-v1";
const RUNTIME = "mlmc-runtime-v1";
const RUNTIME_PREFIX = "https://cdn.jsdelivr.net/npm/onnxruntime-web@";
const SHELL_FILES = [
  "./", "index.html", "style.css", "manifest.webmanifest", "catalog.json", "data/imagenet_classnames.txt",
  "js/app.js", "js/bench.js", "js/i18n.js", "js/imgproc.js", "js/loader.js", "js/ocr.js", "js/render.js", "js/runners.js", "js/sam.js", "js/view3d.js", "js/recipes.js", "js/tracker.js", "js/record.js", "js/reps.js",
  "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "icons/apple-touch-icon.png",
  "../assets/demo.mp4",
];
const NETWORK_TIMEOUT_MS = 4000; // slow network: fall back to the cached copy

self.addEventListener("install", (e) => {
  self.skipWaiting();
  e.waitUntil(caches.open(SHELL).then((c) => Promise.allSettled(SHELL_FILES.map((f) => c.add(f)))));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith("mlmc-shell-") && k !== SHELL) await caches.delete(k);
    await self.clients.claim();
  })());
});

function isolate(resp) {
  if (resp.status === 0 || resp.type === "opaqueredirect") return resp;
  const headers = new Headers(resp.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers });
}

/** A 206 slice of a cached full response (video elements send Range requests). */
async function sliceRange(resp, range) {
  const m = /bytes=(\d*)-(\d*)/.exec(range || "");
  if (!m) return resp;
  const buf = await resp.arrayBuffer();
  const n = buf.byteLength;
  const start = m[1] ? Number(m[1]) : Math.max(0, n - Number(m[2]));
  const end = m[1] && m[2] ? Math.min(Number(m[2]), n - 1) : n - 1;
  return new Response(buf.slice(start, end + 1), {
    status: 206,
    headers: {
      "Content-Type": resp.headers.get("Content-Type") || "application/octet-stream",
      "Content-Range": `bytes ${start}-${end}/${n}`,
      "Content-Length": String(end - start + 1),
      "Accept-Ranges": "bytes",
    },
  });
}

async function fromCache(req) {
  const c = await caches.open(SHELL);
  let hit = await c.match(req, { ignoreSearch: true, ignoreVary: true });
  if (!hit && req.mode === "navigate") hit = await c.match("index.html") || await c.match("./");
  if (hit && req.headers.has("range")) hit = await sliceRange(hit, req.headers.get("range"));
  return hit;
}

async function networkFirst(req, cacheable) {
  const cachedP = fromCache(req);
  const net = fetch(req).then(async (resp) => {
    if (cacheable && resp.ok && resp.status === 200) {
      const c = await caches.open(SHELL);
      await c.put(new Request(req.url.split(/[?#]/)[0]), resp.clone());
    }
    return resp;
  });
  const cached = await cachedP;
  if (!cached) return net;
  const timeout = new Promise((res) => setTimeout(() => res(null), NETWORK_TIMEOUT_MS));
  try {
    return (await Promise.race([net, timeout])) || cached;
  } catch {
    return cached; // offline
  }
}

async function cacheFirst(req) {
  const c = await caches.open(RUNTIME);
  const hit = await c.match(req, { ignoreVary: true });
  if (hit) return hit;
  const resp = await fetch(req);
  if (resp.ok && resp.status === 200 && resp.type !== "opaque") await c.put(req, resp.clone());
  return resp;
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" && req.method !== "HEAD") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    if (req.method === "GET" && url.href.startsWith(RUNTIME_PREFIX)) e.respondWith(cacheFirst(req));
    return; // other cross-origin requests (model hosts) pass through untouched
  }
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  // model files are cached by js/loader.js; HEAD and Range requests are never stored
  const cacheable = req.method === "GET" && !req.headers.has("range") && !url.pathname.includes("/models/");
  e.respondWith(
    (req.method === "GET" && !url.pathname.includes("/models/") ? networkFirst(req, cacheable) : fetch(req))
      .then(isolate, () => Response.error()),
  );
});
