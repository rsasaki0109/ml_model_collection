// Fetch an ONNX file with progress, verify its SHA-256 (as tools/fetch_model.py
// does) and keep it in the browser's Cache Storage so it downloads once.

const CACHE = "mlmc-models-v1";
const RUNTIME_CACHE = "mlmc-runtime-v1"; // shared with coi-sw.js
const SHELL_CACHE = "mlmc-shell-v1";     // shared with coi-sw.js

async function sha256Hex(buf) {
  if (!crypto?.subtle) return null; // not a secure context (plain http on a LAN IP)
  const h = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function readWithProgress(resp, onProgress) {
  const total = Number(resp.headers.get("content-length")) || 0;
  if (!resp.body) return new Uint8Array(await resp.arrayBuffer());
  const reader = resp.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function openCache() {
  try { return await caches.open(CACHE); } catch { return null; } // Cache Storage needs a secure context
}

/** Bytes of ``url``; ``sha256`` (hex) is checked on download. */
export async function fetchModel(url, { sha256 = null, onProgress = null, onStatus = null } = {}) {
  const cache = await openCache();
  const hit = cache && await cache.match(url);
  if (hit) {
    onStatus?.("cached");
    return new Uint8Array(await hit.arrayBuffer());
  }
  onStatus?.("downloading");
  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  const bytes = await readWithProgress(resp, onProgress);
  if (sha256) {
    onStatus?.("verifying");
    const h = await sha256Hex(bytes);
    if (h && h !== sha256) throw new Error(`SHA-256 mismatch for ${url}: got ${h}, expected ${sha256}`);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, {
        headers: { "content-type": "application/octet-stream", "content-length": String(bytes.byteLength) },
      }));
    } catch (e) {
      console.warn("could not cache model (storage quota?)", e);
    }
  }
  return bytes;
}

/** True if ``url`` answers (used to find models served next to the page). */
export async function exists(url) {
  try {
    const r = await fetch(url, { method: "HEAD" });
    return r.ok;
  } catch {
    return false;
  }
}

export async function clearCache() {
  try { return await caches.delete(CACHE); } catch { return false; }
}

export async function cacheUsage() {
  try {
    const e = await navigator.storage?.estimate();
    return e ? e.usage : null;
  } catch {
    return null;
  }
}

/** True if ``url`` is in the model cache. */
export async function isCached(url) {
  try {
    const c = await caches.open(CACHE);
    return !!(await c.match(url));
  } catch {
    return false;
  }
}

/** Download size in bytes of ``url`` (HEAD request), or null. */
export async function remoteSize(url) {
  try {
    const r = await fetch(url, { method: "HEAD" });
    const n = Number(r.headers.get("content-length"));
    return r.ok && n > 0 ? n : null;
  } catch {
    return null;
  }
}

/** Saved models: {count, bytes}. */
export async function modelCacheStats() {
  try {
    const c = await caches.open(CACHE);
    let bytes = 0;
    const keys = await c.keys();
    for (const k of keys) {
      const r = await c.match(k);
      const n = Number(r.headers.get("content-length"));
      bytes += n > 0 ? n : (await r.blob()).size;
    }
    return { count: keys.length, bytes };
  } catch {
    return { count: 0, bytes: 0 };
  }
}

/** Store the ONNX Runtime files for offline use (the service worker serves them). */
export async function cacheRuntime(urls) {
  const c = await caches.open(RUNTIME_CACHE);
  for (const u of urls) if (!(await c.match(u))) await c.add(new Request(u, { mode: "cors" }));
}

/** {runtime, shell}: whether the runtime files and the app shell are stored. */
export async function offlineState(runtimeUrls) {
  try {
    const r = await caches.open(RUNTIME_CACHE);
    const runtime = (await Promise.all(runtimeUrls.map((u) => r.match(u)))).every(Boolean);
    const sh = await caches.open(SHELL_CACHE);
    const shell = !!(await sh.match("index.html", { ignoreSearch: true }) || await sh.match("./"));
    return { runtime, shell };
  } catch {
    return { runtime: false, shell: false };
  }
}
