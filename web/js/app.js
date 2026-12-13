// In-browser demo: pick a model from catalog.json (generated from model.yaml
// by tools/build_web_catalog.py), load it into ONNX Runtime Web, run it on a
// sample video, the camera or a local photo / video.

import { createRunner } from "./runners.js";
import { depthAt, drawResult, summarize } from "./render.js";
import { cacheUsage, clearCache, exists, fetchModel } from "./loader.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const SAMPLE_VIDEO = "../assets/demo.mp4";

const TASK_NAMES = {
  object_detection: "Object detection",
  face_detection: "Face detection",
  pose_estimation: "Pose estimation",
  image_classification: "Image classification",
  depth_estimation: "Depth estimation",
  background_removal: "Background removal",
};

const $ = (id) => document.getElementById(id);
const ui = {
  task: $("task"), model: $("model"), info: $("model-info"), backend: $("backend"),
  load: $("load"), onnxFile: $("onnx-file"), progress: $("progress"), status: $("status"),
  sample: $("src-sample"), camera: $("src-camera"), flip: $("src-flip"), mediaFile: $("media-file"),
  pause: $("pause"), view: $("view"), placeholder: $("placeholder"), blend: $("blend"),
  blendWrap: $("blend-wrap"), timing: $("timing"), results: $("results"), env: $("env"),
  clearCache: $("clear-cache"), video: $("video"),
};
const viewCtx = ui.view.getContext("2d");

const state = {
  ort: null, catalog: null, classnames: null,
  runner: null, loadedKey: null, busy: false,
  source: null,          // {kind: "image", el} | {kind: "video"}
  frame: document.createElement("canvas"),
  facing: "environment", stream: null, paused: false,
  last: null,            // last result
  siteAvailable: {},     // site_path -> bool
  fps: 0,
};

function setStatus(text, error = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle("error", error);
}

function showProgress(got, total) {
  ui.progress.hidden = false;
  const mb = (n) => (n / 1e6).toFixed(1);
  ui.progress.firstElementChild.style.width = total ? `${(100 * got / total).toFixed(1)}%` : "100%";
  ui.progress.lastElementChild.textContent = total ? `${mb(got)} / ${mb(total)} MB` : `${mb(got)} MB`;
}

// --- catalog / model selection ---------------------------------------------

function currentModel() {
  return state.catalog.models.find((m) => m.name === ui.model.value);
}

async function sourceOf(m) {
  if (m.url) return { kind: "url", url: m.url, label: `⬇ downloaded from ${new URL(m.url).hostname}` };
  if (m.site_path) {
    if (!(m.site_path in state.siteAvailable)) state.siteAvailable[m.site_path] = await exists(m.site_path);
    if (state.siteAvailable[m.site_path]) return { kind: "site", url: m.site_path, label: "📦 bundled with this site" };
  }
  return { kind: "file", label: "📂 open the .onnx from disk" };
}

async function showModelInfo() {
  const m = currentModel();
  if (!m) return;
  const src = await sourceOf(m);
  const lic = m.license;
  const repo = "https://github.com/rsasaki0109/ml_model_collection/tree/main/";
  ui.info.innerHTML = "";
  const p = document.createElement("div");
  p.innerHTML = `<span class="badge ${lic.weights_category}">weights: ${lic.weights ?? "unknown"}</span>`
    + `<span class="badge">code: ${lic.code ?? "unknown"}</span> `
    + `<a href="${repo}${m.page}" target="_blank" rel="noopener">model page</a>`;
  const s = document.createElement("div");
  s.textContent = `${m.summary}  Input ${JSON.stringify(m.input_shape)}. Source: ${src.label}`
    + (src.kind === "file" ? ` (python tools/fetch_model.py ${m.name} → ${m.page}/weights/${m.file})` : "");
  ui.info.append(p, s);
  ui.load.disabled = src.kind === "file";
  ui.load.textContent = src.kind === "file" ? "Load model (needs a file)" : "Load model";
  history.replaceState(null, "", `#model=${m.name}`);
}

function fillModels(task, select = null) {
  ui.model.innerHTML = "";
  for (const m of state.catalog.models.filter((x) => x.task === task)) {
    const o = new Option(m.display_name + (m.url ? "  ⬇" : m.site_path ? "  📦" : "  📂"), m.name);
    ui.model.add(o);
  }
  if (select) ui.model.value = select;
  showModelInfo();
}

function initCatalog() {
  const tasks = [...new Set(state.catalog.models.map((m) => m.task))]
    .sort((a, b) => Object.keys(TASK_NAMES).indexOf(a) - Object.keys(TASK_NAMES).indexOf(b));
  for (const t of tasks) ui.task.add(new Option(TASK_NAMES[t] ?? t, t));
  const wanted = new URLSearchParams(location.hash.slice(1)).get("model");
  const m = state.catalog.models.find((x) => x.name === wanted)
    ?? state.catalog.models.find((x) => x.name === "yunet_n") ?? state.catalog.models[0];
  ui.task.value = m.task;
  fillModels(m.task, m.name);
}

// --- ONNX Runtime -------------------------------------------------------------

async function loadOrt() {
  if (state.ort) return state.ort;
  const ort = await import(`${ORT_BASE}ort.webgpu.min.mjs`);
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.logLevel = "error";
  state.ort = ort;
  return ort;
}

async function createSession(bytes) {
  const ort = await loadOrt();
  const backend = ui.backend.value;
  const eps = backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  try {
    return { session: await ort.InferenceSession.create(bytes, { executionProviders: eps, graphOptimizationLevel: "all" }), backend };
  } catch (e) {
    if (backend !== "webgpu") throw e;
    console.warn("WebGPU session failed, falling back to WASM", e);
    return { session: await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }), backend: "wasm (WebGPU failed)" };
  }
}

async function loadModel(fileBytes = null, fileName = null) {
  const m = currentModel();
  ui.load.disabled = true;
  ui.onnxFile.disabled = true;
  try {
    if (state.runner) {
      await state.runner.session.release?.();
      state.runner = null;
    }
    let bytes = fileBytes;
    if (!bytes) {
      const src = await sourceOf(m);
      const sha = src.kind === "url" ? m.sha256 : null;
      bytes = await fetchModel(src.url, {
        sha256: sha,
        onProgress: showProgress,
        onStatus: (s) => setStatus(`${m.display_name}: ${s}…`),
      });
    }
    setStatus(`${m.display_name}: creating session…`);
    const t0 = performance.now();
    const { session, backend } = await createSession(bytes);
    state.runner = createRunner(state.ort, session, m, { labels: state.catalog.labels, classnames: state.classnames });
    state.loadedKey = m.name;
    state.last = null;
    const mb = (bytes.byteLength / 1e6).toFixed(1);
    setStatus(`✅ ${m.display_name} loaded (${fileName ?? m.file}, ${mb} MB) on ${backend} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    ui.blendWrap.hidden = !["depth_estimation", "background_removal"].includes(m.task);
    if (window.innerWidth < 700) ui.view.scrollIntoView({ behavior: "smooth", block: "center" });
    if (!state.source) startSample();
    else if (state.source.kind === "image") processImage();
  } catch (e) {
    console.error(e);
    const msg = String(e.message ?? e);
    const hint = /DOUBLE|Cast\(|double/.test(msg) && fileBytes
      ? "\nThis graph computes in float64, which ONNX Runtime Web cannot run. Make a web copy with: python tools/build_web_catalog.py --stage web/models (see web/README.md)."
      : "";
    setStatus(`Failed to load ${m.display_name}: ${msg}${hint}`, true);
  } finally {
    ui.progress.hidden = true;
    ui.onnxFile.disabled = false;
    showModelInfo();
    updateEnv();
  }
}

// --- inputs -------------------------------------------------------------------

function stopCamera() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  ui.flip.hidden = true;
}

function useVideo(setup) {
  stopCamera();
  state.runner?.reset?.();
  const v = ui.video;
  v.pause();
  v.srcObject = null;
  v.removeAttribute("src");
  setup(v);
  state.source = { kind: "video" };
  state.paused = false;
  ui.pause.hidden = false;
  ui.pause.textContent = "⏸ Pause";
  ui.placeholder.hidden = true;
  v.play().catch((e) => setStatus(`Cannot play video: ${e.message}`, true));
  requestAnimationFrame(loop);
}

function startSample() {
  useVideo((v) => { v.src = SAMPLE_VIDEO; });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    useVideo((v) => { v.srcObject = stream; });
    state.stream = stream;
    ui.flip.hidden = false;
  } catch (e) {
    setStatus(`Camera unavailable: ${e.message} (the page must be served over https or localhost)`, true);
  }
}

function openMedia(file) {
  if (file.type.startsWith("video/")) {
    useVideo((v) => { v.src = URL.createObjectURL(file); });
    return;
  }
  stopCamera();
  ui.video.pause();
  ui.pause.hidden = true;
  const img = new Image();
  img.onload = () => {
    state.runner?.reset?.();
    state.source = { kind: "image", el: img };
    ui.placeholder.hidden = true;
    processImage();
  };
  img.onerror = () => setStatus("Cannot decode that image", true);
  img.src = URL.createObjectURL(file);
}

// --- inference loop ---------------------------------------------------------------

function grabFrame(el, W, H) {
  const f = state.frame;
  if (f.width !== W || f.height !== H) { f.width = W; f.height = H; }
  f.getContext("2d").drawImage(el, 0, 0, W, H);
  return f;
}

async function step(el, W, H) {
  const frame = grabFrame(el, W, H);
  if (ui.view.width !== W || ui.view.height !== H) { ui.view.width = W; ui.view.height = H; }
  if (!state.runner) {
    viewCtx.drawImage(frame, 0, 0);
    return;
  }
  const t0 = performance.now();
  let out;
  try {
    out = await state.runner.run(frame, W, H);
  } catch (e) {
    console.error(e);
    setStatus(`Inference failed: ${e.message ?? e}`, true);
    state.runner = null;
    return;
  }
  viewCtx.drawImage(frame, 0, 0);
  drawResult(viewCtx, frame, out.result, W, H, state.catalog.labels, { blend: Number(ui.blend.value) });
  state.last = { result: out.result, W, H, frame };
  window.mlmcLast = out.result; // for automated checks (see web/README.md)
  const total = performance.now() - t0;
  state.fps = state.fps ? 0.9 * state.fps + 0.1 * (1000 / total) : 1000 / total;
  const { pre, infer, post } = out.ms;
  ui.timing.textContent = `pre ${pre.toFixed(0)} · infer ${infer.toFixed(0)} · post ${post.toFixed(0)} ms`
    + (state.source?.kind === "video" ? ` · ${state.fps.toFixed(1)} FPS` : "") + `  (${W}×${H})`;
  showResults(out.result);
}

function showResults(res) {
  ui.results.innerHTML = "";
  for (const r of summarize(res)) {
    const li = document.createElement("li");
    li.textContent = r.text + (r.score !== undefined ? `  ${(100 * r.score).toFixed(1)}%` : "");
    if (r.score !== undefined) {
      const bar = document.createElement("span");
      bar.className = "bar";
      bar.style.width = `${Math.round(120 * r.score)}px`;
      li.append(bar);
    }
    ui.results.append(li);
  }
}

async function processImage() {
  if (state.source?.kind !== "image" || state.busy) return;
  state.busy = true;
  const img = state.source.el;
  await step(img, img.naturalWidth, img.naturalHeight);
  state.busy = false;
}

async function loop() {
  if (state.source?.kind !== "video") return;
  const v = ui.video;
  if (!state.paused && !state.busy && v.readyState >= 2 && v.videoWidth) {
    state.busy = true;
    await step(v, v.videoWidth, v.videoHeight);
    state.busy = false;
  }
  requestAnimationFrame(loop);
}

// --- misc -------------------------------------------------------------------

async function updateEnv() {
  const usage = await cacheUsage();
  const gpu = "gpu" in navigator ? "WebGPU API present" : "no WebGPU";
  ui.env.textContent = `onnxruntime-web ${ORT_VERSION} · threads: ${self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : "1 (page not cross-origin isolated)"}`
    + ` · ${gpu} · ${navigator.hardwareConcurrency ?? "?"} logical CPUs`
    + (usage != null ? ` · site storage ${(usage / 1e6).toFixed(0)} MB` : "");
}

function bind() {
  ui.task.onchange = () => fillModels(ui.task.value);
  ui.model.onchange = showModelInfo;
  ui.load.onclick = () => loadModel();
  ui.onnxFile.onchange = async () => {
    const f = ui.onnxFile.files[0];
    if (!f) return;
    setStatus(`Reading ${f.name}…`);
    const bytes = new Uint8Array(await f.arrayBuffer());
    ui.onnxFile.value = "";
    loadModel(bytes, f.name);
  };
  ui.sample.onclick = startSample;
  ui.camera.onclick = startCamera;
  ui.flip.onclick = () => {
    state.facing = state.facing === "environment" ? "user" : "environment";
    startCamera();
  };
  ui.mediaFile.onchange = () => {
    const f = ui.mediaFile.files[0];
    if (f) openMedia(f);
    ui.mediaFile.value = "";
  };
  ui.pause.onclick = () => {
    state.paused = !state.paused;
    ui.pause.textContent = state.paused ? "▶ Resume" : "⏸ Pause";
    if (state.paused) ui.video.pause(); else ui.video.play();
  };
  ui.blend.oninput = () => {
    const l = state.last;
    if (!l) return;
    viewCtx.drawImage(l.frame, 0, 0);
    drawResult(viewCtx, l.frame, l.result, l.W, l.H, state.catalog.labels, { blend: Number(ui.blend.value) });
  };
  ui.view.onclick = (e) => {
    const l = state.last;
    if (!l) return;
    const r = ui.view.getBoundingClientRect();
    const x = (e.clientX - r.left) * l.W / r.width, y = (e.clientY - r.top) * l.H / r.height;
    const d = depthAt(l.result, x, y, l.W, l.H);
    if (d != null) setStatus(`depth at (${x.toFixed(0)}, ${y.toFixed(0)}): ${d.toFixed(2)} m`);
  };
  ui.clearCache.onclick = async () => {
    await clearCache();
    setStatus("Cached models deleted.");
    updateEnv();
  };
  window.addEventListener("hashchange", () => {
    const m = state.catalog?.models.find((x) => x.name === new URLSearchParams(location.hash.slice(1)).get("model"));
    if (m && m.name !== ui.model.value) { ui.task.value = m.task; fillModels(m.task, m.name); }
  });
  if (!("gpu" in navigator)) ui.backend.options[1].text += " — not available here";
}

async function main() {
  bind();
  try {
    const [cat, names] = await Promise.all([
      fetch("catalog.json").then((r) => r.json()),
      fetch("data/imagenet_classnames.txt").then((r) => r.text()),
    ]);
    state.catalog = cat;
    state.classnames = names.split("\n");
    initCatalog();
  } catch (e) {
    setStatus(`Cannot read catalog.json: ${e.message}. Serve the repository over http (python -m http.server) rather than opening the file directly.`, true);
  }
  updateEnv();
}

main();
