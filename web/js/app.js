// In-browser demo: pick a model from catalog.json (generated from model.yaml
// by tools/build_web_catalog.py), load it into ONNX Runtime Web, run it on a
// sample video, the camera or a local photo / video.

import { createRunner } from "./runners.js";
import { depthAt, drawResult } from "./render.js";
import { quantile } from "./imgproc.js";
import { applyStatic, getLang, setLang, t } from "./i18n.js";
import { cacheUsage, clearCache, exists, fetchModel, isCached, remoteSize } from "./loader.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const SAMPLE_VIDEO = "../assets/demo.mp4";
const REPO = "https://github.com/rsasaki0109/ml_model_collection/tree/main/";
const TASKS = [
  ["object_detection", "🚗"], ["face_detection", "🙂"], ["pose_estimation", "🕺"],
  ["image_classification", "🏷️"], ["depth_estimation", "🌊"], ["background_removal", "✂️"],
];
const DEFAULT_MODELS = ["dfine_n", "mobilenetv4_conv_small", "yunet_n"];

const $ = (id) => document.getElementById(id);
const ui = {
  lang: $("lang"), openSettings: $("open-settings"), settings: $("settings"), noWebgpu: $("no-webgpu"),
  viewer: $("viewer"), view: $("view"), hudModel: $("hud-model"), hudPerf: $("hud-perf"),
  empty: $("empty"), start: $("start"), loading: $("loading"), loadingTitle: $("loading-title"),
  loadingBar: $("loading-bar"), loadingDetail: $("loading-detail"), toast: $("toast"),
  pause: $("pause"), flip: $("flip"), snapshot: $("snapshot"), fullscreen: $("fullscreen"),
  srcSample: $("src-sample"), srcCamera: $("src-camera"), srcMedia: $("src-media"), mediaFile: $("media-file"),
  thrWrap: $("thr-wrap"), thr: $("thr"), thrVal: $("thr-val"), blendWrap: $("blend-wrap"), blend: $("blend"),
  results: $("results"), tasks: $("tasks"), models: $("models"), onnxFile: $("onnx-file"),
  env: $("env"), clearCache: $("clear-cache"), video: $("video"),
};
const viewCtx = ui.view.getContext("2d");

const state = {
  ort: null, catalog: null, classnames: null,
  task: null, selected: null,      // selected model (catalog entry)
  runner: null, runnerModel: null, backendUsed: null,
  busy: false, loading: false,
  source: null,                    // "sample" | "camera" | "media-video" | "image"
  image: null,
  frame: document.createElement("canvas"),
  facing: "environment", stream: null, paused: false,
  last: null, fps: 0,
  sources: {},                     // model name -> {kind, url}
  sizes: {},                       // model name -> bytes | null
  backend: localStorage.getItem("mlmc-backend") || "wasm",
};

const byName = (n) => state.catalog.models.find((m) => m.name === n);
const mb = (n) => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
const threads = () => (self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);

// --- feedback ----------------------------------------------------------------

let toastTimer = null;
function toast(text, { error = false, ms = 3500 } = {}) {
  ui.toast.textContent = text;
  ui.toast.classList.toggle("error", error);
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => { ui.toast.hidden = true; }, error ? Math.max(ms, 8000) : ms);
}

function showLoading(title, got = null, total = null) {
  ui.loading.hidden = false;
  ui.empty.hidden = true;
  ui.loadingTitle.textContent = title;
  ui.loadingBar.style.width = total ? `${(100 * got / total).toFixed(1)}%` : got == null ? "0" : "100%";
  ui.loadingDetail.textContent = got == null ? "" : total ? `${mb(got)} / ${mb(total)}` : mb(got);
}

// --- model sources -----------------------------------------------------------------

async function sourceOf(m) {
  if (state.sources[m.name]) return state.sources[m.name];
  let s = { kind: "file" };
  if (m.url) s = { kind: "url", url: m.url };
  else if (m.site_path && await exists(m.site_path)) s = { kind: "site", url: m.site_path };
  state.sources[m.name] = s;
  return s;
}

function sourceLabel(m, s) {
  if (s.kind === "url") return `⬇ ${t("src.url", { host: new URL(s.url).hostname })}`;
  if (s.kind === "site") return `📦 ${t("src.site")}`;
  return `📂 ${t("src.file")}`;
}

// --- picker ----------------------------------------------------------------------

function renderTasks() {
  ui.tasks.innerHTML = "";
  const present = new Set(state.catalog.models.map((m) => m.task));
  for (const [task, icon] of TASKS) {
    if (!present.has(task)) continue;
    const b = document.createElement("button");
    b.textContent = `${icon} ${t(`task.${task}`)}`;
    b.classList.toggle("active", task === state.task);
    b.onclick = () => { state.task = task; renderTasks(); renderModels(); };
    ui.tasks.append(b);
    if (task === state.task) requestAnimationFrame(() => b.scrollIntoView({ block: "nearest", inline: "nearest" }));
  }
}

function renderModels() {
  ui.models.innerHTML = "";
  for (const m of state.catalog.models.filter((x) => x.task === state.task)) {
    const card = document.createElement("button");
    card.className = "model-card";
    card.classList.toggle("active", state.selected?.name === m.name);
    const lic = m.license;
    card.innerHTML = `
      <div class="head"><span class="name"></span><span class="state"></span></div>
      <div class="badges">
        <span class="badge ${lic.weights_category}">${t("license.weights")}: ${lic.weights ?? "unknown"}</span>
        <span class="badge src"></span><span class="badge size" hidden></span><span class="badge cached" hidden></span>
      </div>
      <div class="summary"></div>
      <div class="hint" hidden></div>
      <a class="more" target="_blank" rel="noopener"></a>`;
    card.querySelector(".name").textContent = m.display_name;
    card.querySelector(".summary").textContent = m.summary;
    const more = card.querySelector(".more");
    more.href = REPO + m.page;
    more.textContent = `${t("model.page")} ↗`;
    more.onclick = (e) => e.stopPropagation();
    if (state.runnerModel?.name === m.name) card.querySelector(".state").textContent = `● ${t("load.ready")}`;
    card.onclick = () => selectModel(m);
    ui.models.append(card);
    decorateCard(card, m);
  }
}

async function decorateCard(card, m) {
  const s = await sourceOf(m);
  card.querySelector(".src").textContent = sourceLabel(m, s);
  if (s.kind === "file") {
    const h = card.querySelector(".hint");
    h.hidden = false;
    h.textContent = t("src.fileHint", { name: m.name, path: `${m.page}/weights/${m.file}` });
    return;
  }
  if (await isCached(s.url)) {
    const c = card.querySelector(".cached");
    c.hidden = false;
    c.textContent = `✓ ${t("badge.cached")}`;
  }
  if (!(m.name in state.sizes)) state.sizes[m.name] = await remoteSize(s.url);
  if (state.sizes[m.name]) {
    const z = card.querySelector(".size");
    z.hidden = false;
    z.textContent = mb(state.sizes[m.name]);
  }
}

async function selectModel(m) {
  state.selected = m;
  history.replaceState(null, "", `#model=${m.name}`);
  localStorage.setItem("mlmc-model", m.name);
  renderModels();
  const s = await sourceOf(m);
  if (s.kind === "file") { ui.onnxFile.click(); return; }
  loadModel(m);
}

// --- ONNX Runtime ------------------------------------------------------------------

async function loadOrt() {
  if (state.ort) return state.ort;
  const ort = await import(`${ORT_BASE}ort.webgpu.min.mjs`);
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = threads();
  ort.env.logLevel = "error";
  state.ort = ort;
  return ort;
}

async function createSession(bytes) {
  const ort = await loadOrt();
  const opts = (eps) => ({ executionProviders: eps, graphOptimizationLevel: "all" });
  if (state.backend === "webgpu" && "gpu" in navigator) {
    try {
      return { session: await ort.InferenceSession.create(bytes, opts(["webgpu", "wasm"])), used: "WebGPU" };
    } catch (e) {
      console.warn("WebGPU session failed, falling back to WebAssembly", e);
      toast("WebGPU → WebAssembly");
    }
  }
  return { session: await ort.InferenceSession.create(bytes, opts(["wasm"])), used: `WASM×${threads()}` };
}

async function loadModel(m, fileBytes = null, fileName = null) {
  if (state.loading) return;
  state.loading = true;
  ui.start.disabled = true;
  try {
    if (state.runner) {
      await state.runner.session.release?.();
      state.runner = null;
      state.runnerModel = null;
    }
    let bytes = fileBytes;
    if (!bytes) {
      const s = await sourceOf(m);
      const titles = { downloading: "load.downloading", cached: "load.cached", verifying: "load.verifying" };
      showLoading(`${t("load.downloading")} — ${m.display_name}`, 0, state.sizes[m.name]);
      bytes = await fetchModel(s.url, {
        sha256: s.kind === "url" ? m.sha256 : null,
        onProgress: (got, total) => showLoading(`${t("load.downloading")} — ${m.display_name}`, got, total),
        onStatus: (st) => showLoading(`${t(titles[st])} — ${m.display_name}`),
      });
    }
    showLoading(`${t("load.session")} — ${m.display_name}`, bytes.byteLength, bytes.byteLength);
    const { session, used } = await createSession(bytes);
    state.runner = createRunner(state.ort, session, m, { labels: state.catalog.labels, classnames: state.classnames });
    state.runnerModel = m;
    state.backendUsed = used;
    state.last = null;
    state.fps = 0;
    ui.hudModel.hidden = false;
    ui.hudModel.textContent = `${m.display_name} · ${used}`;
    ui.hudPerf.hidden = true;
    setupTuning(m);
    ui.loading.hidden = true;
    ui.empty.hidden = true;
    toast(`✓ ${m.display_name} — ${t("load.ready")}${fileName ? ` (${fileName})` : ""}`, { ms: 1800 });
    state.loading = false;
    if (!state.source) startSample();
    else if (state.source === "image") processImage();
    if (window.innerWidth < 900) ui.viewer.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    console.error(e);
    ui.loading.hidden = true;
    if (!state.source) ui.empty.hidden = false;
    const msg = String(e.message ?? e);
    const hint = fileBytes && /DOUBLE|double|Cast\(/.test(msg) ? `\n${t("err.float64")}` : "";
    toast(`${t("load.failed")}: ${m.display_name}\n${msg}${hint}`, { error: true });
  } finally {
    state.loading = false;
    ui.start.disabled = false;
    renderModels();
    updateEnv();
  }
}

function setupTuning(m) {
  const thr = m.settings.score_thr;
  ui.thrWrap.hidden = thr === undefined;
  if (thr !== undefined) {
    ui.thr.value = thr;
    ui.thrVal.textContent = Number(thr).toFixed(2);
  }
  ui.blendWrap.hidden = !["depth_estimation", "background_removal"].includes(m.task);
}

// --- inputs -----------------------------------------------------------------------

function markSource(kind) {
  state.source = kind;
  ui.srcSample.classList.toggle("active", kind === "sample");
  ui.srcCamera.classList.toggle("active", kind === "camera");
  ui.srcMedia.classList.toggle("active", kind === "image" || kind === "media-video");
  ui.flip.hidden = kind !== "camera";
  ui.pause.hidden = kind === "image" || !kind;
  ui.empty.hidden = true;
}

function stopCamera() {
  state.stream?.getTracks().forEach((tr) => tr.stop());
  state.stream = null;
}

function useVideo(kind, setup) {
  stopCamera();
  state.runner?.reset?.();
  const v = ui.video;
  v.pause();
  v.srcObject = null;
  v.removeAttribute("src");
  setup(v);
  markSource(kind);
  setPaused(false);
  v.play().catch((e) => toast(e.message, { error: true }));
  requestAnimationFrame(loop);
}

function startSample() {
  useVideo("sample", (v) => { v.src = SAMPLE_VIDEO; });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    useVideo("camera", (v) => { v.srcObject = stream; });
    state.stream = stream;
  } catch (e) {
    toast(t("err.camera", { msg: e.message }), { error: true });
  }
}

function openMedia(file) {
  if (file.type.startsWith("video/")) {
    useVideo("media-video", (v) => { v.src = URL.createObjectURL(file); });
    return;
  }
  stopCamera();
  ui.video.pause();
  const img = new Image();
  img.onload = () => {
    state.runner?.reset?.();
    state.image = img;
    markSource("image");
    processImage();
  };
  img.onerror = () => toast(t("err.image"), { error: true });
  img.src = URL.createObjectURL(file);
}

function setPaused(p) {
  state.paused = p;
  ui.pause.textContent = p ? "▶" : "⏸";
  ui.pause.title = t(p ? "btn.resume" : "btn.pause");
  if (state.source && state.source !== "image") {
    if (p) ui.video.pause(); else ui.video.play().catch(() => {});
  }
}

// --- inference loop -----------------------------------------------------------------

function grabFrame(el, W, H) {
  const f = state.frame;
  if (f.width !== W || f.height !== H) { f.width = W; f.height = H; }
  f.getContext("2d").drawImage(el, 0, 0, W, H);
  return f;
}

function fitViewer(W, H) {
  if (ui.view.width !== W || ui.view.height !== H) {
    ui.view.width = W;
    ui.view.height = H;
    ui.viewer.style.aspectRatio = `${W} / ${H}`;
  }
}

function redraw() {
  const l = state.last;
  if (!l) return;
  viewCtx.drawImage(l.frame, 0, 0);
  drawResult(viewCtx, l.frame, l.result, l.W, l.H, state.catalog.labels, { blend: Number(ui.blend.value) });
}

async function step(el, W, H) {
  const frame = grabFrame(el, W, H);
  fitViewer(W, H);
  if (!state.runner || state.loading) {
    viewCtx.drawImage(frame, 0, 0);
    return;
  }
  const t0 = performance.now();
  let out;
  try {
    out = await state.runner.run(frame, W, H);
  } catch (e) {
    console.error(e);
    toast(t("err.infer", { msg: e.message ?? e }), { error: true });
    state.runner = null;
    state.runnerModel = null;
    renderModels();
    return;
  }
  state.last = { result: out.result, W, H, frame };
  window.mlmcLast = out.result; // for automated checks (see web/README.md)
  redraw();
  const total = performance.now() - t0;
  state.fps = state.fps ? 0.85 * state.fps + 0.15 * (1000 / total) : 1000 / total;
  ui.hudPerf.hidden = false;
  ui.hudPerf.textContent = `${out.ms.infer.toFixed(0)} ms`
    + (state.source === "image" ? "" : ` · ${state.fps.toFixed(1)} ${t("perf.fps")}`);
  showResults(out.result);
}

function showResults(res) {
  ui.results.innerHTML = "";
  const tag = (text) => {
    const s = document.createElement("span");
    s.className = "tag";
    s.textContent = text;
    ui.results.append(s);
  };
  switch (res.kind) {
    case "classes":
      for (const c of res.items) {
        const row = document.createElement("div");
        row.className = "cls";
        row.innerHTML = `<span></span><span class="meter"><div style="width:${(100 * c.score).toFixed(1)}%"></div></span><span class="mono">${(100 * c.score).toFixed(1)}%</span>`;
        row.firstChild.textContent = c.name;
        ui.results.append(row);
      }
      break;
    case "boxes": {
      if (!res.items.length) { tag(t("res.none")); break; }
      const n = {};
      for (const d of res.items) n[d.label] = (n[d.label] || 0) + 1;
      for (const [k, v] of Object.entries(n).sort((a, b) => b[1] - a[1])) tag(`${k} × ${v}`);
      break;
    }
    case "faces": tag(t("res.faces", { n: res.items.length })); break;
    case "poses": tag(t("res.persons", { n: res.items.length })); break;
    case "depth":
      tag(res.metric ? t("res.metricDepth", { m: quantile(res.values.filter(Number.isFinite), 0.5).toFixed(2) }) : t("res.relDepth"));
      break;
    case "alpha": tag(t("res.alpha")); break;
    default:
  }
}

async function processImage() {
  if (state.source !== "image" || state.busy || !state.image) return;
  state.busy = true;
  await step(state.image, state.image.naturalWidth, state.image.naturalHeight);
  state.busy = false;
}

async function loop() {
  if (!state.source || state.source === "image") return;
  const v = ui.video;
  if (!state.paused && !state.busy && v.readyState >= 2 && v.videoWidth) {
    state.busy = true;
    await step(v, v.videoWidth, v.videoHeight);
    state.busy = false;
  }
  requestAnimationFrame(loop);
}

// --- viewer actions -------------------------------------------------------------------

function snapshot() {
  ui.view.toBlob((blob) => {
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `mlmc-${state.runnerModel?.name ?? "frame"}-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, "image/png");
}

function toggleFullscreen() {
  if (document.fullscreenElement) { document.exitFullscreen(); return; }
  if (ui.viewer.classList.contains("immersive")) { ui.viewer.classList.remove("immersive"); return; }
  if (ui.viewer.requestFullscreen) {
    ui.viewer.requestFullscreen().catch(() => ui.viewer.classList.add("immersive"));
  } else {
    ui.viewer.classList.add("immersive"); // iPhone Safari: no element fullscreen
  }
}

// --- settings ---------------------------------------------------------------------------

async function updateEnv() {
  const usage = await cacheUsage();
  ui.env.textContent = `onnxruntime-web ${ORT_VERSION} · ${threads()} thread(s)`
    + `${self.crossOriginIsolated ? "" : " (not cross-origin isolated)"} · ${navigator.hardwareConcurrency ?? "?"} CPUs`
    + (usage != null ? ` · ${(usage / 1e6).toFixed(0)} MB stored` : "");
}

function applyLang() {
  applyStatic();
  ui.lang.textContent = getLang() === "ja" ? "English" : "日本語";
  ui.noWebgpu.textContent = "gpu" in navigator ? "" : `— ${t("set.noWebgpu")}`;
  if (state.catalog) {
    renderTasks();
    renderModels();
    if (state.last) showResults(state.last.result);
  }
  setPaused(state.paused);
}

function bind() {
  ui.lang.onclick = () => { setLang(getLang() === "ja" ? "en" : "ja"); applyLang(); };
  ui.openSettings.onclick = () => {
    for (const r of document.querySelectorAll("input[name=backend]")) r.checked = r.value === state.backend;
    updateEnv();
    ui.settings.showModal();
  };
  for (const r of document.querySelectorAll("input[name=backend]")) {
    if (r.value === "webgpu" && !("gpu" in navigator)) r.disabled = true;
    r.onchange = () => {
      state.backend = r.value;
      localStorage.setItem("mlmc-backend", r.value);
      if (state.runnerModel) loadModel(state.runnerModel);
    };
  }
  ui.clearCache.onclick = async () => {
    await clearCache();
    updateEnv();
    renderModels();
  };
  ui.start.onclick = () => state.selected && selectModel(state.selected);
  ui.onnxFile.onchange = async () => {
    const f = ui.onnxFile.files[0];
    ui.onnxFile.value = "";
    if (!f) return;
    showLoading(f.name);
    loadModel(state.selected, new Uint8Array(await f.arrayBuffer()), f.name);
  };
  ui.srcSample.onclick = startSample;
  ui.srcCamera.onclick = startCamera;
  ui.mediaFile.onchange = () => {
    const f = ui.mediaFile.files[0];
    ui.mediaFile.value = "";
    if (f) openMedia(f);
  };
  ui.flip.onclick = () => {
    state.facing = state.facing === "environment" ? "user" : "environment";
    startCamera();
  };
  ui.pause.onclick = () => setPaused(!state.paused);
  ui.snapshot.onclick = snapshot;
  ui.fullscreen.onclick = toggleFullscreen;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") ui.viewer.classList.remove("immersive");
    if (e.key === " " && e.target === document.body && state.source && state.source !== "image") {
      e.preventDefault();
      setPaused(!state.paused);
    }
  });
  ui.thr.oninput = () => {
    const v = Number(ui.thr.value);
    ui.thrVal.textContent = v.toFixed(2);
    if (state.runner) state.runner.s = { ...state.runner.s, score_thr: v };
    if (state.source === "image") processImage();
  };
  ui.blend.oninput = redraw;
  ui.view.onclick = (e) => {
    const l = state.last;
    if (!l) return;
    const r = ui.view.getBoundingClientRect();
    // object-fit: contain — map the click into the drawn picture
    const k = Math.min(r.width / l.W, r.height / l.H);
    const x = (e.clientX - r.left - (r.width - l.W * k) / 2) / k;
    const y = (e.clientY - r.top - (r.height - l.H * k) / 2) / k;
    const d = depthAt(l.result, x, y, l.W, l.H);
    if (d != null) toast(t("res.depthAt", { d: d.toFixed(2) }), { ms: 2000 });
  };
  window.addEventListener("hashchange", () => {
    const m = byName(new URLSearchParams(location.hash.slice(1)).get("model"));
    if (m && m.name !== state.selected?.name) { state.task = m.task; renderTasks(); selectModel(m); }
  });
}

async function main() {
  bind();
  applyLang();
  try {
    const [cat, names] = await Promise.all([
      fetch("catalog.json").then((r) => r.json()),
      fetch("data/imagenet_classnames.txt").then((r) => r.text()),
    ]);
    state.catalog = cat;
    state.classnames = names.split("\n");
  } catch (e) {
    toast(`catalog.json: ${e.message}. Serve the repository over http (python -m http.server).`, { error: true, ms: 0 });
    return;
  }
  const wanted = new URLSearchParams(location.hash.slice(1)).get("model") || localStorage.getItem("mlmc-model");
  let m = byName(wanted);
  if (!m) {
    for (const n of DEFAULT_MODELS) {
      const c = byName(n);
      if (c && (await sourceOf(c)).kind !== "file") { m = c; break; }
    }
  }
  m ??= state.catalog.models[0];
  state.selected = m;
  state.task = m.task;
  renderTasks();
  renderModels();
  applyLang();
  updateEnv();
  // show the first frame of the sample behind the start card
  ui.video.src = SAMPLE_VIDEO;
  ui.video.addEventListener("loadeddata", () => {
    if (!state.source) step(ui.video, ui.video.videoWidth, ui.video.videoHeight);
  }, { once: true });
}

main();
