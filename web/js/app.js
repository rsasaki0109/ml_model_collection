// In-browser demo: pick a model from catalog.json (generated from model.yaml
// by tools/build_web_catalog.py), load it into ONNX Runtime Web, run it on a
// sample video, the camera or a local photo / video. Compare mode runs two
// models (slots A and B) on the same frame, side by side.

import { createRunner } from "./runners.js";
import { initBench } from "./bench.js";
import { classAt, depthAt, drawResult } from "./render.js";
import { open3d, plyBlob } from "./view3d.js";
import { createRecipe, recipeEntries } from "./recipes.js";
import { recordFormat, startRecording } from "./record.js";
import { labelColor, quantile } from "./imgproc.js";
import { applyStatic, getLang, setLang, t } from "./i18n.js";
import {
  cacheRuntime, cacheUsage, clearCache, exists, externalData, fetchExtras, fetchModel, isCached, modelCacheStats, modelCached, modelSize,
  offlineState,
} from "./loader.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const SAMPLE_VIDEO = "../assets/demo.mp4";
// files ONNX Runtime Web loads (cached for offline use; the service worker also caches whatever it fetches)
// WebAssembly: the plain build (half the download of the WebGPU one, no asyncify), run in ONNX
// Runtime's own worker so the page stays responsive. WebGPU: its build, on the page's thread.
const RUNTIME = {
  wasm: ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"],
  webgpu: ["ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"],
};
const runtimeFiles = () => [...new Set([...RUNTIME.wasm, ...(state.backend === "webgpu" ? RUNTIME.webgpu : [])])];
const PROXY = new URLSearchParams(location.search).get("proxy") !== "0"; // ?proxy=0: inference on the page's thread
const REPO = "https://github.com/rsasaki0109/ml_model_collection/tree/main/";
const TASKS = [
  ["pipeline", "🧪"], ["object_detection", "🚗"], ["face_detection", "🙂"], ["pose_estimation", "🕺"],
  ["image_classification", "🏷️"], ["depth_estimation", "🌊"], ["background_removal", "✂️"], ["ocr", "🔤"],
  ["segmentation", "👆"], ["semantic_segmentation", "🧩"], ["super_resolution", "🔍"], ["wholebody_pose", "🤸"],
];
const DEFAULT_MODELS = ["dfine_n", "mobilenetv4_conv_small", "yunet_n"];
const SLOT_NAMES = ["A", "B"];
const SLOT_COLORS = ["#5b8cff", "#f472b6"];

const $ = (id) => document.getElementById(id);
const ui = {
  lang: $("lang"), openSettings: $("open-settings"), settings: $("settings"), noWebgpu: $("no-webgpu"),
  viewer: $("viewer"), view: $("view"), hudModel: $("hud-model"), hudPerf: $("hud-perf"),
  empty: $("empty"), start: $("start"), loading: $("loading"), loadingTitle: $("loading-title"),
  loadingBar: $("loading-bar"), loadingDetail: $("loading-detail"), toast: $("toast"),
  pause: $("pause"), flip: $("flip"), record: $("record"), recChip: $("rec-chip"), snapshot: $("snapshot"), fullscreen: $("fullscreen"),
  srcSample: $("src-sample"), srcCamera: $("src-camera"), srcMedia: $("src-media"), mediaFile: $("media-file"),
  thrList: $("thr-list"), blendWrap: $("blend-wrap"), blend: $("blend"),
  results: $("results"), tasks: $("tasks"), models: $("models"), onnxFile: $("onnx-file"),
  compare: $("compare"), slots: $("slots"),
  env: $("env"), clearCache: $("clear-cache"), video: $("video"), openBench: $("open-bench"),
  offlineChip: $("offline-chip"), install: $("install"), offStatus: $("off-status"), offPrepare: $("off-prepare"),
  offInstall: $("off-install"), offIos: $("off-ios"),
};
const viewCtx = ui.view.getContext("2d");

const newSlot = () => ({ model: null, runner: null, used: null, out: null });
const state = {
  catalog: null, classnames: null,
  task: null,
  selected: [null, null],          // model chosen per slot (catalog entries)
  slots: [newSlot(), newSlot()],   // loaded runners per slot
  compare: false, focus: 0,        // compare mode; slot a card tap fills
  busy: false, loading: false,
  source: null,                    // "sample" | "camera" | "media-video" | "image"
  image: null,
  frame: document.createElement("canvas"),
  facing: "environment", stream: null, paused: false,
  last: null,                      // {W, H, frame, layout}
  fps: 0,
  sources: {},                     // model name -> {kind, url}
  sizes: {},                       // model name -> bytes | null
  backend: localStorage.getItem("mlmc-backend") || "wasm",
  samLabel: 1,
  d3Color: "class",                // pipeline 3D view: colour points by "photo" or "class"
  srView: { split: 0.5, zoom: 1, cx: 0.5, cy: 0.5 }, // super-resolution comparison view                     // promptable segmentation: label of the next tap (1 include, 0 exclude)
};

const byName = (n) => state.catalog.models.find((m) => m.name === n);
const mb = (n) => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
const threads = () => (self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);
const activeSlots = () => (state.compare ? [0, 1] : [0]);
const loadedSlots = () => activeSlots().filter((i) => state.slots[i].runner);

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
  if (m.recipe) return { kind: "recipe" };
  let s = { kind: "file" };
  if (m.url) s = { kind: "url", url: m.url };
  else if (m.site_path && (await isCached(m.site_path) || await exists(m.site_path))) s = { kind: "site", url: m.site_path };
  else if (m.site_path && !navigator.onLine) return { kind: "site", url: m.site_path }; // unknown until online: don't remember
  state.sources[m.name] = s;
  return s;
}

/** Models a model loads too (DWPose: its person detector), as catalog entries. */
const requiredModels = (m) => (m.requires || []).map(byName).filter(Boolean);

/** ``m`` and the models it requires (a recipe has no file of its own). */
const filesOf = (m) => {
  const out = [];
  const add = (x) => {
    if (out.includes(x)) return;
    if (!x.recipe) out.push(x);
    requiredModels(x).forEach(add); // a recipe's models may need others (DWPose: its person detector)
  };
  add(m);
  return out;
}

/** True if every file of ``m`` and of the models it requires is cached. */
async function cachedAll(m) {
  for (const x of filesOf(m)) if (!(await modelCached(x, (await sourceOf(x)).url))) return false;
  return true;
}

/** Download size of ``m`` and of the models it requires (null if unknown). */
async function sizeAll(m) {
  let n = 0;
  for (const x of filesOf(m)) {
    const b = await modelSize(x, (await sourceOf(x)).url);
    if (b == null) return n || null;
    n += b;
  }
  return n;
}

/** Bytes of catalog model ``name`` (download / cache / SHA-256 as the model cards). */
async function modelBytes(name, onProgress = null) {
  const am = byName(name);
  if (!am) throw new Error(`unknown model '${name}'`);
  const s = await sourceOf(am);
  if (s.kind === "file") throw new Error(`${am.display_name}: no ONNX file available`);
  return { model: am, bytes: await fetchModel(s.url, { sha256: s.kind === "url" ? am.sha256 : null, onProgress }) };
}

function sourceLabel(s) {
  if (s.kind === "url") return `⬇ ${t("src.url", { host: new URL(s.url).hostname })}`;
  if (s.kind === "site") return `📦 ${t("src.site")}`;
  if (s.kind === "recipe") return `🧪 ${t("src.recipe")}`;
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

function renderSlots() {
  ui.compare.classList.toggle("active", state.compare);
  ui.compare.setAttribute("aria-pressed", String(state.compare));
  ui.slots.hidden = !state.compare;
  ui.slots.innerHTML = "";
  if (!state.compare) return;
  SLOT_NAMES.forEach((name, i) => {
    const b = document.createElement("button");
    b.className = "slot";
    b.classList.toggle("focus", state.focus === i);
    b.style.setProperty("--slot", SLOT_COLORS[i]);
    const m = state.selected[i];
    b.innerHTML = "<b></b><span></span>";
    b.firstChild.textContent = name;
    b.lastChild.textContent = m ? m.display_name : t("cmp.empty");
    b.onclick = () => { state.focus = i; renderSlots(); if (m) { state.task = m.task; renderTasks(); renderModels(); } };
    ui.slots.append(b);
  });
  const hint = document.createElement("small");
  hint.className = "muted";
  hint.textContent = t("cmp.hint", { s: SLOT_NAMES[state.focus] });
  ui.slots.append(hint);
}

function renderModels() {
  ui.models.innerHTML = "";
  for (const m of state.catalog.models.filter((x) => x.task === state.task)) {
    const card = document.createElement("button");
    card.className = "model-card";
    const inSlots = activeSlots().filter((i) => state.selected[i]?.name === m.name);
    card.classList.toggle("active", inSlots.length > 0);
    if (inSlots.length) card.style.setProperty("--slot", SLOT_COLORS[inSlots[0]]);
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
    card.querySelector(".name").textContent = (state.compare && inSlots.length ? `${inSlots.map((i) => SLOT_NAMES[i]).join("+")} · ` : "") + m.display_name;
    card.querySelector(".summary").textContent = m.summary;
    const more = card.querySelector(".more");
    more.href = REPO + m.page;
    more.textContent = `${t("model.page")} ↗`;
    more.onclick = (e) => e.stopPropagation();
    if (m.license_file) { // license text shipped with the weights (non-commercial terms)
      const lic = document.createElement("a");
      lic.className = "more";
      lic.target = "_blank";
      lic.rel = "noopener";
      lic.href = m.license_file;
      lic.textContent = `${t("model.license")} ↗`;
      lic.onclick = (e) => e.stopPropagation();
      more.after(lic);
    }
    if (inSlots.some((i) => state.slots[i].model?.name === m.name)) card.querySelector(".state").textContent = `● ${t("load.ready")}`;
    card.onclick = () => selectModel(m, state.compare ? state.focus : 0);
    ui.models.append(card);
    decorateCard(card, m);
  }
}

async function decorateCard(card, m) {
  const s = await sourceOf(m);
  card.querySelector(".src").textContent = sourceLabel(s);
  if (s.kind === "file") {
    const h = card.querySelector(".hint");
    h.hidden = false;
    h.textContent = t("src.fileHint", { name: m.name, path: `${m.page}/weights/${m.file}` });
    return;
  }
  if (await cachedAll(m)) {
    const c = card.querySelector(".cached");
    c.hidden = false;
    c.textContent = `✓ ${t("badge.cached")}`;
  } else if (!navigator.onLine) {
    card.classList.add("unavailable");
    const h = card.querySelector(".hint");
    h.hidden = false;
    h.textContent = t("off.needsNet");
    return;
  }
  if (!(m.name in state.sizes)) state.sizes[m.name] = await sizeAll(m);
  if (state.sizes[m.name]) {
    const z = card.querySelector(".size");
    z.hidden = false;
    z.textContent = mb(state.sizes[m.name]);
  }
}

function updateHash() {
  const a = state.selected[0], b = state.selected[1];
  const h = new URLSearchParams();
  if (a) h.set("model", a.name);
  if (state.compare && b) h.set("vs", b.name);
  history.replaceState(null, "", `#${h}`);
  if (a) localStorage.setItem("mlmc-model", a.name);
}

let fileSlot = 0;
async function selectModel(m, slot) {
  close3d();
  state.selected[slot] = m;
  updateHash();
  renderSlots();
  renderModels();
  const s = await sourceOf(m);
  if (s.kind === "file") { fileSlot = slot; ui.onnxFile.click(); return; }
  if (!navigator.onLine && !(await cachedAll(m))) { toast(t("off.notSaved", { name: m.display_name }), { error: true }); return; }
  loadModel(m, slot);
}

function setCompare(on) {
  close3d();
  stopRecording(); // the canvas changes size
  state.compare = on;
  if (on) {
    state.focus = state.selected[1] ? 0 : 1;
    if (state.selected[1] && !state.slots[1].runner) loadModel(state.selected[1], 1);
  } else {
    releaseSlot(1);
    state.focus = 0;
  }
  state.fps = 0;
  updateHash();
  renderSlots();
  renderModels();
  setupTuning();
  if (state.source === "image") processImage();
}

// --- ONNX Runtime ------------------------------------------------------------------

/**
 * ONNX Runtime for a backend ("wasm" | "webgpu"): two separate builds, loaded on first use.
 * A session's tensors must come from the build that made it (createSession returns it).
 */
const ortBuilds = {};
function loadOrt(backend = "wasm") {
  ortBuilds[backend] ??= (async () => {
    const ort = await import(`${ORT_BASE}${RUNTIME[backend][0]}`);
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = threads();
    ort.env.wasm.proxy = backend === "wasm" && PROXY;
    ort.env.logLevel = "error";
    return ort;
  })();
  return ortBuilds[backend];
}

/** ``externalData``: [{path, data}] for graphs whose weights are in a separate file (SAM 2). */
async function createSession(bytes, ext) {
  const opts = (eps) => ({ executionProviders: eps, graphOptimizationLevel: "all", logSeverityLevel: 3, externalData: ext });
  if (state.backend === "webgpu" && "gpu" in navigator) {
    try {
      const ort = await loadOrt("webgpu");
      return { ort, session: await ort.InferenceSession.create(bytes, opts(["webgpu", "wasm"])), used: "WebGPU" };
    } catch (e) {
      console.warn("WebGPU session failed, falling back to WebAssembly", e);
      toast("WebGPU → WebAssembly");
    }
  }
  const ort = await loadOrt("wasm");
  // the worker gets a copy: keep the page's bytes (the benchmark and reloads reuse them)
  return { ort, session: await ort.InferenceSession.create(PROXY ? bytes.slice() : bytes, opts(["wasm"])), used: `WASM×${threads()}` };
}

function releaseSlot(i) {
  const s = state.slots[i];
  s.runner?.release?.();
  s.runner?.session?.release?.();
  state.slots[i] = newSlot();
}

async function loadModel(m, slot = 0, fileBytes = null, fileName = null) {
  if (state.loading) return;
  state.loading = true;
  ui.start.disabled = true;
  try {
    releaseSlot(slot);
    let bytes = fileBytes;
    const tag = state.compare ? `${SLOT_NAMES[slot]} · ${m.display_name}` : m.display_name;
    if (!bytes && !m.recipe) {
      const s = await sourceOf(m);
      const titles = { downloading: "load.downloading", cached: "load.cached", verifying: "load.verifying", retrying: "load.retrying" };
      showLoading(`${t("load.downloading")} — ${tag}`, 0, state.sizes[m.name]);
      bytes = await fetchModel(s.url, {
        sha256: s.kind === "url" ? m.sha256 : null,
        onProgress: (got, total) => showLoading(`${t("load.downloading")} — ${tag}`, got, total),
        onStatus: (st) => showLoading(`${t(titles[st])} — ${tag}`),
      });
    }
    const files = m.extra_files ? await fetchExtras(m, {
      onProgress: (name, got, total) => showLoading(`${t("load.downloading")} — ${tag} (${name})`, got, total),
    }) : {};
    const ctx = { labels: state.catalog.labels, classnames: state.classnames };
    let runner, used;
    if (m.recipe) { // a chain of catalog models: each stage is loaded by runner.init below
      runner = createRecipe(m, ctx);
    } else {
      showLoading(`${t("load.session")} — ${tag}`, bytes.byteLength, bytes.byteLength);
      const s = await createSession(bytes, fileBytes ? undefined : externalData(files, m.file));
      used = s.used;
      runner = createRunner(s.ort, s.session, m, ctx);
    }
    const initCtx = {
      files,
      createSession: async (b, name) => (await createSession(b, externalData(files, name))).session,
      // another catalog model this one runs (DWPose: D-FINE-N person boxes; a recipe: its stages),
      // initialised in turn (a recipe stage may load its own: DWPose in the rep counter)
      loadModel: async (name, settings = {}) => {
        const { model, bytes: b } = await modelBytes(name, (got, total) => showLoading(`${t("load.downloading")} — ${tag} (${name})`, got, total));
        showLoading(`${t("load.session")} — ${tag} (${name})`, b.byteLength, b.byteLength);
        const { ort: o, session: ss, used: u } = await createSession(b);
        used ??= u;
        const r = createRunner(o, ss, { ...model, settings: { ...model.settings, ...settings } }, { labels: state.catalog.labels, classnames: state.classnames });
        if (r.init) await r.init({ ...initCtx, files: {} });
        return r;
      },
    };
    if (runner.init) await runner.init(initCtx);
    if (state.slots[slot].runner) releaseSlot(slot);
    state.slots[slot] = { model: m, runner, used, out: null };
    // comparing trackers: start both from the same frame
    if (state.compare && m.runner === "people_count") for (const r of countRunners()) r.reset();
    state.fps = 0;
    setupTuning();
    ui.loading.hidden = true;
    ui.empty.hidden = true;
    toast(`✓ ${tag} — ${t("load.ready")}${fileName ? ` (${fileName})` : ""}`, { ms: 1800 });
    state.loading = false;
    // compare mode: load the other slot too if it is chosen but not loaded yet
    const next = activeSlots().find((i) => state.selected[i] && !state.slots[i].runner);
    if (next !== undefined) setTimeout(() => selectModel(state.selected[next], next));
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

/** One score-threshold slider per loaded slot whose model has one (defaults from the catalog). */
function setupTuning() {
  ui.thrList.innerHTML = "";
  for (const i of loadedSlots()) {
    const r = state.slots[i].runner;
    if (r.s.score_thr === undefined) continue;
    const row = document.createElement("label");
    row.innerHTML = `<span></span> <input type="range" min="0.05" max="0.95" step="0.05"><output class="mono"></output>`;
    row.firstChild.textContent = t("tune.threshold") + (state.compare ? ` ${SLOT_NAMES[i]}` : "");
    const input = row.querySelector("input"), out = row.querySelector("output");
    if (state.compare) input.style.accentColor = SLOT_COLORS[i];
    input.value = r.s.score_thr;
    out.textContent = Number(r.s.score_thr).toFixed(2);
    input.oninput = () => {
      const v = Number(input.value);
      out.textContent = v.toFixed(2);
      r.s = { ...r.s, score_thr: v };
      if (state.source === "image") processImage();
    };
    ui.thrList.append(row);
  }
  const models = loadedSlots().map((i) => state.slots[i].model);
  ui.blendWrap.hidden = !models.some((m) => ["depth_estimation", "background_removal", "semantic_segmentation"].includes(m.task)
    || m.runner === "labeled_3d");
}

// --- inputs -----------------------------------------------------------------------

function markSource(kind) {
  state.source = kind;
  ui.srcSample.classList.toggle("active", kind === "sample");
  ui.srcCamera.classList.toggle("active", kind === "camera");
  ui.srcMedia.classList.toggle("active", kind === "image" || kind === "media-video");
  ui.flip.hidden = kind !== "camera";
  ui.pause.hidden = kind === "image" || !kind;
  stopRecording();
  ui.record.hidden = kind === "image" || !kind || !recordFormat();
  ui.empty.hidden = true;
}

function stopCamera() {
  state.stream?.getTracks().forEach((tr) => tr.stop());
  state.stream = null;
}

function resetRunners() {
  for (const s of state.slots) s.runner?.reset?.();
}

function useVideo(kind, setup) {
  stopCamera();
  resetRunners();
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
    resetRunners();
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

// --- drawing ------------------------------------------------------------------------

/** Panel offsets for the active slots: side by side or stacked, whichever fills the viewer better. */
function layoutFor(W, H) {
  if (!state.compare) return { cw: W, ch: H, panels: [[0, 0]] };
  const box = ui.viewer.parentElement.getBoundingClientRect();
  const target = box.width / Math.max(1, Math.min(window.innerHeight * (window.innerWidth < 900 ? 0.58 : 0.72), box.width * 2));
  const side = Math.abs(Math.log((2 * W / H) / target)) <= Math.abs(Math.log((W / (2 * H)) / target));
  return side ? { cw: 2 * W, ch: H, panels: [[0, 0], [W, 0]] } : { cw: W, ch: 2 * H, panels: [[0, 0], [0, H]] };
}

function fitViewer(cw, ch) {
  if (ui.view.width !== cw || ui.view.height !== ch) {
    ui.view.width = cw;
    ui.view.height = ch;
    ui.viewer.style.aspectRatio = `${cw} / ${ch}`;
  }
}

function panelLabel(text, x, y, color, W, H) {
  const fs = Math.max(12, Math.round(Math.max(W, H) / 45));
  viewCtx.font = `700 ${fs}px system-ui, sans-serif`;
  const w = viewCtx.measureText(text).width + fs;
  viewCtx.fillStyle = "rgba(10,13,20,.75)";
  viewCtx.fillRect(x + fs * 0.5, y + fs * 0.5, w, fs * 1.6);
  viewCtx.fillStyle = color;
  viewCtx.fillRect(x + fs * 0.5, y + fs * 0.5, fs * 0.3, fs * 1.6);
  viewCtx.fillStyle = "#fff";
  viewCtx.fillText(text, x + fs * 1.1, y + fs * 1.65);
}

function redraw() {
  const l = state.last;
  if (!l) return;
  const { W, H, frame, layout } = l;
  activeSlots().forEach((i, k) => {
    const [ox, oy] = layout.panels[k];
    const slot = state.slots[i];
    viewCtx.save();
    viewCtx.beginPath();
    viewCtx.rect(ox, oy, W, H);
    viewCtx.clip();
    viewCtx.translate(ox, oy);
    viewCtx.drawImage(frame, 0, 0);
    if (slot.out) {
      drawResult(viewCtx, frame, slot.out.result, W, H, state.catalog.labels, {
        blend: Number(ui.blend.value), hint: t("sam.hint"),
        sr: { ...state.srView, left: t("sr.bicubic"), right: slot.model?.display_name ?? "model" },
        repName: slot.out.result.kind === "reps" ? t(`rep.${slot.out.result.exercise}`) : undefined,
      });
    } else if (state.compare) {
      viewCtx.fillStyle = "rgba(5,7,12,.6)";
      viewCtx.fillRect(0, 0, W, H);
    }
    viewCtx.restore();
    if (state.compare) {
      const name = slot.model?.display_name ?? state.selected[i]?.display_name ?? t("cmp.empty");
      const ms = slot.out ? `  ${slot.out.ms.infer.toFixed(0)} ms` : "";
      panelLabel(`${SLOT_NAMES[i]} · ${name}${ms}`, ox, oy, SLOT_COLORS[i], W, H);
    }
  });
  if (state.compare && layout.panels.length === 2) {
    const [x, y] = layout.panels[1];
    viewCtx.fillStyle = "#0b0e14";
    if (x) viewCtx.fillRect(x - 2, 0, 4, H); else viewCtx.fillRect(0, y - 2, W, 4);
  }
}

// --- inference loop -----------------------------------------------------------------

function grabFrame(el, W, H) {
  const f = state.frame;
  if (f.width !== W || f.height !== H) { f.width = W; f.height = H; }
  f.getContext("2d").drawImage(el, 0, 0, W, H);
  f._shared = new Map(); // recipe stages both compare panels run on this frame (recipes.js runParts)
  return f;
}

async function step(el, W, H) {
  const frame = grabFrame(el, W, H);
  const slots = state.loading ? [] : loadedSlots();
  const t0 = performance.now();
  for (const i of activeSlots()) if (!slots.includes(i)) state.slots[i].out = null;
  // Inference runs off the page's thread: the user can switch models or compare mode
  // meanwhile, so each result is kept only if its slot still has the same runner.
  for (const i of slots) {
    const runner = state.slots[i].runner;
    if (!runner) continue;
    try {
      const out = await runner.run(frame, W, H);
      if (state.slots[i].runner === runner) state.slots[i].out = out;
    } catch (e) {
      if (state.slots[i].runner !== runner) continue; // released while it ran
      console.error(e);
      toast(t("err.infer", { msg: e.message ?? e }), { error: true });
      releaseSlot(i);
      renderModels();
      return;
    }
  }
  const layout = layoutFor(W, H); // after the runs: compare mode may have changed
  fitViewer(layout.cw, layout.ch);
  state.last = { W, H, frame, layout };
  ui.view.classList.toggle("promptable", promptSlots().length > 0);
  redraw();
  if (!slots.length || !state.slots[0].out) { ui.hudPerf.hidden = true; return; }
  window.mlmcLast = state.slots[0].out?.result; // for automated checks (see web/README.md)
  window.mlmcLastB = state.slots[1].out?.result;
  window.mlmcLastMs = state.slots[0].out?.ms;
  const total = performance.now() - t0;
  state.fps = state.fps ? 0.85 * state.fps + 0.15 * (1000 / total) : 1000 / total;
  const fps = state.source === "image" ? "" : `${state.fps.toFixed(1)} ${t("perf.fps")}`;
  ui.hudModel.hidden = state.compare;
  ui.hudPerf.parentElement.classList.toggle("right", state.compare);
  if (!state.compare) {
    const s = state.slots[0];
    ui.hudModel.textContent = `${s.model.display_name} · ${s.used}`;
  }
  if (state.view3d && state.slots[0].out?.result.points) state.view3d.update(view3dRes(state.slots[0].out.result));
  ui.hudPerf.hidden = false;
  ui.hudPerf.textContent = state.compare
    ? [state.slots[0].used, fps].filter(Boolean).join(" · ")
    : [`${state.slots[0].out.ms.infer.toFixed(0)} ms`, fps].filter(Boolean).join(" · ");
  showResults();
}

/**
 * People counting controls. On video the results are rebuilt every frame, so the same
 * elements are kept and only updated: a button or slider replaced under the pointer
 * would lose the click or the drag.
 */
const countUi = [];                       // per slot
/** The people-counting runners of the active slots (compare mode keeps their lines in step). */
const countRunners = () => activeSlots().map((i) => state.slots[i].runner).filter((r) => r?.setLine);
function countControls(res, slot) {
  if (!countUi[slot]) {
    const bar = document.createElement("div");
    bar.className = "sam-bar";
    const mode = document.createElement("div");
    mode.className = "sam-mode";
    const axes = ["x", "y"].map((axis) => {
      const b = document.createElement("button");
      b.dataset.axis = axis;
      b.onclick = () => { for (const r of countRunners()) r.setLine(axis, r.s.line_pos); refreshTracks(); };
      mode.append(b);
      return b;
    });
    const lab = document.createElement("label");
    lab.className = "sr-split";
    lab.innerHTML = "<span></span><input type=range min=0.05 max=0.95 step=0.01>";
    const range = lab.lastChild;
    range.oninput = () => { for (const r of countRunners()) r.setLine(r.s.line_axis, Number(range.value)); refreshTracks(); };
    const zero = document.createElement("button");
    zero.className = "count-reset";
    zero.onclick = () => { for (const r of countRunners()) r.reset(); refreshTracks(); };
    // the same counting with the other tracker, side by side
    const cmp = document.createElement("button");
    cmp.className = "count-compare";
    cmp.onclick = () => {
      const other = byName(state.slots[0].model?.name === "recipe_people_count" ? "recipe_people_count_ocsort" : "recipe_people_count");
      if (!other) return;
      state.selected[1] = other;
      setCompare(true);
    };
    bar.append(mode, lab, zero, cmp);
    const tip = document.createElement("p");
    tip.className = "sam-tip muted";
    countUi[slot] = { bar, axes, lab, range, zero, cmp, tip };
  }
  const u = countUi[slot];
  u.axes.forEach((b) => { b.textContent = t(`count.axis.${b.dataset.axis}`); b.classList.toggle("active", res.line.axis === b.dataset.axis); });
  u.lab.firstChild.textContent = t("count.pos");
  if (document.activeElement !== u.range) u.range.value = res.line.pos;
  u.zero.textContent = t("count.reset");
  u.cmp.textContent = t("count.compare");
  u.cmp.hidden = state.compare;
  u.tip.textContent = t(state.source === "image" ? "count.tipImage" : "count.tip");
  return [u.bar, u.tip];
}

/** Rep counter controls: the exercise and a reset (kept across frames, like countControls). */
const repUi = [];
function repControls(res, slot) {
  if (!repUi[slot]) {
    const bar = document.createElement("div");
    bar.className = "sam-bar";
    const mode = document.createElement("div");
    mode.className = "sam-mode";
    const runner = () => state.slots[slot].runner;
    const exs = ["squat", "pushup", "curl"].map((ex) => {
      const b = document.createElement("button");
      b.dataset.ex = ex;
      b.onclick = () => { runner()?.setExercise(ex); refreshTracks(); };
      mode.append(b);
      return b;
    });
    const zero = document.createElement("button");
    zero.className = "rep-reset";
    zero.onclick = () => { runner()?.reset(); refreshTracks(); };
    bar.append(mode, zero);
    const tip = document.createElement("p");
    tip.className = "sam-tip muted";
    repUi[slot] = { bar, exs, zero, tip };
  }
  const u = repUi[slot];
  u.exs.forEach((b) => { b.textContent = t(`rep.${b.dataset.ex}`); b.classList.toggle("active", res.exercise === b.dataset.ex); });
  u.zero.textContent = t("count.reset");
  u.tip.textContent = t(`rep.tip.${res.exercise}`);
  return [u.bar, u.tip];
}

/** People counting: after moving the line or resetting, redraw now (a still photo has no next frame). */
function refreshTracks() {
  if (state.source === "image") processImage();
  else { redraw(); showResults(); }
}

/** Colour chips of the largest classes of a semantic result. */
function legend(stats) {
  return stats.slice(0, 12).map((st) => {
    const s = document.createElement("span");
    s.className = "tag swatch";
    s.style.setProperty("--c", labelColor(st.name));
    s.textContent = `${st.name} ${st.frac < 0.001 ? "<0.1" : (100 * st.frac).toFixed(st.frac < 0.01 ? 1 : 0)}%`;
    return s;
  });
}

/** Pipeline: each stage with its time, the total, and the license of the whole chain. */
function stageRow(stages, m) {
  const row = document.createElement("div");
  row.className = "stages";
  stages.forEach((st, i) => {
    if (i) row.append(Object.assign(document.createElement("span"), { className: "arrow", textContent: "→" }));
    const c = document.createElement("span");
    c.className = "tag stage";
    c.innerHTML = "<span></span> <b class=\"mono\"></b>";
    c.firstChild.textContent = st.shared ? `${st.name} ↺` : st.name;
    if (st.shared) c.title = t("stage.shared");
    c.lastChild.textContent = `${st.ms.toFixed(0)} ms`;
    row.append(c);
  });
  const total = stages.reduce((a, st) => a + st.ms, 0);
  row.append(Object.assign(document.createElement("span"), { className: "tag mono", textContent: `Σ ${total.toFixed(0)} ms` }));
  if (m?.recipe) {
    const lic = document.createElement("span");
    lic.className = `badge ${m.license.weights_category}`;
    lic.textContent = t("recipe.license", { lic: m.license.from.license.weights ?? "unknown", from: m.license.from.display_name });
    row.append(lic);
  }
  return row;
}

function resultNodes(res, model = null) {
  const nodes = [];
  const tag = (text) => {
    const s = document.createElement("span");
    s.className = "tag";
    s.textContent = text;
    nodes.push(s);
  };
  if (res.stages) nodes.push(stageRow(res.stages, model));
  switch (res.kind) {
    case "anonymized": tag(t("res.blurred", { n: res.items.length })); break;
    case "tracks": {
      const c = res.counts, x = res.line.axis === "x";
      tag(t(x ? "count.lr" : "count.ud", { f: c.fwd, b: c.back }));
      tag(t("count.now", { n: res.items.length, seen: c.seen }));
      const slot = Math.max(0, state.slots.findIndex((s) => s.out?.result === res));
      if (!(state.compare && slot === 1)) nodes.push(...countControls(res, slot)); // one set: the lines move together
      break;
    }
    case "reps": {
      tag(t("rep.count", { n: res.reps, ex: t(`rep.${res.exercise}`) }));
      if (res.angle != null) tag(t("rep.angle", { a: Math.round(res.angle) }));
      else tag(t("rep.none"));
      if (res.depths.length) tag(t("rep.depths", { list: res.depths.map((d) => `${d}°`).join(" · ") }));
      const slot = Math.max(0, state.slots.findIndex((s) => s.out?.result === res));
      nodes.push(...repControls(res, slot));
      break;
    }
    case "classes":
      for (const c of res.items) {
        const row = document.createElement("div");
        row.className = "cls";
        row.innerHTML = `<span></span><span class="meter"><div style="width:${(100 * c.score).toFixed(1)}%"></div></span><span class="mono">${(100 * c.score).toFixed(1)}%</span>`;
        row.firstChild.textContent = c.name;
        nodes.push(row);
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
    case "depth": {
      tag(res.metric ? t("res.metricDepth", { m: quantile(res.values.filter(Number.isFinite), 0.5).toFixed(2) }) : t("res.relDepth"));
      if (res.semantic) nodes.push(...legend(res.semantic.stats));
      if (!res.points || state.compare) break;
      const bar = document.createElement("div");
      bar.className = "sam-bar";
      const open = document.createElement("button");
      open.className = "primary view3d-toggle";
      open.textContent = t(state.view3d ? "d3.close" : "d3.open");
      open.onclick = () => toggle3d(res);
      bar.append(open);
      if (res.classRgb) { // pipeline: colour the points by photo or by class
        const mode = document.createElement("div");
        mode.className = "sam-mode";
        for (const c of ["photo", "class"]) {
          const b = document.createElement("button");
          b.textContent = t(`d3.color.${c}`);
          b.dataset.color = c;
          b.classList.toggle("active", state.d3Color === c);
          b.onclick = () => { state.d3Color = c; state.view3d?.update(view3dRes(res)); showResults(); };
          mode.append(b);
        }
        bar.append(mode);
      }
      const ply = document.createElement("button");
      ply.className = "save-ply";
      ply.textContent = t("d3.ply");
      ply.onclick = () => download(plyBlob(res), `mlmc-pointcloud-${Date.now()}.ply`);
      bar.append(ply);
      const tip = document.createElement("p");
      tip.className = "sam-tip muted";
      tip.textContent = t(res.classRgb ? "d3.tipLabeled" : "d3.tip");
      nodes.push(bar, tip);
      break;
    }
    case "alpha": tag(t("res.alpha")); break;
    case "text": {
      if (!res.items.length) { tag(t("res.noText")); break; }
      const list = document.createElement("ol");
      list.className = "ocr-lines";
      for (const it of res.items) {
        const li = document.createElement("li");
        li.innerHTML = "<span></span><small class=\"mono muted\"></small>";
        li.firstChild.textContent = it.text;
        li.lastChild.textContent = it.score.toFixed(2);
        list.append(li);
      }
      const copy = document.createElement("button");
      copy.className = "copy-text";
      copy.textContent = `📋 ${t("res.copyText", { n: res.items.length })}`;
      copy.onclick = async () => {
        const text = res.items.map((it) => it.text).join("\n");
        try { await navigator.clipboard.writeText(text); toast(t("res.copied"), { ms: 1500 }); } catch { prompt(t("res.copyText", { n: res.items.length }), text); }
      };
      nodes.push(list, copy);
      break;
    }
    case "sr": {
      tag(t("sr.size", { a: `${res.lr.width}×${res.lr.height}`, b: `${res.w}×${res.h}` }));
      const bar = document.createElement("div");
      bar.className = "sam-bar";
      const lab = document.createElement("label");
      lab.className = "sr-split";
      lab.innerHTML = "<span></span><input type=range min=0 max=1 step=0.01>";
      lab.firstChild.textContent = t("sr.compare");
      const range = lab.lastChild;
      range.value = state.srView.split;
      range.oninput = () => { state.srView.split = Number(range.value); redraw(); };
      bar.append(lab);
      const zoom = document.createElement("div");
      zoom.className = "sam-mode";
      for (const z of [1, 2, 4]) {
        const b = document.createElement("button");
        b.textContent = `${z}×`;
        b.classList.toggle("active", state.srView.zoom === z);
        b.dataset.zoom = z;
        b.onclick = () => { state.srView.zoom = z; redraw(); showResults(); };
        zoom.append(b);
      }
      bar.append(zoom);
      const save = document.createElement("button");
      save.className = "primary";
      save.textContent = t("sr.save");
      save.onclick = () => saveImage(res, "upscaled");
      bar.append(save);
      const tip = document.createElement("p");
      tip.className = "sam-tip muted";
      tip.textContent = t("sr.tip", { lr: Math.max(res.lr.width, res.lr.height) });
      nodes.push(bar, tip);
      break;
    }
    case "semantic": {
      nodes.push(...legend(res.stats));
      const tip = document.createElement("p");
      tip.className = "sam-tip muted";
      tip.textContent = t("seg.tip");
      nodes.push(tip);
      break;
    }
    case "mask": {
      // no prompt yet: the hint is drawn on the image
      if (res.points.length && !res.area) tag(t("sam.empty"));
      if (res.area) {
        tag(t("sam.score", { s: res.score.toFixed(2) }));
        tag(t("sam.area", { a: (100 * res.area).toFixed(res.area < 0.01 ? 2 : 1) }));
      }
      const bar = document.createElement("div");
      bar.className = "sam-bar";
      const btn = (text, onclick, cls = "") => {
        const b = document.createElement("button");
        b.textContent = text;
        b.className = cls;
        b.onclick = onclick;
        bar.append(b);
        return b;
      };
      const mode = document.createElement("div");
      mode.className = "sam-mode";
      for (const [label, key] of [[1, "sam.include"], [0, "sam.exclude"]]) {
        const b = document.createElement("button");
        b.textContent = t(key);
        b.dataset.label = label;
        b.classList.toggle("active", state.samLabel === label);
        b.onclick = () => { state.samLabel = label; showResults(); };
        mode.append(b);
      }
      bar.append(mode);
      btn(t("sam.undo"), () => editPrompts((r) => r.undo())).disabled = !res.points.length;
      btn(t("sam.clear"), () => editPrompts((r) => r.clear())).disabled = !res.points.length;
      btn(t("sam.save"), () => saveCutout(res), "primary").disabled = !res.area;
      const tip = document.createElement("p");
      tip.className = "sam-tip muted";
      tip.textContent = t("sam.tip");
      nodes.push(bar, tip);
      break;
    }
    default:
  }
  return nodes;
}

function showResults() {
  ui.results.innerHTML = "";
  ui.results.classList.toggle("split", state.compare);
  for (const i of activeSlots()) {
    const s = state.slots[i];
    if (!s.out) continue;
    if (!state.compare) { ui.results.append(...resultNodes(s.out.result, s.model)); continue; }
    const col = document.createElement("div");
    col.className = "res-col";
    col.style.setProperty("--slot", SLOT_COLORS[i]);
    const h = document.createElement("div");
    h.className = "res-head";
    h.textContent = `${SLOT_NAMES[i]} · ${s.model.display_name} — ${s.out.ms.infer.toFixed(0)} ms`;
    const body = document.createElement("div");
    body.className = "res-body";
    body.append(...resultNodes(s.out.result, s.model));
    col.append(h, body);
    ui.results.append(col);
  }
}

async function processImage() {
  if (state.source !== "image" || state.busy || !state.image) return;
  state.busy = true;
  const slow = setTimeout(() => ui.viewer.classList.add("working"), 300);
  try {
    await step(state.image, state.image.naturalWidth, state.image.naturalHeight);
  } finally {
    clearTimeout(slow);
    ui.viewer.classList.remove("working");
    state.busy = false;
  }
}

// --- promptable segmentation (sam.js): taps become prompts ---------------------------------

const promptSlots = () => loadedSlots().filter((i) => state.slots[i].runner.addPoint);

/** Apply ``edit(runner)`` to every promptable slot and re-run their decoders on the shown frame. */
async function editPrompts(edit) {
  const slots = promptSlots();
  if (!slots.length) return false;
  for (const i of slots) edit(state.slots[i].runner);
  while (state.busy) await new Promise((r) => setTimeout(r, 30)); // an encode in progress
  state.busy = true;
  try {
    for (const i of slots) state.slots[i].out = await state.slots[i].runner.decode();
  } catch (e) {
    console.error(e);
    toast(t("err.infer", { msg: e.message ?? e }), { error: true });
  } finally {
    state.busy = false;
  }
  window.mlmcLast = state.slots[0].out?.result;
  window.mlmcLastB = state.slots[1].out?.result;
  window.mlmcLastMs = state.slots[0].out?.ms;
  redraw();
  showResults();
  if (!state.compare && state.slots[0].out) ui.hudPerf.textContent = `${state.slots[0].out.ms.infer.toFixed(0)} ms`;
  return true;
}

// for automated checks: replace the prompts with [[x, y, label], ...] (frame pixels)
window.mlmcPrompt = async (points) => {
  const { W, H } = state.last;
  await editPrompts((r) => { r.clear(); for (const [x, y, l] of points) r.addPoint(x / W, y / H, l); });
  return window.mlmcLast;
};

/** A tap at frame pixel (x, y): pause a video on that frame and add a prompt. */
function promptAt(x, y, label) {
  if (!promptSlots().length || !state.last) return false;
  if (state.source && state.source !== "image" && !state.paused) setPaused(true);
  const { W, H } = state.last;
  editPrompts((r) => r.addPoint(x / W, y / H, label));
  return true;
}

/** RGBA pixels {width, height, data} as a PNG download. */
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

/** Open / close the 3D view of a point-map result over the viewer (video pauses while it is open). */
function toggle3d(res) {
  if (state.view3d) { state.view3d.close(); return; }
  if (state.source && state.source !== "image") setPaused(true);
  try {
    state.view3d = open3d(ui.viewer, view3dRes(res), {
      hint: t(matchMedia("(pointer: coarse)").matches ? "d3.hintTouch" : "d3.hint"),
      onClose: () => { state.view3d = null; window.mlmc3d = null; showResults(); },
    });
  } catch (e) {
    console.error(e);
    toast(t("d3.noGl"), { error: true });
    return;
  }
  window.mlmc3d = state.view3d; // for automated checks
  showResults();
}

function close3d() { state.view3d?.close(); }

/** The result as the 3D view shows it: point colours from the photo, or from the class (pipeline). */
const view3dRes = (res) => (res.classRgb && state.d3Color === "class" ? { ...res, rgb: res.classRgb } : res);

function saveImage(img, what) {
  const c = document.createElement("canvas");
  c.width = img.w ?? img.width;
  c.height = img.h ?? img.height;
  c.getContext("2d").putImageData(new ImageData(img.data, c.width, c.height), 0, 0);
  c.toBlob((blob) => { if (blob) download(blob, `mlmc-${what}-${Date.now()}.png`); }, "image/png");
}

/** The masked object as a transparent PNG, cropped to its box. */
function saveCutout(res) {
  if (!res.mask || !res.box || !state.last) return;
  const { W, H, frame } = state.last;
  const [x1, y1, x2, y2] = res.box.map(Math.round);
  const w = Math.max(1, x2 - x1), h = Math.max(1, y2 - y1);
  const m = document.createElement("canvas");
  m.width = res.w; m.height = res.h;
  const mc = m.getContext("2d"), img = mc.createImageData(res.w, res.h);
  for (let i = 0; i < res.mask.length; i++) img.data[4 * i + 3] = res.mask[i] ? 255 : 0;
  mc.putImageData(img, 0, 0);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.drawImage(frame, x1, y1, w, h, 0, 0, w, h);
  g.globalCompositeOperation = "destination-in";
  g.drawImage(m, 0, 0, res.w, res.h, -x1, -y1, W, H);
  c.toBlob((blob) => {
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `mlmc-cutout-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, "image/png");
}

async function loop() {
  if (!state.source || state.source === "image") return;
  const v = ui.video;
  if (!state.paused && !state.busy && v.readyState >= 2 && v.videoWidth) {
    state.busy = true;
    try {
      await step(v, v.videoWidth, v.videoHeight);
    } catch (e) {
      console.error(e); // keep the loop alive
    } finally {
      state.busy = false;
    }
  }
  requestAnimationFrame(loop);
}

// --- viewer actions -------------------------------------------------------------------

/** Record the viewer (frame + overlays, both panels in compare mode) to a video file. */
let recording = null;
function toggleRecording() {
  if (recording) { stopRecording(); return; }
  try {
    recording = startRecording(ui.view);
  } catch (e) {
    toast(e.message, { error: true });
    return;
  }
  if (state.paused) setPaused(false);
  ui.record.classList.add("rec");
  ui.record.title = t("rec.stop");
  ui.recChip.hidden = false;
  const tick = () => {
    if (!recording) return;
    const s = Math.floor((performance.now() - recording.started) / 1000);
    ui.recChip.textContent = `● ${t("rec.chip")} ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    setTimeout(tick, 250);
  };
  tick();
}
function stopRecording() {
  const r = recording;
  if (!r) return;
  recording = null;
  ui.record.classList.remove("rec");
  ui.record.title = t("rec.start");
  ui.recChip.hidden = true;
  r.stop().then((blob) => {
    if (!blob.size) return;
    const names = loadedSlots().map((i) => state.slots[i].model.name).join("-vs-") || "video";
    window.mlmcRecording = { size: blob.size, type: blob.type }; // for automated checks
    download(blob, `mlmc-${names}-${Date.now()}.${r.ext}`);
    toast(t("rec.saved", { mb: (blob.size / 1e6).toFixed(1) }));
  });
}

function snapshot() {
  ui.view.toBlob((blob) => {
    if (!blob) return;
    const names = loadedSlots().map((i) => state.slots[i].model.name).join("-vs-") || "frame";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `mlmc-${names}-${Date.now()}.png`;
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

/** Which slot panel and frame pixel a click on the canvas hits. */
function hitTest(e) {
  const l = state.last;
  if (!l) return null;
  const r = ui.view.getBoundingClientRect();
  const { cw, ch, panels } = l.layout;
  const k = Math.min(r.width / cw, r.height / ch); // object-fit: contain
  const cx = (e.clientX - r.left - (r.width - cw * k) / 2) / k;
  const cy = (e.clientY - r.top - (r.height - ch * k) / 2) / k;
  const p = panels.findIndex(([ox, oy]) => cx >= ox && cx < ox + l.W && cy >= oy && cy < oy + l.H);
  if (p < 0) return null;
  return { slot: activeSlots()[p], x: cx - panels[p][0], y: cy - panels[p][1] };
}

// --- settings ---------------------------------------------------------------------------

async function updateEnv() {
  const usage = await cacheUsage();
  ui.env.textContent = `onnxruntime-web ${ORT_VERSION} · ${threads()} thread(s)`
    + `${self.crossOriginIsolated ? "" : " (not cross-origin isolated)"} · ${navigator.hardwareConcurrency ?? "?"} CPUs`
    + (usage != null ? ` · ${(usage / 1e6).toFixed(0)} MB stored` : "");
}

// --- offline / install (PWA) ------------------------------------------------------

let installPrompt = null;
const isIos = () => /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
const standalone = () => matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;

async function updateOffline() {
  const runtimeUrls = runtimeFiles().map((f) => ORT_BASE + f);
  const [{ runtime, shell }, models] = await Promise.all([offlineState(runtimeUrls), modelCacheStats()]);
  const sw = !!navigator.serviceWorker?.controller;
  const mark = (ok) => (ok ? "✓" : "—");
  ui.offStatus.textContent = [
    `${t("off.page")} ${mark(sw && shell)}`,
    `${t("off.runtime")} ${mark(runtime)}`,
    t("off.models", { n: models.count, mb: (models.bytes / 1e6).toFixed(0) }),
  ].join(" · ");
  ui.offPrepare.disabled = !sw || !navigator.onLine;
  ui.offPrepare.textContent = t(sw && shell && runtime ? "off.refresh" : "off.prepare");
  ui.offInstall.hidden = !installPrompt;
  ui.install.hidden = !installPrompt || standalone();
  ui.offIos.hidden = !(isIos() && !standalone());
}

async function prepareOffline() {
  ui.offPrepare.disabled = true;
  ui.offStatus.textContent = t("off.preparing");
  try {
    await cacheRuntime(runtimeFiles().map((f) => ORT_BASE + f));
    const reg = await navigator.serviceWorker?.getRegistration();
    await reg?.update(); // refreshes the app shell
    // the page's own files: request them so the service worker stores the current copies
    const files = ["./", "index.html", "style.css", "catalog.json", "manifest.webmanifest", "data/imagenet_classnames.txt",
      "js/app.js", "js/bench.js", "js/i18n.js", "js/imgproc.js", "js/loader.js", "js/ocr.js", "js/render.js", "js/runners.js", "js/sam.js",
      "js/view3d.js", "js/recipes.js", "js/tracker.js", "js/record.js", "js/reps.js", SAMPLE_VIDEO];
    await Promise.all(files.map((f) => fetch(f, { cache: "no-cache" }).catch(() => null)));
    toast(t("off.done"), { ms: 2500 });
  } catch (e) {
    toast(`${t("off.failed")}: ${e.message ?? e}`, { error: true });
  }
  updateOffline();
}

function setOnline() {
  const on = navigator.onLine;
  ui.offlineChip.hidden = on;
  if (state.catalog) renderModels();
  updateOffline();
}

async function install() {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice.catch(() => null);
  installPrompt = null;
  updateOffline();
}

function applyLang() {
  applyStatic();
  ui.lang.textContent = getLang() === "ja" ? "English" : "日本語";
  ui.noWebgpu.textContent = "gpu" in navigator ? "" : `— ${t("set.noWebgpu")}`;
  if (state.catalog) {
    renderTasks();
    renderSlots();
    renderModels();
    if (state.last) { redraw(); showResults(); }
    setupTuning();
  }
  bench?.refresh();
  setPaused(state.paused);
}

function bind() {
  ui.lang.onclick = () => { setLang(getLang() === "ja" ? "en" : "ja"); applyLang(); };
  ui.openSettings.onclick = () => {
    for (const r of document.querySelectorAll("input[name=backend]")) r.checked = r.value === state.backend;
    updateEnv();
    updateOffline();
    ui.settings.showModal();
  };
  for (const r of document.querySelectorAll("input[name=backend]")) {
    if (r.value === "webgpu" && !("gpu" in navigator)) r.disabled = true;
    r.onchange = async () => {
      state.backend = r.value;
      localStorage.setItem("mlmc-backend", r.value);
      for (const i of loadedSlots()) await loadModel(state.slots[i].model, i);
    };
  }
  ui.clearCache.onclick = async () => {
    await clearCache();
    updateEnv();
    updateOffline();
    renderModels();
  };
  ui.offPrepare.onclick = prepareOffline;
  ui.install.onclick = install;
  ui.offInstall.onclick = install;
  window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installPrompt = e; updateOffline(); });
  window.addEventListener("appinstalled", () => { installPrompt = null; updateOffline(); toast(t("off.installed"), { ms: 2500 }); });
  window.addEventListener("online", () => { setOnline(); toast(t("off.backOnline"), { ms: 2000 }); });
  window.addEventListener("offline", () => { setOnline(); toast(t("off.nowOffline"), { ms: 3500 }); });
  ui.start.onclick = () => state.selected[0] && selectModel(state.selected[0], 0);
  ui.compare.onclick = () => setCompare(!state.compare);
  ui.onnxFile.onchange = async () => {
    const f = ui.onnxFile.files[0];
    ui.onnxFile.value = "";
    if (!f) return;
    showLoading(f.name);
    loadModel(state.selected[fileSlot], fileSlot, new Uint8Array(await f.arrayBuffer()), f.name);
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
  ui.record.onclick = toggleRecording;
  ui.fullscreen.onclick = toggleFullscreen;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") ui.viewer.classList.remove("immersive");
    if (e.key === " " && e.target === document.body && state.source && state.source !== "image") {
      e.preventDefault();
      setPaused(!state.paused);
    }
  });
  ui.blend.oninput = redraw;
  ui.view.oncontextmenu = (e) => {
    const h = hitTest(e);
    if (h && promptAt(h.x, h.y, 0)) e.preventDefault();
  };
  ui.view.onclick = (e) => {
    const h = hitTest(e);
    if (h && promptAt(h.x, h.y, e.shiftKey || e.altKey ? 0 : state.samLabel)) return;
    const out = h && state.slots[h.slot].out;
    if (!out) return;
    if (out.result.kind === "tracks") { // move the counting line to the tap
      const { axis } = out.result.line;
      for (const r of countRunners()) r.setLine(axis, axis === "x" ? h.x / state.last.W : h.y / state.last.H);
      refreshTracks();
      return;
    }
    if (out.result.kind === "sr") { // zoom in around the tapped point (in the current view)
      const v = state.srView, w = 1 / v.zoom;
      const x0 = Math.min(Math.max(v.cx - w / 2, 0), 1 - w), y0 = Math.min(Math.max(v.cy - w / 2, 0), 1 - w);
      v.cx = x0 + (h.x / state.last.W) * w;
      v.cy = y0 + (h.y / state.last.H) * w;
      if (v.zoom === 1) v.zoom = 2;
      redraw();
      showResults();
      return;
    }
    const name = classAt(out.result, h.x, h.y, state.last.W, state.last.H);
    const d = depthAt(out.result, h.x, h.y, state.last.W, state.last.H);
    const text = [name, d != null && t("res.depthAt", { d: d.toFixed(2) })].filter(Boolean).join(" · ");
    if (text) toast(text, { ms: 2000 });
  };
  window.addEventListener("hashchange", () => {
    if (location.hash === "#bench") { bench?.open(); return; }
    const q = new URLSearchParams(location.hash.slice(1));
    const a = byName(q.get("model")), b = byName(q.get("vs"));
    if (b && !state.compare) { state.selected[1] = b; setCompare(true); }
    if (a && a.name !== state.selected[0]?.name) { state.task = a.task; renderTasks(); selectModel(a, 0); }
  });
}

let bench = null;

async function main() {
  bind();
  applyLang();
  try {
    const [cat, names] = await Promise.all([
      fetch("catalog.json").then((r) => r.json()),
      fetch("data/imagenet_classnames.txt").then((r) => r.text()),
    ]);
    state.catalog = cat;
    cat.models.push(...recipeEntries(cat, t)); // pipelines: chains of the models above
    state.classnames = names.split("\n");
  } catch (e) {
    toast(`catalog.json: ${e.message}. Serve the repository over http (python -m http.server).`, { error: true, ms: 0 });
    return;
  }
  const q = new URLSearchParams(location.hash.slice(1));
  let m = byName(q.get("model") || localStorage.getItem("mlmc-model"));
  if (!m) {
    for (const n of DEFAULT_MODELS) {
      const c = byName(n);
      if (c && (await sourceOf(c)).kind !== "file") { m = c; break; }
    }
  }
  m ??= state.catalog.models[0];
  state.selected[0] = m;
  state.task = m.task;
  const vs = byName(q.get("vs"));
  if (vs) { state.selected[1] = vs; state.compare = true; state.focus = 1; }
  renderTasks();
  renderSlots();
  renderModels();
  applyLang();
  updateEnv();
  setOnline();
  bench = initBench({
    catalog: state.catalog, classnames: state.classnames, loadOrt, sourceOf, threads, cachedAll, sizeAll, modelBytes,
    ortVersion: ORT_VERSION, sampleUrl: SAMPLE_VIDEO,
    isBusy: () => state.loading,
    pauseMain: () => {
      const was = state.paused;
      setPaused(true);
      return () => { setPaused(was); updateEnv(); renderModels(); };
    },
  });
  ui.openBench.onclick = () => bench.open();
  if (location.hash === "#bench") bench.open();
  // show the first frame of the sample behind the start card
  ui.video.src = SAMPLE_VIDEO;
  ui.video.addEventListener("loadeddata", () => {
    if (!state.source) step(ui.video, ui.video.videoWidth, ui.video.videoHeight);
  }, { once: true });
}

main();
