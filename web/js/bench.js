// On-device benchmark: run every chosen model on one fixed frame of the sample
// video, on each chosen backend, and report the median latency. Results can be
// copied as Markdown (with a device line) or saved as JSON.
//
// Protocol (also printed with the results): 2 warm-up runs (the first one is
// reported as "first run": it includes WebGPU shader compilation), then timed
// runs until 10 are done or 8 s have passed (at least 3). "Total" is
// pre-processing + inference + post-processing of the JavaScript runner, i.e.
// what one frame of the live demo costs; FPS = 1000 / total.

import { createRunner } from "./runners.js";
import { t } from "./i18n.js";
import { externalData, fetchExtras, fetchModel } from "./loader.js";

const WARMUP = 2;
const MAX_RUNS = 10;
const MIN_RUNS = 3;
const BUDGET_MS = 8000;
const FRAME_TIME = 1.0; // seconds into the sample video
const STORE = "mlmc-bench";
// default selection: the lightest model of each task (keeps the first download small)
const QUICK = ["dfine_n", "yunet_n", "yolo26n_pose", "mobilenetv4_conv_small", "depth_anything_v2_small", "rvm_mobilenetv3", "ppocrv6_tiny"];

const $ = (id) => document.getElementById(id);
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const k = s.length >> 1;
  return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
};
const fmt = (ms) => (ms == null ? "—" : ms < 10 ? ms.toFixed(1) : ms.toFixed(0));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** A short human name for this device + browser (editable in the dialog). */
async function guessDevice() {
  const ua = navigator.userAgent;
  let dev = null;
  try {
    const h = await navigator.userAgentData?.getHighEntropyValues?.(["model", "platform"]);
    if (h?.model) dev = h.model;
    else if (h?.platform) dev = h.platform;
  } catch { /* not available */ }
  if (!dev) {
    if (/iPhone/.test(ua)) dev = "iPhone";
    else if (/iPad/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1)) dev = "iPad";
    else if (/Android/.test(ua)) dev = (ua.match(/Android[^;]*;\s*([^;)]+?)(?:\s+Build|\))/) || [])[1] || "Android";
    else if (/Macintosh/.test(ua)) dev = "Mac";
    else if (/Windows/.test(ua)) dev = "Windows PC";
    else if (/Linux/.test(ua)) dev = "Linux PC";
    else dev = "unknown device";
  }
  return `${dev} · ${browserName()}`;
}

function browserName() {
  const ua = navigator.userAgent;
  const pick = (re, name) => { const m = ua.match(re); return m ? `${name} ${m[1]}` : null; };
  return pick(/Edg\/(\d+)/, "Edge") || pick(/OPR\/(\d+)/, "Opera") || pick(/SamsungBrowser\/(\d+)/, "Samsung Internet")
    || pick(/CriOS\/(\d+)/, "Chrome") || pick(/FxiOS\/(\d+)/, "Firefox") || pick(/Firefox\/(\d+)/, "Firefox")
    || pick(/Chrome\/(\d+)/, "Chrome") || pick(/Version\/([\d.]+).*Safari/, "Safari") || "browser";
}

async function gpuInfo() {
  if (!("gpu" in navigator)) return null;
  try {
    const a = await navigator.gpu.requestAdapter();
    if (!a) return null;
    const i = a.info || (await a.requestAdapterInfo?.()) || {};
    return [i.vendor, i.architecture, i.description].filter(Boolean).join(" ") || "available";
  } catch { return null; }
}

/** The benchmark input: one frame of the sample video, as a canvas. */
async function sampleFrame(url) {
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.crossOrigin = "anonymous"; v.preload = "auto";
  v.src = url;
  await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("sample video")); });
  await new Promise((res) => { v.onseeked = res; v.currentTime = FRAME_TIME; });
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  v.removeAttribute("src"); v.load();
  return c;
}

/**
 * ctx: {catalog, classnames, loadOrt, sourceOf, threads, ortVersion, sampleUrl,
 *       pauseMain(): () => void (returns a restore function), isBusy(): bool}
 */
export function initBench(ctx) {
  const ui = {
    dialog: $("bench"), device: $("bench-device"), env: $("bench-env"),
    backends: [...document.querySelectorAll("input[name=bench-backend]")],
    models: $("bench-models"), quick: $("bench-quick"), all: $("bench-all"), none: $("bench-none"), dl: $("bench-dl"),
    run: $("bench-run"), status: $("bench-status"), table: $("bench-table"),
    copy: $("bench-copy"), json: $("bench-json"),
  };
  let running = false, cancel = false;
  const warmed = new Set();
  let last = null;
  try { last = JSON.parse(localStorage.getItem(STORE)); } catch { last = null; }
  const info = { gpu: null };

  const envLine = () => [
    `onnxruntime-web ${ctx.ortVersion}`,
    `WASM ${ctx.threads()} thread(s)${self.crossOriginIsolated ? "" : " (not cross-origin isolated)"}`,
    `${navigator.hardwareConcurrency ?? "?"} CPUs`,
    `WebGPU: ${info.gpu ?? "—"}`,
  ].join(" · ");

  async function renderModels() {
    const prev = new Set(JSON.parse(localStorage.getItem(`${STORE}-models`) || "null") ?? []);
    const models = ctx.catalog.models.filter((m) => !m.recipe); // single models only
    const sources = await Promise.all(models.map((m) => ctx.sourceOf(m)));
    ui.models.innerHTML = ""; // build all rows at once, after the (async) source checks
    for (const [j, m] of models.entries()) {
      const s = sources[j];
      const row = document.createElement("label");
      row.className = "bench-model";
      row.innerHTML = `<input type="checkbox"><span></span><small class="muted"></small>`;
      const cb = row.firstChild;
      cb.value = m.name;
      cb.disabled = s.kind === "file";
      cb.checked = !cb.disabled && (prev.size ? prev.has(m.name) : QUICK.includes(m.name));
      row.children[1].textContent = m.display_name;
      row.children[2].textContent = cb.disabled ? t("bench.needsFile") : t(`task.${m.task}`);
      cb.onchange = updateDownload;
      ui.models.append(row);
    }
    updateDownload();
  }

  const chosenModels = () => [...ui.models.querySelectorAll("input:checked")].map((c) => ctx.catalog.models.find((m) => m.name === c.value));
  const chosenBackends = () => ui.backends.filter((b) => b.checked && !b.disabled).map((b) => b.value);

  async function updateDownload() {
    const ms = chosenModels();
    localStorage.setItem(`${STORE}-models`, JSON.stringify(ms.map((m) => m.name)));
    let bytes = 0, n = 0;
    for (const m of ms) {
      if (await ctx.cachedAll(m)) continue;
      n++;
      bytes += (await ctx.sizeAll(m)) || 0;
    }
    ui.dl.textContent = n ? t("bench.download", { n, mb: (bytes / 1e6).toFixed(0) }) : t("bench.allCached");
    ui.run.disabled = running ? false : !ms.length || !chosenBackends().length;
  }

  function renderTable(res) {
    ui.table.innerHTML = "";
    if (!res?.rows.length) return;
    const head = document.createElement("tr");
    for (const k of ["bench.col.model", "bench.col.total", "bench.col.fps", "bench.col.infer", "bench.col.first", "bench.col.load"]) {
      const th = document.createElement("th");
      th.textContent = t(k);
      head.append(th);
    }
    ui.table.append(head);
    const max = Math.max(...res.rows.map((r) => r.total ?? 0), 1);
    for (const r of res.rows) {
      const tr = document.createElement("tr");
      const name = document.createElement("td");
      const small = document.createElement("small");
      small.className = "muted";
      small.textContent = `${t(`task.${r.task}`)} · ${r.used || (r.backend === "webgpu" ? "WebGPU" : "WASM")}`;
      name.append(r.display_name, document.createElement("br"), small);
      tr.append(name);
      if (r.error) {
        const td = document.createElement("td");
        td.className = "bench-err";
        td.colSpan = 5;
        td.textContent = `⚠ ${r.error}`;
        tr.append(td);
      } else {
        [fmt(r.total), (1000 / r.total).toFixed(1), fmt(r.infer), fmt(r.first), fmt(r.load)].forEach((c, i) => {
          const td = document.createElement("td");
          td.className = "mono";
          td.textContent = c;
          if (i === 0) {
            td.classList.add("bench-bar");
            td.style.setProperty("--w", `${(100 * r.total / max).toFixed(1)}%`);
          }
          tr.append(td);
        });
      }
      ui.table.append(tr);
    }
  }

  function markdown(res) {
    const lines = [
      `### ${res.device}`,
      "",
      `- ${res.env}`,
      `- ml_model_collection web demo, ${res.date.slice(0, 10)}; input: sample video frame ${res.input}; `
        + `median of ${MIN_RUNS}–${MAX_RUNS} runs after ${WARMUP} warm-up runs; total = pre + inference + post (JavaScript runner)`,
      "",
      "| Model | Task | Backend | Total ms | FPS | Inference ms | First run ms | Session load ms |",
      "|---|---|---|--:|--:|--:|--:|--:|",
    ];
    for (const r of res.rows) {
      lines.push(r.error
        ? `| ${r.display_name} | ${r.task} | ${r.backend} | failed: ${r.error.replace(/\|/g, "/").slice(0, 80)} | | | | |`
        : `| ${r.display_name} | ${r.task} | ${r.used} | ${fmt(r.total)} | ${(1000 / r.total).toFixed(1)} | ${fmt(r.infer)} | ${fmt(r.first)} | ${fmt(r.load)} |`);
    }
    return lines.join("\n") + "\n";
  }

  async function createSession(bytes, backend, ext) {
    const ort = await ctx.loadOrt(backend);
    const opts = { executionProviders: backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"], graphOptimizationLevel: "all", logSeverityLevel: 3, externalData: ext };
    const session = await ort.InferenceSession.create(backend === "webgpu" ? bytes : bytes.slice(), opts); // the WASM worker may take the buffer
    return { ort, session, used: backend === "webgpu" ? "WebGPU" : `WASM×${ctx.threads()}` };
  }

  async function measure(m, backend, frame, bytes, extras) {
    const row = { name: m.name, display_name: m.display_name, task: m.task, backend };
    let session = null, release = () => {};
    try {
      if (!warmed.has(backend)) {
        // the first session on a backend also initialises the runtime (WASM
        // compile, GPU device): do it once untimed so "load" is the model's own
        (await createSession(bytes, backend, externalData(extras, m.file))).session.release?.();
        warmed.add(backend);
      }
      const t0 = performance.now();
      const s = await createSession(bytes, backend, externalData(extras, m.file));
      session = s.session;
      row.load = performance.now() - t0;
      row.used = s.used;
      const runner = createRunner(s.ort, session, m, { labels: ctx.catalog.labels, classnames: ctx.classnames });
      if (runner.init) {
        await runner.init({
          files: extras,
          createSession: async (b, name) => (await createSession(b, backend, externalData(extras, name))).session,
          loadModel: async (name, settings = {}) => {
            const { model, bytes: b } = await ctx.modelBytes(name);
            const { session: ss, ort } = await createSession(b, backend);
            return createRunner(ort, ss, { ...model, settings: { ...model.settings, ...settings } }, { labels: ctx.catalog.labels, classnames: ctx.classnames });
          },
        });
      }
      release = () => runner.release?.();
      const W = frame.width, H = frame.height;
      for (let i = 0; i < WARMUP; i++) {
        runner.reset?.();
        const o = await runner.run(frame, W, H);
        if (i === 0) row.first = o.ms.pre + o.ms.infer + o.ms.post;
        if (cancel) throw new Error("cancelled");
        if (row.first > BUDGET_MS / 4) break; // very slow: one warm-up is enough
      }
      const totals = [], infers = [];
      const start = performance.now();
      while (totals.length < MAX_RUNS && (totals.length < MIN_RUNS || performance.now() - start < BUDGET_MS)) {
        runner.reset?.();
        const o = await runner.run(frame, W, H);
        totals.push(o.ms.pre + o.ms.infer + o.ms.post);
        infers.push(o.ms.infer);
        if (cancel) break;
        await sleep(0); // keep the page responsive
      }
      row.runs = totals.length;
      row.total = median(totals);
      row.infer = median(infers);
      row.samples = totals.map((x) => +x.toFixed(2));
    } catch (e) {
      console.error(e);
      row.error = String(e.message ?? e).split("\n")[0].slice(0, 200);
    } finally {
      release();
      session?.release?.();
    }
    return row;
  }

  async function run() {
    if (running) { cancel = true; ui.run.disabled = true; return; }
    if (ctx.isBusy()) { ui.status.textContent = t("bench.busy"); return; }
    const models = chosenModels(), backends = chosenBackends();
    if (!models.length || !backends.length) return;
    running = true; cancel = false;
    ui.run.textContent = t("bench.stop");
    ui.dialog.classList.add("running");
    const restore = ctx.pauseMain();
    const res = {
      device: ui.device.value.trim() || await guessDevice(),
      env: envLine(), date: new Date().toISOString(), userAgent: navigator.userAgent,
      protocol: { warmup: WARMUP, maxRuns: MAX_RUNS, minRuns: MIN_RUNS, budgetMs: BUDGET_MS },
      rows: [],
    };
    try {
      ui.status.textContent = t("bench.preparing");
      const frame = await sampleFrame(ctx.sampleUrl);
      res.input = `${frame.width}×${frame.height}`;
      const total = models.length * backends.length;
      let k = 0;
      for (const m of models) {
        if (cancel) break;
        let bytes, extras = {};
        try {
          const s = await ctx.sourceOf(m);
          bytes = await fetchModel(s.url, {
            sha256: s.kind === "url" ? m.sha256 : null,
            onProgress: (got, all) => {
              ui.status.textContent = `${t("load.downloading")} — ${m.display_name} ${all ? `${(100 * got / all).toFixed(0)}%` : `${(got / 1e6).toFixed(0)} MB`}`;
            },
          });
          extras = await fetchExtras(m, {
            onProgress: (name) => { ui.status.textContent = `${t("load.downloading")} — ${m.display_name} (${name})`; },
          });
        } catch (e) {
          for (const b of backends) res.rows.push({ name: m.name, display_name: m.display_name, task: m.task, backend: b, error: String(e.message ?? e) });
          k += backends.length;
          renderTable(res);
          continue;
        }
        for (const b of backends) {
          if (cancel) break;
          k++;
          ui.status.textContent = `${t("bench.running")} ${k}/${total} — ${m.display_name} · ${b === "webgpu" ? "WebGPU" : "WASM"}`;
          res.rows.push(await measure(m, b, frame, bytes, extras));
          renderTable(res);
        }
      }
      ui.status.textContent = cancel ? t("bench.cancelled") : t("bench.done");
    } catch (e) {
      ui.status.textContent = `⚠ ${e.message ?? e}`;
    } finally {
      restore();
      running = false;
      ui.run.textContent = t("bench.run");
      ui.dialog.classList.remove("running");
      updateDownload();
    }
    if (res.rows.length) {
      last = res;
      localStorage.setItem(STORE, JSON.stringify(res));
      window.mlmcBench = res; // for automated checks
      ui.copy.disabled = ui.json.disabled = false;
    }
  }

  async function open() {
    if (!ui.dialog.open) ui.dialog.showModal();
    ui.device.value = localStorage.getItem(`${STORE}-device`) || await guessDevice();
    for (const b of ui.backends) if (b.value === "webgpu" && !("gpu" in navigator)) { b.disabled = true; b.checked = false; }
    info.gpu = await gpuInfo();
    ui.env.textContent = envLine();
    if (!running) {
      ui.status.textContent = last ? t("bench.last", { date: new Date(last.date).toLocaleString() }) : "";
      renderTable(last);
      ui.copy.disabled = ui.json.disabled = !last;
      await renderModels();
    }
  }

  ui.device.onchange = () => localStorage.setItem(`${STORE}-device`, ui.device.value.trim());
  for (const b of ui.backends) b.onchange = updateDownload;
  ui.all.onclick = () => { for (const c of ui.models.querySelectorAll("input:not(:disabled)")) c.checked = true; updateDownload(); };
  ui.quick.onclick = () => { for (const c of ui.models.querySelectorAll("input:not(:disabled)")) c.checked = QUICK.includes(c.value); updateDownload(); };
  ui.none.onclick = () => { for (const c of ui.models.querySelectorAll("input")) c.checked = false; updateDownload(); };
  ui.run.onclick = run;
  ui.copy.onclick = async () => {
    if (!last) return;
    const text = markdown(last);
    try { await navigator.clipboard.writeText(text); ui.status.textContent = t("bench.copied"); } catch {
      // clipboard blocked (e.g. insecure context): show it for manual copy
      prompt(t("bench.copyManual"), text);
    }
  };
  ui.json.onclick = () => {
    if (!last) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(last, null, 2)], { type: "application/json" }));
    a.download = `mlmc-bench-${last.date.slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  ui.dialog.addEventListener("cancel", (e) => { if (running) e.preventDefault(); });
  ui.dialog.addEventListener("close", () => { if (location.hash === "#bench") history.replaceState(null, "", location.pathname + location.search); });

  return { open, refresh: () => { if (ui.dialog.open && !running) { renderTable(last); renderModels(); } } };
}
