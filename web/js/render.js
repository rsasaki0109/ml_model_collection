// Draw a runner result over the source frame (a canvas of the frame's size).

import { inferno, labelColor, quantile } from "./imgproc.js";

const LANDMARK_COLORS = ["#4af", "#f44", "#4f4", "#f4f", "#ff4"];
const LEFT = new Set([1, 3, 5, 7, 9, 11, 13, 15]);
const RIGHT = new Set([2, 4, 6, 8, 10, 12, 14, 16]);

function lineWidth(W, H) {
  return Math.max(2, Math.round(Math.max(W, H) / 400));
}

function label(ctx, text, x, y, color, fs) {
  ctx.font = `600 ${fs}px system-ui, sans-serif`;
  const tw = ctx.measureText(text).width;
  const ty = Math.max(y, fs + 4);
  ctx.fillStyle = color;
  ctx.fillRect(x, ty - fs - 4, tw + 8, fs + 6);
  ctx.fillStyle = "#000";
  ctx.fillText(text, x + 4, ty - 3);
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** A single-channel map -> canvas (w x h) through ``color(v) -> [r, g, b, a]``. */
function mapCanvas(values, w, h, color) {
  const c = makeCanvas(w, h);
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const [r, g, b, a] = color(values[i]);
    img.data[4 * i] = r;
    img.data[4 * i + 1] = g;
    img.data[4 * i + 2] = b;
    img.data[4 * i + 3] = a;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

/**
 * Draw ``res`` on ``ctx`` (already showing the frame ``frame``, W x H).
 * ``opts.blend`` (0..1) is the opacity of dense outputs (depth, alpha).
 */
export function drawResult(ctx, frame, res, W, H, labels, opts = {}) {
  const lw = lineWidth(W, H), fs = Math.max(12, Math.round(Math.max(W, H) / 55));
  ctx.lineWidth = lw;
  ctx.lineJoin = "round";
  if (res.kind === "boxes") {
    for (const d of res.items) {
      const [x1, y1, x2, y2] = d.box, c = labelColor(d.label);
      ctx.strokeStyle = c;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      label(ctx, `${d.label} ${d.score.toFixed(2)}`, x1, y1, c, fs);
    }
  } else if (res.kind === "classes") {
    // tools/mlmc/classification.py render: top classes as a panel over the frame.
    const lines = res.items.slice(0, 3).map((c) => `${c.name.slice(0, 28)}  ${(100 * c.score).toFixed(0)}%`);
    ctx.font = `600 ${fs * 1.3}px system-ui, sans-serif`;
    const lh = fs * 1.8, w = Math.max(...lines.map((l) => ctx.measureText(l).width)) + fs * 1.6;
    ctx.fillStyle = "rgba(0,0,0,.6)";
    ctx.fillRect(fs * 0.6, fs * 0.6, w, lh * lines.length + fs * 0.6);
    lines.forEach((l, i) => {
      ctx.fillStyle = i ? "#fff" : "#7dff8a";
      ctx.fillText(l, fs * 1.4, fs * 0.6 + lh * (i + 1) - fs * 0.35);
    });
  } else if (res.kind === "faces") {
    for (const f of res.items) {
      const [x1, y1, x2, y2] = f.box;
      ctx.strokeStyle = "#3f3";
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      f.landmarks.forEach(([x, y], i) => {
        ctx.fillStyle = LANDMARK_COLORS[i];
        ctx.beginPath();
        ctx.arc(x, y, lw * 1.5, 0, 2 * Math.PI);
        ctx.fill();
      });
      label(ctx, f.score.toFixed(2), x1, y1, "#3f3", fs);
    }
  } else if (res.kind === "poses") {
    const sk = labels.coco17_skeleton, thr = 0.3;
    for (const p of res.items) {
      const k = p.keypoints;
      for (const [a, b] of sk) {
        if (k[a][2] <= thr || k[b][2] <= thr) continue;
        ctx.strokeStyle = LEFT.has(a) && LEFT.has(b) ? "#ff8c00" : RIGHT.has(a) && RIGHT.has(b) ? "#0078ff" : "#00c800";
        ctx.lineWidth = lw * 1.5;
        ctx.beginPath();
        ctx.moveTo(k[a][0], k[a][1]);
        ctx.lineTo(k[b][0], k[b][1]);
        ctx.stroke();
      }
      ctx.fillStyle = "#fff";
      for (const [x, y, s] of k) {
        if (s <= thr) continue;
        ctx.beginPath();
        ctx.arc(x, y, lw * 1.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  } else if (res.kind === "text") {
    // tools/mlmc/ocr.py render: text-line quads and the recognised strings above them.
    ctx.strokeStyle = "#ff0";
    for (const it of res.items) {
      ctx.beginPath();
      it.poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.stroke();
    }
    for (const it of res.items) {
      const x = Math.min(...it.poly.map((p) => p[0])), y = Math.min(...it.poly.map((p) => p[1]));
      ctx.font = `600 ${fs}px system-ui, sans-serif`;
      const tw = ctx.measureText(it.text).width, ty = Math.max(y - lw, fs + 4);
      ctx.fillStyle = "rgba(0,0,0,.75)";
      ctx.fillRect(x, ty - fs - 4, tw + 8, fs + 6);
      ctx.fillStyle = "#ff0";
      ctx.fillText(it.text, x + 4, ty - 3);
    }
  } else if (res.kind === "mask") {
    // promptable segmentation: the object tinted with a white outline, then the prompts
    if (res.mask) {
      const { w, h, mask } = res;
      const fill = makeCanvas(w, h), edge = makeCanvas(w, h);
      const fi = fill.getContext("2d").createImageData(w, h), ei = edge.getContext("2d").createImageData(w, h);
      const a = Math.round(150 * (opts.blend ?? 1));
      for (let y = 0, i = 0; y < h; y++) {
        for (let x = 0; x < w; x++, i++) {
          if (!mask[i]) continue;
          const o = 4 * i;
          fi.data[o] = 70; fi.data[o + 1] = 130; fi.data[o + 2] = 255; fi.data[o + 3] = a;
          if (x === 0 || y === 0 || x === w - 1 || y === h - 1 || !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w]) {
            ei.data[o] = ei.data[o + 1] = ei.data[o + 2] = ei.data[o + 3] = 255;
          }
        }
      }
      fill.getContext("2d").putImageData(fi, 0, 0);
      edge.getContext("2d").putImageData(ei, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(fill, 0, 0, W, H);
      const k = Math.max(0.5, lw / 3); // outline about lw wide whatever the mask resolution
      for (const [dx, dy] of [[0, 0], [k, 0], [-k, 0], [0, k], [0, -k]]) ctx.drawImage(edge, dx, dy, W, H);
      ctx.imageSmoothingEnabled = true;
    }
    const r = Math.max(6, lw * 3);
    for (const p of res.points) {
      ctx.fillStyle = p.label ? "#22c55e" : "#ef4444";
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = Math.max(2, lw);
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      ctx.beginPath(); // + or -
      ctx.moveTo(p.x - r * 0.5, p.y);
      ctx.lineTo(p.x + r * 0.5, p.y);
      if (p.label) { ctx.moveTo(p.x, p.y - r * 0.5); ctx.lineTo(p.x, p.y + r * 0.5); }
      ctx.stroke();
    }
    if (!res.points.length && opts.hint) {
      ctx.font = `700 ${fs * 1.4}px system-ui, sans-serif`;
      const tw = ctx.measureText(opts.hint).width, pad = fs;
      ctx.fillStyle = "rgba(10,13,20,.72)";
      ctx.fillRect((W - tw) / 2 - pad, H / 2 - fs * 1.6, tw + 2 * pad, fs * 2.6);
      ctx.fillStyle = "#fff";
      ctx.fillText(opts.hint, (W - tw) / 2, H / 2 + fs * 0.35);
    }
  } else if (res.kind === "depth") {
    // tools/mlmc/depth.py colorize: near = bright; 2nd-98th percentile per frame.
    const v = res.metric ? Float32Array.from(res.values, (d) => (Number.isFinite(d) ? 1 / Math.max(d, 1e-6) : NaN)) : res.values;
    const lo = quantile(v, 0.02), hi = quantile(v, 0.98), span = Math.max(hi - lo, 1e-6);
    const c = mapCanvas(v, res.w, res.h, (x) => (Number.isFinite(x) ? [...inferno((x - lo) / span), 255] : [0, 0, 0, 255]));
    ctx.globalAlpha = opts.blend ?? 1;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(c, 0, 0, W, H);
    ctx.globalAlpha = 1;
  } else if (res.kind === "alpha") {
    // tools/mlmc/matting.py render: frame over a solid background with the predicted alpha.
    const m = mapCanvas(res.values, res.w, res.h, (a) => [0, 0, 0, Math.round(a * 255)]);
    const fg = makeCanvas(W, H), f = fg.getContext("2d");
    f.drawImage(frame, 0, 0, W, H);
    f.globalCompositeOperation = "destination-in";
    f.imageSmoothingEnabled = true;
    f.drawImage(m, 0, 0, W, H);
    ctx.globalAlpha = opts.blend ?? 1;
    ctx.fillStyle = "rgb(90,200,90)";
    ctx.fillRect(0, 0, W, H);
    ctx.globalAlpha = 1;
    ctx.drawImage(fg, 0, 0);
  }
}

/** Depth value (metres) at frame pixel (x, y) of a metric depth result, or null. */
export function depthAt(res, x, y, W, H) {
  if (res?.kind !== "depth" || !res.metric) return null;
  const i = Math.min(res.h - 1, Math.floor(y * res.h / H)) * res.w + Math.min(res.w - 1, Math.floor(x * res.w / W));
  const d = res.values[i];
  return Number.isFinite(d) ? d : null;
}
