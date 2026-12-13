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

/** Short text summary for the side panel. */
export function summarize(res) {
  switch (res.kind) {
    case "classes": return res.items.map((c) => ({ text: c.name, score: c.score }));
    case "boxes": {
      const n = {};
      for (const d of res.items) n[d.label] = (n[d.label] || 0) + 1;
      return Object.entries(n).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ text: `${k} × ${v}` }));
    }
    case "faces": return [{ text: `${res.items.length} face(s)` }];
    case "poses": return [{ text: `${res.items.length} person(s)` }];
    case "depth": {
      if (!res.metric) return [{ text: "relative depth (bright = near)" }];
      const med = quantile(res.values.filter(Number.isFinite), 0.5);
      return [{ text: `metric depth, median ${med.toFixed(2)} m — tap the image to read a value` }];
    }
    case "alpha": return [{ text: "foreground kept, background replaced" }];
    default: return [];
  }
}
