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

/** "hsl(h s% l%)" (imgproc labelColor) -> [r, g, b]. */
export function hslRgb(css) {
  const [h, sat, l] = css.match(/[\d.]+/g).map(Number);
  const S = sat / 100, L = l / 100, a = S * Math.min(L, 1 - L);
  const f = (n) => { const k = (n + h / 30) % 12; return Math.round(255 * (L - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); };
  return [f(0), f(8), f(4)];
}

/** RGBA pixels {width, height, data} -> canvas (cached on the object). */
function imageCanvas(img) {
  if (!img._canvas) {
    const w = img.width ?? img.w, h = img.height ?? img.h; // RGBA image or an "sr" result
    const c = makeCanvas(w, h);
    c.getContext("2d").putImageData(new ImageData(img.data, w, h), 0, 0);
    img._canvas = c;
  }
  return img._canvas;
}

/** Region of the frame shown by the super-resolution view: zoom around (cx, cy), fractions. */
export function srViewRect(view) {
  const z = view?.zoom ?? 1, w = 1 / z;
  const x = Math.min(Math.max((view?.cx ?? 0.5) - w / 2, 0), 1 - w), y = Math.min(Math.max((view?.cy ?? 0.5) - w / 2, 0), 1 - w);
  return { x, y, w, h: w };
}

const WB_COLORS = { body: "#ffc800", foot: "#0080ff", face: "#ffffff", lefthand: "#00ff00", righthand: "#ff00ff" };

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
  if (res.kind === "depth" && res.semantic) { // pipeline: point map + classes, shown as the class map
    drawResult(ctx, frame, res.semantic, W, H, labels, opts);
    return;
  }
  if (res.kind === "tracks") {
    // pipeline: people tracks (colour per id) with their trails, and the counting line
    const idColor = (id) => `hsl(${(id * 137.508) % 360} 85% 60%)`;
    for (const [id, pts] of res.trails) {
      ctx.strokeStyle = idColor(id);
      ctx.lineWidth = lw;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
    }
    const hit = new Set(res.crossed.map((c) => c.id));
    for (const t of res.items) {
      const [x1, y1, x2, y2] = t.box, c = idColor(t.id);
      ctx.lineWidth = hit.has(t.id) ? lw * 3 : lw;
      ctx.strokeStyle = c;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      label(ctx, `#${t.id}`, x1, y1, c, fs);
    }
    const { axis, pos } = res.line, L = axis === "x" ? pos * W : pos * H;
    ctx.save();
    ctx.setLineDash([lw * 5, lw * 3]);
    ctx.lineWidth = lw * 1.5;
    ctx.strokeStyle = "rgba(255,255,255,.95)";
    ctx.shadowColor = "rgba(0,0,0,.8)";
    ctx.shadowBlur = lw * 2;
    ctx.beginPath();
    if (axis === "x") { ctx.moveTo(L, 0); ctx.lineTo(L, H); } else { ctx.moveTo(0, L); ctx.lineTo(W, L); }
    ctx.stroke();
    ctx.restore();
    // counts at the line: fwd = left -> right (or top -> bottom)
    const big = fs * 1.6, text = axis === "x" ? [`← ${res.counts.back}`, `${res.counts.fwd} →`] : [`↑ ${res.counts.back}`, `${res.counts.fwd} ↓`];
    ctx.font = `800 ${big}px system-ui, sans-serif`;
    const pad = big * 0.4, bw = Math.max(...text.map((x) => ctx.measureText(x).width)) + 2 * pad, bh = big * 1.4;
    const boxes = axis === "x"
      ? [[L - bw - pad, H - bh - pad * 4], [L + pad, H - bh - pad * 4]] // bottom: the top has the labels / HUD
      : [[W - bw - pad, L - bh - pad], [W - bw - pad, L + pad]];
    boxes.forEach(([bx, by], i) => {
      ctx.fillStyle = "rgba(10,13,20,.75)";
      ctx.fillRect(bx, by, bw, bh);
      ctx.fillStyle = "#fff";
      ctx.fillText(text[i], bx + pad, by + bh - big * 0.38);
    });
    return;
  }
  if (res.kind === "reps") {
    // pipeline: body skeletons (the person followed in colour), the measured joint angle, the count and a depth gauge
    const sk = labels.coco17_skeleton, thr = 0.3;
    const bone = (k, a, b) => { ctx.beginPath(); ctx.moveTo(k[a][0], k[a][1]); ctx.lineTo(k[b][0], k[b][1]); ctx.stroke(); };
    for (const p of res.poses) {
      if (p === res.subject) continue;
      ctx.strokeStyle = "rgba(255,255,255,.35)";
      ctx.lineWidth = lw;
      for (const [a, b] of sk) if (p.keypoints[a][2] > thr && p.keypoints[b][2] > thr) bone(p.keypoints, a, b);
    }
    const p = res.subject;
    const hot = res.phase === "down" ? "#22d3ee" : "#facc15";
    if (p) {
      const k = p.keypoints;
      for (const [a, b] of sk) {
        if (k[a][2] <= thr || k[b][2] <= thr) continue;
        ctx.strokeStyle = LEFT.has(a) && LEFT.has(b) ? "#ff8c00" : RIGHT.has(a) && RIGHT.has(b) ? "#0078ff" : "#00c800";
        ctx.lineWidth = lw * 1.5;
        bone(k, a, b);
      }
      for (const [a, b, c] of res.sides) { // the limbs that are measured, and the angle at the joint
        ctx.strokeStyle = hot;
        ctx.lineWidth = lw * 3;
        bone(k, a, b);
        bone(k, b, c);
        const r = Math.max(fs * 1.4, Math.min(Math.hypot(k[a][0] - k[b][0], k[a][1] - k[b][1]), Math.hypot(k[c][0] - k[b][0], k[c][1] - k[b][1])) * 0.35);
        const t1 = Math.atan2(k[a][1] - k[b][1], k[a][0] - k[b][0]), t2 = Math.atan2(k[c][1] - k[b][1], k[c][0] - k[b][0]);
        let d = t2 - t1;
        if (d > Math.PI) d -= 2 * Math.PI;
        if (d < -Math.PI) d += 2 * Math.PI;
        ctx.fillStyle = res.phase === "down" ? "rgba(34,211,238,.3)" : "rgba(250,204,21,.3)";
        ctx.beginPath();
        ctx.moveTo(k[b][0], k[b][1]);
        ctx.arc(k[b][0], k[b][1], r, t1, t1 + d, d < 0);
        ctx.closePath();
        ctx.fill();
      }
      for (const [x, y, sc] of k.slice(0, 17)) {
        if (sc <= thr) continue;
        ctx.fillStyle = "#fff";
        ctx.beginPath();
        ctx.arc(x, y, lw * 1.5, 0, 2 * Math.PI);
        ctx.fill();
      }
      if (res.angle != null && res.sides.length) {
        const [, b] = res.sides[0];
        label(ctx, `${Math.round(res.angle)}°`, k[b][0] + fs, k[b][1], hot, fs * 1.2);
      }
    }
    // count panel, bottom left: gauge (up .. down) and the number of repetitions
    const big = Math.round(fs * 3.2), pad = fs * 0.7, gw = fs * 0.9;
    ctx.font = `800 ${big}px system-ui, sans-serif`;
    const num = String(res.reps), nw = ctx.measureText(num).width;
    ctx.font = `600 ${fs}px system-ui, sans-serif`;
    const name = opts.repName ?? res.exercise, tw = ctx.measureText(name).width;
    const bw = pad * 3 + gw + Math.max(nw, tw), bh = big + fs * 2.2, bx = pad, by = H - bh - pad;
    ctx.fillStyle = res.counted ? "rgba(34,197,94,.85)" : "rgba(10,13,20,.75)";
    ctx.fillRect(bx, by, bw, bh);
    const gx = bx + pad, gy = by + pad, gh = bh - 2 * pad;
    ctx.fillStyle = "rgba(255,255,255,.15)";
    ctx.fillRect(gx, gy, gw, gh);
    ctx.fillStyle = hot;
    ctx.fillRect(gx, gy, gw, gh * res.progress);
    ctx.fillStyle = "#fff";
    ctx.fillText(name, gx + gw + pad, by + pad + fs * 0.85);
    ctx.font = `800 ${big}px system-ui, sans-serif`;
    ctx.fillText(num, gx + gw + pad, by + bh - pad * 0.9);
    return;
  }
  if (res.kind === "anonymized") {
    // pipeline: a mosaic over each face (box grown by 20 %), about ``block`` cells across
    for (const f of res.items) {
      const [x1, y1, x2, y2] = f.box, gw = (x2 - x1) * 0.2, gh = (y2 - y1) * 0.2;
      const X = Math.max(0, Math.floor(x1 - gw)), Y = Math.max(0, Math.floor(y1 - gh));
      const w = Math.min(W, Math.ceil(x2 + gw)) - X, h = Math.min(H, Math.ceil(y2 + gh)) - Y;
      if (w < 2 || h < 2) continue;
      // cells at least ~1/240 of the frame, so small faces far away are covered too
      const cell = Math.max(w / (res.block || 7), Math.max(W, H) / 240, 3);
      const tw = Math.max(1, Math.round(w / cell)), th = Math.max(1, Math.round(h / cell));
      const c = makeCanvas(tw, th), g = c.getContext("2d");
      g.imageSmoothingEnabled = true;
      g.drawImage(frame, X, Y, w, h, 0, 0, tw, th);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(c, 0, 0, tw, th, X, Y, w, h);
      ctx.imageSmoothingEnabled = true;
    }
    return;
  }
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
  } else if (res.kind === "poses" && res.items[0]?.keypoints.length === 133) {
    // tools/mlmc/wholebody.py render: body / feet / face / hands, face and hand points small
    const sk = labels.wholebody_skeleton, parts = labels.wholebody_parts, thr = 0.3;
    const part = (i) => Object.keys(parts).find((p) => i >= parts[p][0] && i < parts[p][1]);
    for (const p of res.items) {
      const k = p.keypoints;
      ctx.lineWidth = Math.max(1, lw * 0.75);
      for (const [a, b] of sk) {
        if (k[a][2] <= thr || k[b][2] <= thr) continue;
        ctx.strokeStyle = WB_COLORS[part(b)];
        ctx.beginPath();
        ctx.moveTo(k[a][0], k[a][1]);
        ctx.lineTo(k[b][0], k[b][1]);
        ctx.stroke();
      }
      k.forEach(([x, y, sc], i) => {
        if (sc <= thr) return;
        ctx.fillStyle = WB_COLORS[part(i)];
        ctx.beginPath();
        ctx.arc(x, y, i >= 23 ? Math.max(1, lw * 0.5) : lw * 1.2, 0, 2 * Math.PI);
        ctx.fill();
      });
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
  } else if (res.kind === "sr") {
    // tools/mlmc/sr.py render: bicubic upscale of the LR input | model output, split at opts.sr.split
    const v = srViewRect(opts.sr), split = (opts.sr?.split ?? 0.5) * W;
    const lr = imageCanvas(res.lr), sr = imageCanvas(res);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(lr, v.x * lr.width, v.y * lr.height, v.w * lr.width, v.h * lr.height, 0, 0, W, H);
    ctx.save();
    ctx.beginPath();
    ctx.rect(split, 0, W - split, H);
    ctx.clip();
    ctx.imageSmoothingEnabled = (opts.sr?.zoom ?? 1) < 4; // at 4x, show the model's own pixels
    ctx.drawImage(sr, v.x * sr.width, v.y * sr.height, v.w * sr.width, v.h * sr.height, 0, 0, W, H);
    ctx.restore();
    ctx.imageSmoothingEnabled = true;
    ctx.fillStyle = "#fff";
    ctx.fillRect(split - lw / 2, 0, lw, H);
    ctx.font = `700 ${fs}px system-ui, sans-serif`;
    for (const [text, x, align] of [[opts.sr?.left ?? "bicubic", split - fs * 0.6, "right"], [opts.sr?.right ?? "model", split + fs * 0.6, "left"]]) {
      ctx.textAlign = align;
      ctx.lineWidth = Math.max(3, fs / 4);
      ctx.strokeStyle = "rgba(0,0,0,.8)";
      ctx.strokeText(text, x, fs * 1.6);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, x, fs * 1.6);
    }
    ctx.textAlign = "left";
  } else if (res.kind === "semantic") {
    // tools/mlmc/segmentation.py render: class colours blended over the frame, names of the large regions
    const { w, h, classes, names } = res;
    if (!res._pal) res._pal = names.map((n) => hslRgb(labelColor(n.trim())));
    const c = makeCanvas(w, h), g = c.getContext("2d"), img = g.createImageData(w, h), d = img.data, a = Math.round(255 * (opts.blend ?? 0.6));
    for (let i = 0; i < w * h; i++) {
      const [r, gg, b] = res._pal[classes[i]];
      d[4 * i] = r; d[4 * i + 1] = gg; d[4 * i + 2] = b; d[4 * i + 3] = a;
    }
    g.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(c, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    // label each large region at the member pixel nearest its centroid
    for (const st of res.stats.filter((x) => x.frac > 0.02).slice(0, 8)) {
      let sx = 0, sy = 0, n = 0;
      for (let y = 0; y < h; y += 4) for (let x = 0; x < w; x += 4) if (classes[y * w + x] === st.id) { sx += x; sy += y; n++; }
      if (!n) continue;
      const mx = sx / n, my = sy / n;
      let best = Infinity, bx = mx, by = my;
      for (let y = 0; y < h; y += 4) for (let x = 0; x < w; x += 4) {
        if (classes[y * w + x] !== st.id) continue;
        const dd = (x - mx) ** 2 + (y - my) ** 2;
        if (dd < best) { best = dd; bx = x; by = y; }
      }
      label(ctx, st.name, bx * W / w, by * H / h, labelColor(st.name), fs);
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

/** Class name at frame pixel (x, y) of a semantic result, or null. */
export function classAt(res, x, y, W, H) {
  if (res?.semantic) return classAt(res.semantic, x, y, W, H);
  if (res?.kind !== "semantic") return null;
  const i = Math.min(res.h - 1, Math.floor(y * res.h / H)) * res.w + Math.min(res.w - 1, Math.floor(x * res.w / W));
  return res.names[res.classes[i]].trim();
}

/** Depth value (metres) at frame pixel (x, y) of a metric depth result, or null. */
export function depthAt(res, x, y, W, H) {
  if (res?.kind !== "depth" || !res.metric) return null;
  const i = Math.min(res.h - 1, Math.floor(y * res.h / H)) * res.w + Math.min(res.w - 1, Math.floor(x * res.w / W));
  const d = res.values[i];
  return Number.isFinite(d) ? d : null;
}
