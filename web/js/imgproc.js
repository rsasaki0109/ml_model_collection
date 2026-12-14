// Image helpers shared by the runners: canvas resampling, NCHW tensors,
// NMS, bilinear upsampling of model outputs and colour maps.
//
// Resampling uses the browser's canvas (imageSmoothingQuality "high"), not
// OpenCV / PIL as the Python runners do, so outputs can differ slightly from
// the numbers measured in this repo.

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** Draw ``src`` (or its region ``crop`` = [sx, sy, sw, sh]) into a w x h canvas; return ImageData. */
export function resample(src, w, h, crop = null, { fill = null, dx = 0, dy = 0, dw = w, dh = h } = {}) {
  const c = makeCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fillRect(0, 0, w, h);
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  if (crop) ctx.drawImage(src, crop[0], crop[1], crop[2], crop[3], dx, dy, dw, dh);
  else ctx.drawImage(src, dx, dy, dw, dh);
  return ctx.getImageData(0, 0, w, h);
}

/**
 * RGBA ImageData -> Float32Array in NCHW order.
 * value = (pixel * scale - mean[c]) / std[c]; ``bgr`` swaps the channel order.
 */
export function toCHW(img, { scale = 1 / 255, mean = [0, 0, 0], std = [1, 1, 1], bgr = false } = {}) {
  const { width: w, height: h, data } = img;
  const n = w * h;
  const out = new Float32Array(3 * n);
  const order = bgr ? [2, 1, 0] : [0, 1, 2];
  for (let c = 0; c < 3; c++) {
    const src = order[c];
    const m = mean[c], s = std[c], o = c * n;
    for (let i = 0; i < n; i++) out[o + i] = (data[4 * i + src] * scale - m) / s;
  }
  return out;
}

/** Keep the aspect ratio, pad to size x size with grey 114 (tools/mlmc/detection.py letterbox). */
export function letterbox(src, W, H, size, center) {
  const r = Math.min(size / H, size / W);
  const nw = roundHalfEven(W * r), nh = roundHalfEven(H * r);
  const px = center ? Math.floor((size - nw) / 2) : 0;
  const py = center ? Math.floor((size - nh) / 2) : 0;
  const img = { width: size, height: size, data: new Uint8ClampedArray(size * size * 4).fill(114) };
  cv2ResizeLinear(pixels(src, W, H), nw, nh, img, px, py);
  return { img, r, px, py };
}

/** Python's round(): halves to even (int(round(x)) in the Python runners). */
function roundHalfEven(x) {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 || (d === 0.5 && f % 2 === 1) ? f + 1 : f;
}

/**
 * cv2.resize(..., interpolation=cv2.INTER_LINEAR) of RGBA ``img`` to dw x dh,
 * written into ``out`` (RGBA, width out.width) at (ox, oy). Half-pixel centres,
 * edge clamping and 11-bit fixed-point weights as OpenCV; the canvas's own
 * scaling filters (antialiased) differ enough to move detection scores.
 */
export function cv2ResizeLinear(img, dw, dh, out, ox = 0, oy = 0) {
  const { width: sw, height: sh, data: src } = img;
  const SCALE = 2048;
  const axis = (sn, dn) => {
    const i0 = new Int32Array(dn), i1 = new Int32Array(dn), w0 = new Int32Array(dn), w1 = new Int32Array(dn);
    const k = sn / dn;
    for (let d = 0; d < dn; d++) {
      let f = (d + 0.5) * k - 0.5;
      let s = Math.floor(f);
      f -= s;
      if (s < 0) { s = 0; f = 0; }
      if (s >= sn - 1) { s = sn - 1; f = 0; }
      i0[d] = s; i1[d] = Math.min(s + 1, sn - 1);
      w1[d] = Math.round(f * SCALE); w0[d] = SCALE - w1[d];
    }
    return { i0, i1, w0, w1 };
  };
  const X = axis(sw, dw), Y = axis(sh, dh);
  const row0 = new Int32Array(dw * 3), row1 = new Int32Array(dw * 3);
  const hrow = (y, row) => {
    const o = y * sw * 4;
    for (let x = 0; x < dw; x++) {
      const a = o + 4 * X.i0[x], b = o + 4 * X.i1[x], wa = X.w0[x], wb = X.w1[x];
      row[3 * x] = src[a] * wa + src[b] * wb;
      row[3 * x + 1] = src[a + 1] * wa + src[b + 1] * wb;
      row[3 * x + 2] = src[a + 2] * wa + src[b + 2] * wb;
    }
  };
  const D = out.data, OW = out.width;
  for (let y = 0; y < dh; y++) {
    hrow(Y.i0[y], row0);
    hrow(Y.i1[y], row1);
    const wa = Y.w0[y], wb = Y.w1[y];
    let o = 4 * ((oy + y) * OW + ox);
    for (let x = 0; x < dw; x++, o += 4) {
      for (let c = 0; c < 3; c++) {
        // ((row0 * wa) + (row1 * wb) + 2^21) >> 22, as OpenCV's FixedPtCast
        D[o + c] = Math.floor((row0[3 * x + c] * wa + row1[3 * x + c] * wb + 2097152) / 4194304);
      }
      D[o + 3] = 255;
    }
  }
  return out;
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

/** Greedy NMS (as cv2.dnn.NMSBoxes). boxes: array of [x1, y1, x2, y2]. Returns kept indices. */
export function nms(boxes, scores, iouThr, classes = null) {
  const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  const keep = [];
  for (const i of order) {
    let ok = true;
    for (const k of keep) {
      if (classes && classes[k] !== classes[i]) continue;
      if (iou(boxes[i], boxes[k]) > iouThr) { ok = false; break; }
    }
    if (ok) keep.push(i);
  }
  return keep;
}

/** Bilinear resize of a single-channel map (cv2.INTER_LINEAR, half-pixel centres). */
export function resizeBilinear(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  const fx = sw / dw, fy = sh / dh;
  for (let y = 0; y < dh; y++) {
    let sy = (y + 0.5) * fy - 0.5;
    sy = Math.min(Math.max(sy, 0), sh - 1);
    const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, sh - 1), wy = sy - y0;
    for (let x = 0; x < dw; x++) {
      let sx = (x + 0.5) * fx - 0.5;
      sx = Math.min(Math.max(sx, 0), sw - 1);
      const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, sw - 1), wx = sx - x0;
      const a = src[y0 * sw + x0], b = src[y0 * sw + x1];
      const c = src[y1 * sw + x0], d = src[y1 * sw + x1];
      out[y * dw + x] = (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy;
    }
  }
  return out;
}

/** Value at quantile q (0..1) of the finite entries, by sorting a subsample. */
export function quantile(v, q) {
  const step = Math.max(1, Math.floor(v.length / 20000));
  const s = [];
  for (let i = 0; i < v.length; i += step) if (Number.isFinite(v[i])) s.push(v[i]);
  if (!s.length) return 0;
  s.sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}

// Inferno colour map, 9 anchors (matplotlib), linearly interpolated.
const INFERNO = [
  [0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85],
  [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164],
];

export function inferno(t) {
  const x = Math.min(Math.max(t, 0), 1) * (INFERNO.length - 1);
  const i = Math.min(Math.floor(x), INFERNO.length - 2), f = x - i;
  const a = INFERNO[i], b = INFERNO[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Deterministic per-label colour (same idea as tools/mlmc/detection.py _color). */
export function labelColor(label) {
  let h = 0;
  for (const ch of label) h += ch.charCodeAt(0);
  return `hsl(${(h * 47 * 2) % 360} 90% 55%)`;
}

/** IEEE half -> float (for float16 outputs when Float16Array is unavailable). */
export function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

/** ort.Tensor data as Float32Array, whatever its float type. */
export function tensorFloat(t) {
  const d = t.data;
  if (d instanceof Float32Array) return d;
  if (t.type === "float16" && d instanceof Uint16Array) return Float32Array.from(d, halfToFloat);
  return Float32Array.from(d, Number);
}

// --- PIL-compatible resampling (Image.resize with BICUBIC / BILINEAR) ---------
// Separable convolution with the filter support widened by the downscale
// factor (antialiasing), horizontal pass then vertical, 8-bit rounding in
// between, as Pillow's ImagingResample does. Used where the Python runner
// resizes with PIL (timm-style classification), so the browser matches it.

const PIL_FILTERS = {
  bicubic: {
    support: 2,
    f(x) {
      const a = -0.5;
      x = Math.abs(x);
      if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
      if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
      return 0;
    },
  },
  bilinear: { support: 1, f: (x) => Math.max(0, 1 - Math.abs(x)) },
};

function pilCoeffs(inSize, outSize, filter) {
  const scale = inSize / outSize, fs = Math.max(scale, 1), support = filter.support * fs;
  const taps = [];
  for (let x = 0; x < outSize; x++) {
    const center = (x + 0.5) * scale;
    const x0 = Math.max(0, Math.trunc(center - support + 0.5));
    const x1 = Math.min(inSize, Math.trunc(center + support + 0.5));
    const w = [];
    let sum = 0;
    for (let j = x0; j < x1; j++) {
      const v = filter.f((j - center + 0.5) / fs);
      w.push(v);
      sum += v;
    }
    taps.push({ x0, w: w.map((v) => (sum ? v / sum : 0)) });
  }
  return taps;
}

const clamp8 = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

/** Resize RGBA ImageData-like {width, height, data} to dw x dh like PIL; returns {width, height, data}. */
export function pilResize(img, dw, dh, kind = "bicubic") {
  const filter = PIL_FILTERS[kind];
  const { width: sw, height: sh, data: src } = img;
  const tmp = new Uint8ClampedArray(dw * sh * 4);
  const hx = pilCoeffs(sw, dw, filter);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < dw; x++) {
      const { x0, w } = hx[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) {
        const o = 4 * (y * sw + x0 + k);
        r += src[o] * w[k]; g += src[o + 1] * w[k]; b += src[o + 2] * w[k];
      }
      const o = 4 * (y * dw + x);
      tmp[o] = clamp8(r); tmp[o + 1] = clamp8(g); tmp[o + 2] = clamp8(b); tmp[o + 3] = 255;
    }
  }
  const out = new Uint8ClampedArray(dw * dh * 4);
  const vy = pilCoeffs(sh, dh, filter);
  for (let y = 0; y < dh; y++) {
    const { x0: y0, w } = vy[y];
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < w.length; k++) {
        const o = 4 * ((y0 + k) * dw + x);
        r += tmp[o] * w[k]; g += tmp[o + 1] * w[k]; b += tmp[o + 2] * w[k];
      }
      const o = 4 * (y * dw + x);
      out[o] = clamp8(r); out[o + 1] = clamp8(g); out[o + 2] = clamp8(b); out[o + 3] = 255;
    }
  }
  return { width: dw, height: dh, data: out };
}

/** Crop an RGBA image {width, height, data} to [left, top, w, h] (in-bounds). */
export function cropImage(img, left, top, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const s = 4 * ((top + y) * img.width + left);
    out.set(img.data.subarray(s, s + 4 * w), 4 * y * w);
  }
  return { width: w, height: h, data: out };
}

/** Full-resolution RGBA pixels of a drawable source. */
export function pixels(src, W, H) {
  return resample(src, W, H);
}

const f32 = Math.fround;
const roundEven = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };

/** OpenCV interpolateCubic (A = -0.75), in float. */
function cubicCoeffs(x) {
  const A = f32(-0.75), x1 = f32(x + 1), y = f32(1 - x);
  const c0 = f32(f32(f32(f32(f32(f32(A * x1) - f32(5 * A)) * x1) + f32(8 * A)) * x1) - f32(4 * A));
  const c1 = f32(f32(f32(f32(f32(f32((A + 2) * x) - (A + 3)) * x) * x)) + 1);
  const c2 = f32(f32(f32(f32(f32(f32((A + 2) * y) - (A + 3)) * y) * y)) + 1);
  return [c0, c1, c2, f32(f32(f32(1 - c0) - c1) - c2)];
}

/**
 * cv2.resize(..., interpolation=cv2.INTER_CUBIC) of RGBA ``img`` to dw x dh (RGBA out).
 * 11-bit fixed-point taps, horizontal pass in integers, vertical pass in float
 * as OpenCV's SIMD path. Exact on the test frames for integer ratios (1280 -> 320);
 * other ratios differ by 1 on a few % of pixels.
 */
export function cv2ResizeCubic(img, dw, dh) {
  const { width: sw, height: sh, data: src } = img;
  const axis = (sn, dn) => {
    const scale = 1 / (dn / sn), ofs = new Int32Array(4 * dn), w = new Int32Array(4 * dn);
    for (let d = 0; d < dn; d++) {
      let fx = f32((d + 0.5) * scale - 0.5);
      const s = Math.floor(fx);
      fx = f32(fx - s);
      const c = cubicCoeffs(fx);
      for (let k = 0; k < 4; k++) {
        ofs[4 * d + k] = Math.min(Math.max(s - 1 + k, 0), sn - 1);
        w[4 * d + k] = roundEven(f32(c[k] * 2048));
      }
    }
    return { ofs, w };
  };
  const X = axis(sw, dw), Y = axis(sh, dh);
  const cache = new Map();
  const hrow = (y) => {
    let r = cache.get(y);
    if (r) return r;
    r = new Int32Array(dw * 3);
    const o = y * sw * 4;
    for (let x = 0; x < dw; x++) {
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += src[o + 4 * X.ofs[4 * x + k] + c] * X.w[4 * x + k];
        r[3 * x + c] = s;
      }
    }
    if (cache.size > 8) cache.delete(cache.keys().next().value);
    cache.set(y, r);
    return r;
  };
  const out = new Uint8ClampedArray(dw * dh * 4), sc = f32(1 / (2048 * 2048));
  for (let y = 0; y < dh; y++) {
    const r0 = hrow(Y.ofs[4 * y]), r1 = hrow(Y.ofs[4 * y + 1]), r2 = hrow(Y.ofs[4 * y + 2]), r3 = hrow(Y.ofs[4 * y + 3]);
    const b0 = f32(Y.w[4 * y] * sc), b1 = f32(Y.w[4 * y + 1] * sc), b2 = f32(Y.w[4 * y + 2] * sc), b3 = f32(Y.w[4 * y + 3] * sc);
    for (let x = 0; x < dw; x++) {
      const o = 4 * (y * dw + x);
      for (let c = 0; c < 3; c++) {
        const i = 3 * x + c;
        out[o + c] = roundEven(f32(f32(f32(f32(r0[i] * b0) + f32(r1[i] * b1)) + f32(r2[i] * b2)) + f32(r3[i] * b3)));
      }
      out[o + 3] = 255;
    }
  }
  return { width: dw, height: dh, data: out };
}

/**
 * cv2.warpAffine(img, M, (dw, dh), flags=cv2.INTER_LINEAR), border 0, of RGBA ``img``.
 * ``M`` = [a, b, c, d, e, f] (float32 values, as the Python runners pass them).
 * OpenCV 5's float implementation: inverse map in double, bilinear in float.
 */
export function cv2WarpAffineLinear(img, M, dw, dh) {
  const { width: sw, height: sh, data: src } = img;
  const [a, b, c, d, e, f] = M;
  let det = a * e - b * d;
  det = det !== 0 ? 1 / det : 0;
  const A11 = e * det, A22 = a * det, A12 = -b * det, A21 = -d * det;
  const B1 = -A11 * c - A12 * f, B2 = -A21 * c - A22 * f;
  const out = new Uint8ClampedArray(dw * dh * 4);
  const px = (x, y, k) => (x < 0 || y < 0 || x >= sw || y >= sh ? 0 : src[4 * (y * sw + x) + k]);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const sx = A11 * x + A12 * y + B1, sy = A21 * x + A22 * y + B2;
      const xi = Math.floor(sx), yi = Math.floor(sy), fx = f32(sx - xi), fy = f32(sy - yi);
      const o = 4 * (y * dw + x);
      for (let k = 0; k < 3; k++) {
        const p00 = px(xi, yi, k), p01 = px(xi + 1, yi, k), p10 = px(xi, yi + 1, k), p11 = px(xi + 1, yi + 1, k);
        const top = f32(p00 + f32(fx * (p01 - p00))), bot = f32(p10 + f32(fx * (p11 - p10)));
        out[o + k] = roundEven(f32(top + f32(fy * f32(bot - top))));
      }
      out[o + 3] = 255;
    }
  }
  return { width: dw, height: dh, data: out };
}
