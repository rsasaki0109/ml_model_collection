// OCR: JavaScript port of tools/mlmc/ocr.py (PP-OCR pipeline as in PaddleOCR
// commit dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf, Apache-2.0):
//
//   detector (DB) -> contours -> min-area boxes -> unclip -> perspective crops
//   -> recognizer (CTC) -> text.
//
// The geometry re-implements what the Python runner gets from OpenCV and
// pyclipper, following their algorithms so that results match:
//   findContours  Suzuki-Abe border following (RETR_LIST; all points kept,
//                 which gives the same convex hull as CHAIN_APPROX_SIMPLE)
//   minAreaRect   convex hull + rotating calipers
//   fillPoly      scanline fill plus 8-connected edges (box score)
//   pyclipper     ClipperOffset with round joins (Clipper 6.4.2 DoOffset),
//                 integer coordinates, input truncated like pyclipper does
//   warpPerspective INTER_CUBIC: 1/32-pixel coordinate grid and 15-bit
//                 fixed-point weights, BORDER_REPLICATE
//   resize        INTER_LINEAR (cv2ResizeLinear)

import { cv2ResizeLinear, pixels, resample, toCHW } from "./imgproc.js";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** Python round() (halves to even), also np.round. */
function roundEven(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// --- detector input --------------------------------------------------------

/** ``_det_resize``: target size of the detector input. */
export function detSize(h, w, cfg) {
  let rh, rw;
  if (cfg.resize_long !== undefined) {
    const ratio = cfg.resize_long / Math.max(h, w);
    rh = Math.trunc(h * ratio); rw = Math.trunc(w * ratio);
    rh = Math.floor((rh + 127) / 128) * 128; rw = Math.floor((rw + 127) / 128) * 128;
    return [rh, rw];
  }
  const side = cfg.limit_side_len ?? 736, kind = cfg.limit_type ?? "min";
  let ratio;
  if (kind === "max") ratio = Math.max(h, w) > side ? side / Math.max(h, w) : 1;
  else if (kind === "min") ratio = Math.min(h, w) < side ? side / Math.min(h, w) : 1;
  else ratio = side / Math.max(h, w);
  rh = Math.trunc(h * ratio); rw = Math.trunc(w * ratio);
  const limit = cfg.max_side_limit ?? 4000;
  if (Math.max(rh, rw) > limit) {
    const r2 = limit / Math.max(rh, rw);
    rh = Math.trunc(rh * r2); rw = Math.trunc(rw * r2);
  }
  return [Math.max(roundEven(rh / 32) * 32, 32), Math.max(roundEven(rw / 32) * 32, 32)];
}

// --- contours (cv2.findContours, RETR_LIST) ----------------------------------

// 8-neighbourhood, clockwise from east (y grows downwards)
const DX = [1, 1, 0, -1, -1, -1, 0, 1];
const DY = [0, 1, 1, 1, 0, -1, -1, -1];

/** All borders (outer and hole) of the binary image ``bin`` (w x h, 0/1); each an array of [x, y]. */
export function findContours(bin, w, h) {
  const W = w + 2, H = h + 2;
  const f = new Int32Array(W * H); // zero border, as OpenCV pads the image
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) f[(y + 1) * W + x + 1] = bin[y * w + x] ? 1 : 0;
  const contours = [];
  let nbd = 1;
  const dirOf = (cx, cy, nx, ny) => {
    for (let d = 0; d < 8; d++) if (cx + DX[d] === nx && cy + DY[d] === ny) return d;
    return -1;
  };
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const v = f[y * W + x];
      let x2, y2;
      if (v === 1 && f[y * W + x - 1] === 0) { x2 = x - 1; y2 = y; }            // outer border
      else if (v >= 1 && f[y * W + x + 1] === 0) { x2 = x + 1; y2 = y; }        // hole border
      else continue;
      nbd++;
      const pts = [];
      // (3.1) clockwise around (x, y) from (x2, y2) for a non-zero pixel
      const d0 = dirOf(x, y, x2, y2);
      let found = -1;
      for (let k = 0; k < 8; k++) {
        const d = (d0 + k) % 8;
        if (f[(y + DY[d]) * W + x + DX[d]] !== 0) { found = d; break; }
      }
      if (found < 0) {
        f[y * W + x] = -nbd;
        pts.push([x - 1, y - 1]);
        contours.push(pts);
        continue;
      }
      const x1 = x + DX[found], y1 = y + DY[found];
      let px = x1, py = y1, cx = x, cy = y; // (i2, j2) = previous, (i3, j3) = current
      for (;;) {
        pts.push([cx - 1, cy - 1]);
        // (3.3) counter-clockwise around (cx, cy), starting after the previous pixel
        const dp = dirOf(cx, cy, px, py);
        let nd = -1, eastExamined = false;
        for (let k = 1; k <= 8; k++) {
          const d = (dp - k + 16) % 8;
          if (d === 0) eastExamined = true;
          if (f[(cy + DY[d]) * W + cx + DX[d]] !== 0) { nd = d; break; }
        }
        const nx = cx + DX[nd], ny = cy + DY[nd];
        // (3.4)
        const idx = cy * W + cx;
        if (eastExamined && f[idx + 1] === 0) f[idx] = -nbd;
        else if (f[idx] === 1) f[idx] = nbd;
        // (3.5)
        if (nx === x && ny === y && cx === x1 && cy === y1) break;
        px = cx; py = cy; cx = nx; cy = ny;
      }
      contours.push(pts);
    }
  }
  return contours;
}

// --- minimum-area rectangle -------------------------------------------------

function convexHull(points) {
  const p = points.map(([x, y]) => [x, y]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** cv2.boxPoints(cv2.minAreaRect(points)): {corners: 4 x [x, y], short: min side}. */
export function minAreaRect(points) {
  const hull = convexHull(points);
  if (hull.length === 0) return { corners: [[0, 0], [0, 0], [0, 0], [0, 0]], short: 0 };
  if (hull.length === 1) return { corners: [0, 1, 2, 3].map(() => [...hull[0]]), short: 0 };
  let best = null;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const ex = b[0] - a[0], ey = b[1] - a[1], len = Math.hypot(ex, ey);
    if (!len) continue;
    const ux = ex / len, uy = ey / len; // edge direction; normal (-uy, ux)
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const q of hull) {
      const u = q[0] * ux + q[1] * uy, v = -q[0] * uy + q[1] * ux;
      if (u < minU) minU = u; if (u > maxU) maxU = u;
      if (v < minV) minV = v; if (v > maxV) maxV = v;
    }
    const area = (maxU - minU) * (maxV - minV);
    if (!best || area < best.area - 1e-9) best = { area, ux, uy, minU, maxU, minV, maxV };
  }
  const { ux, uy, minU, maxU, minV, maxV } = best;
  const pt = (u, v) => [u * ux - v * uy, u * uy + v * ux];
  return {
    corners: [pt(minU, minV), pt(maxU, minV), pt(maxU, maxV), pt(minU, maxV)],
    short: Math.min(maxU - minU, maxV - minV),
  };
}

/** ``_mini_box``: corners ordered top-left, top-right, bottom-right, bottom-left by x then y. */
function miniBox(points) {
  const { corners, short } = minAreaRect(points);
  const p = corners.map((c, i) => [c, i]).sort((a, b) => a[0][0] - b[0][0] || a[1] - b[1]).map((x) => x[0]);
  const [i1, i4] = p[1][1] > p[0][1] ? [0, 1] : [1, 0];
  const [i2, i3] = p[3][1] > p[2][1] ? [2, 3] : [3, 2];
  return { box: [p[i1], p[i2], p[i3], p[i4]], short };
}

// --- box score (cv2.fillPoly + cv2.mean) --------------------------------------

function bresenham(x0, y0, x1, y1, plot) {
  const dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  let err = dx - dy;
  for (;;) {
    plot(x0, y0);
    if (x0 === x1 && y0 === y1) break;
    const e2 = 2 * err;
    if (e2 > -dy) { err -= dy; x0 += sx; }
    if (e2 < dx) { err += dx; y0 += sy; }
  }
}

function boxScoreFast(prob, w, h, box) {
  const xs = box.map((p) => p[0]), ys = box.map((p) => p[1]);
  const clip = (v, hi) => Math.min(Math.max(v, 0), hi);
  const xmin = clip(Math.floor(Math.min(...xs)), w - 1), xmax = clip(Math.ceil(Math.max(...xs)), w - 1);
  const ymin = clip(Math.floor(Math.min(...ys)), h - 1), ymax = clip(Math.ceil(Math.max(...ys)), h - 1);
  const mw = xmax - xmin + 1, mh = ymax - ymin + 1;
  const mask = new Uint8Array(mw * mh);
  const poly = box.map(([x, y]) => [Math.trunc(x - xmin), Math.trunc(y - ymin)]); // astype(np.int32)
  const plot = (x, y) => { if (x >= 0 && x < mw && y >= 0 && y < mh) mask[y * mw + x] = 1; };
  for (let y = 0; y < mh; y++) { // scanline fill, pixel centres
    const xsI = [];
    for (let i = 0; i < 4; i++) {
      const [ax, ay] = poly[i], [bx, by] = poly[(i + 1) % 4];
      if ((ay <= y && by > y) || (by <= y && ay > y)) xsI.push(ax + (y - ay) * (bx - ax) / (by - ay));
    }
    xsI.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xsI.length; k += 2) for (let x = Math.ceil(xsI[k]); x <= Math.floor(xsI[k + 1]); x++) plot(x, y);
  }
  for (let i = 0; i < 4; i++) bresenham(poly[i][0], poly[i][1], poly[(i + 1) % 4][0], poly[(i + 1) % 4][1], plot);
  let s = 0, n = 0;
  for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
    if (mask[y * mw + x]) { s += prob[(ymin + y) * w + xmin + x]; n++; }
  }
  return n ? s / n : 0;
}

// --- unclip (pyclipper.PyclipperOffset, JT_ROUND, ET_CLOSEDPOLYGON) -----------

const clipRound = (v) => (v < 0 ? Math.trunc(v - 0.5) : Math.trunc(v + 0.5));

function offsetRound(path, delta) {
  // pyclipper converts float coordinates to integers by truncation
  let src = path.map(([x, y]) => [Math.trunc(x), Math.trunc(y)]);
  src = src.filter((p, i) => i === 0 || p[0] !== src[i - 1][0] || p[1] !== src[i - 1][1]);
  while (src.length > 1 && src[src.length - 1][0] === src[0][0] && src[src.length - 1][1] === src[0][1]) src.pop();
  if (src.length < 3) return [];
  let area2 = 0;
  for (let i = 0; i < src.length; i++) {
    const a = src[i], b = src[(i + 1) % src.length];
    area2 += a[0] * b[1] - b[0] * a[1];
  }
  if (area2 < 0) src.reverse(); // FixOrientations: outer polygons positive
  const arcTol = 0.25 > Math.abs(delta) * 0.25 ? Math.abs(delta) * 0.25 : 0.25;
  let steps = Math.PI / Math.acos(1 - arcTol / Math.abs(delta));
  if (steps > Math.abs(delta) * Math.PI) steps = Math.abs(delta) * Math.PI;
  let sin = Math.sin(2 * Math.PI / steps);
  const cos = Math.cos(2 * Math.PI / steps), stepsPerRad = steps / (2 * Math.PI);
  if (delta < 0) sin = -sin;
  const n = src.length;
  const normals = src.map((p, j) => {
    const q = src[(j + 1) % n];
    const dx = q[0] - p[0], dy = q[1] - p[1];
    if (!dx && !dy) return [0, 0];
    const f = 1 / Math.hypot(dx, dy);
    return [dy * f, -dx * f];
  });
  const out = [];
  const push = (x, y) => out.push([clipRound(x), clipRound(y)]);
  let k = n - 1;
  for (let j = 0; j < n; j++) {
    const P = src[j], Nk = normals[k], Nj = normals[j];
    let sinA = Nk[0] * Nj[1] - Nj[0] * Nk[1];
    const cosA = Nk[0] * Nj[0] + Nj[1] * Nk[1];
    if (Math.abs(sinA * delta) < 1 && cosA > 0) {
      push(P[0] + Nk[0] * delta, P[1] + Nk[1] * delta);
    } else {
      if (sinA > 1) sinA = 1; else if (sinA < -1) sinA = -1;
      if (sinA * delta < 0) {
        push(P[0] + Nk[0] * delta, P[1] + Nk[1] * delta);
        out.push([P[0], P[1]]);
        push(P[0] + Nj[0] * delta, P[1] + Nj[1] * delta);
      } else { // DoRound
        const a = Math.atan2(sinA, cosA);
        const st = Math.max(clipRound(stepsPerRad * Math.abs(a)), 1);
        let X = Nk[0], Y = Nk[1];
        for (let i = 0; i < st; i++) {
          push(P[0] + X * delta, P[1] + Y * delta);
          const X2 = X;
          X = X * cos - sin * Y;
          Y = X2 * sin + Y * cos;
        }
        push(P[0] + Nj[0] * delta, P[1] + Nj[1] * delta);
      }
    }
    k = j;
  }
  return out;
}

function polyArea(p) {
  let a = 0;
  for (let i = 0; i < p.length; i++) {
    const q = p[(i + 1) % p.length];
    a += p[i][0] * q[1] - q[0] * p[i][1];
  }
  return Math.abs(a) / 2;
}

function perimeter(p) {
  let l = 0;
  for (let i = 0; i < p.length; i++) {
    const q = p[(i + 1) % p.length];
    l += Math.hypot(q[0] - p[i][0], q[1] - p[i][1]);
  }
  return l;
}

/** ``db_boxes`` (DBPostProcess.boxes_from_bitmap, score_mode fast): boxes in source pixels. */
export function dbBoxes(prob, w, h, srcW, srcH, { thresh, box_thresh, unclip_ratio, max_candidates = 1000 }, minSize = 3) {
  const bin = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) bin[i] = prob[i] > thresh ? 1 : 0;
  const boxes = [];
  for (const c of findContours(bin, w, h).slice(0, max_candidates)) {
    let { box, short } = miniBox(c);
    if (short < minSize) continue;
    const score = boxScoreFast(prob, w, h, box);
    if (box_thresh > score) continue;
    const exp = offsetRound(box, polyArea(box) * unclip_ratio / perimeter(box));
    if (exp.length < 3) continue;
    ({ box, short } = miniBox(exp));
    if (short < minSize + 2) continue;
    const f32 = Math.fround; // np.round(box / w * src_w) on a float32 array
    boxes.push(box.map(([x, y]) => [
      Math.min(Math.max(roundEven(f32(f32(f32(x) / w) * srcW)), 0), srcW),
      Math.min(Math.max(roundEven(f32(f32(f32(y) / h) * srcH)), 0), srcH),
    ]));
  }
  return boxes;
}

function orderClockwise(pts) {
  const s = pts.map((p) => p[0] + p[1]);
  const argmin = (a) => a.indexOf(Math.min(...a)), argmax = (a) => a.indexOf(Math.max(...a));
  const iTL = argmin(s), iBR = argmax(s);
  const rest = pts.filter((_, i) => i !== iTL && i !== iBR);
  const d = rest.map((p) => p[1] - p[0]);
  return [pts[iTL], rest[argmin(d)], pts[iBR], rest[argmax(d)]].map((p) => [...p]);
}

function sortedBoxes(boxes) {
  const b = [...boxes].sort((p, q) => p[0][1] - q[0][1] || p[0][0] - q[0][0]);
  for (let i = 0; i < b.length - 1; i++) {
    for (let j = i; j >= 0; j--) {
      if (Math.abs(b[j + 1][0][1] - b[j][0][1]) < 10 && b[j + 1][0][0] < b[j][0][0]) [b[j], b[j + 1]] = [b[j + 1], b[j]];
      else break;
    }
  }
  return b;
}

// --- perspective crop (cv2.warpPerspective, INTER_CUBIC, BORDER_REPLICATE) ----

/** 3x3 homography mapping src[i] -> dst[i] (cv2.getPerspectiveTransform). */
function perspectiveTransform(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
  }
  const h = solve(A, b);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

function solve(A, b) { // Gaussian elimination, partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

function invert3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
    B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
    C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

let CUBIC_TAB = null; // 32 x 32 sub-pixel positions x 16 int16 weights, as OpenCV's initInterTab2D
function cubicTab() {
  if (CUBIC_TAB) return CUBIC_TAB;
  const f32 = Math.fround, A = -0.75, SCALE = 1 << 15;
  const coeffs = (x) => {
    x = f32(x);
    const c0 = f32(f32(f32(f32(A * f32(x + 1) - 5 * A) * f32(x + 1)) + 8 * A) * f32(x + 1) - 4 * A);
    const c1 = f32(f32(f32(f32((A + 2) * x) - (A + 3)) * x) * x + 1);
    const c2 = f32(f32(f32(f32((A + 2) * f32(1 - x)) - (A + 3)) * f32(1 - x)) * f32(1 - x) + 1);
    return [c0, c1, c2, f32(1 - c0 - c1 - c2)];
  };
  const tab = new Int32Array(32 * 32 * 16);
  for (let iy = 0; iy < 32; iy++) for (let ix = 0; ix < 32; ix++) {
    const vy = coeffs(iy / 32), vx = coeffs(ix / 32), o = (iy * 32 + ix) * 16;
    let isum = 0;
    for (let k1 = 0; k1 < 4; k1++) for (let k2 = 0; k2 < 4; k2++) {
      const v = roundEven(f32(vy[k1] * vx[k2]) * SCALE); // saturate_cast<short>
      tab[o + k1 * 4 + k2] = v; isum += v;
    }
    if (isum !== SCALE) {
      const diff = isum - SCALE;
      let mk1 = 2, mk2 = 2, Mk1 = 2, Mk2 = 2; // ksize2 = 2: only the central 2 x 2 is searched
      for (let k1 = 2; k1 < 4; k1++) for (let k2 = 2; k2 < 4; k2++) {
        const v = tab[o + k1 * 4 + k2];
        if (v < tab[o + mk1 * 4 + mk2]) { mk1 = k1; mk2 = k2; } else if (v > tab[o + Mk1 * 4 + Mk2]) { Mk1 = k1; Mk2 = k2; }
      }
      if (diff < 0) tab[o + Mk1 * 4 + Mk2] -= diff; else tab[o + mk1 * 4 + mk2] -= diff;
    }
  }
  CUBIC_TAB = tab;
  return tab;
}

/** ``get_rotate_crop_image`` on RGBA ``img``: returns {width, height, data} (RGBA). */
export function rotateCrop(img, pts) {
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const w = Math.trunc(Math.max(d(pts[0], pts[1]), d(pts[2], pts[3])));
  const h = Math.trunc(Math.max(d(pts[0], pts[3]), d(pts[1], pts[2])));
  const M = invert3(perspectiveTransform(pts, [[0, 0], [w, 0], [w, h], [0, h]]));
  const tab = cubicTab();
  const { width: sw, height: sh, data: src } = img;
  const out = new Uint8ClampedArray(Math.max(w, 0) * Math.max(h, 0) * 4);
  const cx = (x) => Math.min(Math.max(x, 0), sw - 1), cy = (y) => Math.min(Math.max(y, 0), sh - 1);
  for (let y = 0; y < h; y++) {
    const X0 = M[1] * y + M[2], Y0 = M[4] * y + M[5], W0 = M[7] * y + M[8];
    for (let x = 0; x < w; x++) {
      let Wd = W0 + M[6] * x;
      Wd = Wd ? 32 / Wd : 0;
      const X = roundEven(Math.max(-2147483648, Math.min(2147483647, (X0 + M[0] * x) * Wd))); // cvRound
      const Y = roundEven(Math.max(-2147483648, Math.min(2147483647, (Y0 + M[3] * x) * Wd)));
      const ix = (X >> 5) - 1, iy = (Y >> 5) - 1, o = ((Y & 31) * 32 + (X & 31)) * 16;
      const q = 4 * (y * w + x);
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k1 = 0; k1 < 4; k1++) {
          const row = cy(iy + k1) * sw;
          for (let k2 = 0; k2 < 4; k2++) s += src[4 * (row + cx(ix + k2)) + c] * tab[o + k1 * 4 + k2];
        }
        out[q + c] = (s + (1 << 14)) >> 15; // clamped to 0..255 by Uint8ClampedArray
      }
      out[q + 3] = 255;
    }
  }
  let crop = { width: w, height: h, data: out };
  if (h / Math.max(w, 1) >= 1.5) crop = rot90(crop);
  return crop;
}

/** np.rot90 (counter-clockwise) of an RGBA image. */
function rot90({ width: w, height: h, data }) {
  const out = new Uint8ClampedArray(data.length);
  for (let y = 0; y < w; y++) for (let x = 0; x < h; x++) {
    const s = 4 * (x * w + (w - 1 - y)), d = 4 * (y * h + x);
    out[d] = data[s]; out[d + 1] = data[s + 1]; out[d + 2] = data[s + 2]; out[d + 3] = 255;
  }
  return { width: h, height: w, data: out };
}

// --- runner -----------------------------------------------------------------

/** tools/mlmc/ocr.py PPOCR: detector + recognizer; result {kind: "text", items: [{poly, text, score}]}. */
export class PPOCR {
  constructor(ort, session, model, ctx) {
    this.ort = ort;
    this.session = session; // detector
    this.model = model;
    this.s = model.settings || {};
    this.ctx = ctx;
    this.recBatch = 6;
  }

  /** extra: {files: {name: Uint8Array}, createSession(bytes) -> session} */
  async init({ files, createSession }) {
    this.rec = await createSession(files[this.s.rec_file]);
    const lines = new TextDecoder().decode(files[this.s.dict_file]).split(/\r\n|\n|\r/);
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    this.labels = ["blank", ...lines, " "];
  }

  release() {
    this.rec?.release?.();
  }

  async run(src, W, H) {
    const t0 = performance.now();
    // the web demo caps very large photos (max_side); the Python runner does not
    let frame, scale = 1;
    const cap = this.s.max_side;
    if (cap && Math.max(W, H) > cap) {
      scale = cap / Math.max(W, H);
      frame = resample(src, Math.round(W * scale), Math.round(H * scale));
    } else {
      frame = pixels(src, W, H);
    }
    const fw = frame.width, fh = frame.height;
    const [rh, rw] = detSize(fh, fw, this.s.det_resize || {});
    const det = cv2ResizeLinear(frame, rw, rh, { width: rw, height: rh, data: new Uint8ClampedArray(rw * rh * 4) });
    const x = toCHW(det, { mean: MEAN, std: STD, bgr: true });
    const t1 = performance.now();
    const feeds = { [this.session.inputNames[0]]: new this.ort.Tensor("float32", x, [1, 3, rh, rw]) };
    const out = await this.session.run(feeds);
    const probT = out[this.session.outputNames[0]];
    const t2 = performance.now();
    const ph = probT.dims[2], pw = probT.dims[3];
    let boxes = dbBoxes(probT.data, pw, ph, fw, fh, this.s.db).map(orderClockwise);
    boxes = boxes.map((b) => b.map(([bx, by]) => [Math.min(Math.max(bx, 0), fw - 1), Math.min(Math.max(by, 0), fh - 1)]))
      .filter((b) => Math.trunc(Math.hypot(b[0][0] - b[1][0], b[0][1] - b[1][1])) > 3
        && Math.trunc(Math.hypot(b[0][0] - b[3][0], b[0][1] - b[3][1])) > 3);
    boxes = sortedBoxes(boxes);
    const t3 = performance.now();
    const texts = boxes.length ? await this.recognize(boxes.map((b) => rotateCrop(frame, b))) : [];
    const t4 = performance.now();
    const items = [];
    texts.forEach(([text, score], i) => {
      if (score >= (this.s.drop_score ?? 0.5)) items.push({ poly: boxes[i].map(([px, py]) => [px / scale, py / scale]), text, score });
    });
    return {
      result: { kind: "text", items },
      ms: { pre: t1 - t0, infer: (t2 - t1) + (t4 - t3), post: (t3 - t2) + (performance.now() - t4) },
    };
  }

  async recognize(crops) {
    const [, recH, recW] = this.s.rec_image_shape || [3, 48, 320];
    const ratios = crops.map((c) => c.width / c.height);
    const order = ratios.map((r, i) => i).sort((a, b) => ratios[a] - ratios[b]);
    const res = crops.map(() => ["", 0]);
    for (let s = 0; s < crops.length; s += this.recBatch) {
      const idx = order.slice(s, s + this.recBatch);
      const maxRatio = Math.max(recW / recH, ...idx.map((i) => ratios[i]));
      const imgW = Math.trunc(recH * maxRatio);
      const plane = recH * imgW;
      const batch = new Float32Array(idx.length * 3 * plane); // zero padding on the right
      idx.forEach((ci, b) => {
        const c = crops[ci];
        const want = Math.ceil(recH * c.width / c.height);
        const rw = want > imgW ? imgW : want;
        const r = cv2ResizeLinear(c, rw, recH, { width: rw, height: recH, data: new Uint8ClampedArray(rw * recH * 4) });
        for (let ch = 0; ch < 3; ch++) {
          const srcCh = 2 - ch; // BGR
          const o = (b * 3 + ch) * plane;
          for (let y = 0; y < recH; y++) for (let xx = 0; xx < rw; xx++) {
            batch[o + y * imgW + xx] = (r.data[4 * (y * rw + xx) + srcCh] / 255 - 0.5) / 0.5;
          }
        }
      });
      const out = await this.rec.run({ [this.rec.inputNames[0]]: new this.ort.Tensor("float32", batch, [idx.length, 3, recH, imgW]) });
      const p = out[this.rec.outputNames[0]];
      const [, T, C] = p.dims;
      idx.forEach((ci, b) => {
        let text = "", sum = 0, n = 0, prev = -1;
        for (let t = 0; t < T; t++) {
          const o = (b * T + t) * C;
          let best = 0, bv = p.data[o];
          for (let k = 1; k < C; k++) if (p.data[o + k] > bv) { bv = p.data[o + k]; best = k; }
          if ((t === 0 || best !== prev) && best !== 0) { text += this.labels[best] ?? ""; sum += bv; n++; }
          prev = best;
        }
        res[ci] = [text, n ? sum / n : 0];
      });
    }
    return res;
  }
}
