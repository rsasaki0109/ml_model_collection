// JavaScript ports of the Python runners' pre/post-processing.
//
// Each runner mirrors one Python file (named in its comment) and returns the
// same kind of result as the task's Python result type, in source pixels:
//   classes   {kind: "classes", items: [{name, score}]}
//   boxes     {kind: "boxes", items: [{box: [x1, y1, x2, y2], score, label}]}
//   faces     {kind: "faces", items: [{box, score, landmarks: [[x, y] x5]}]}
//   poses     {kind: "poses", items: [{box, score, keypoints: [[x, y, conf] x17]}]}
//   depth     {kind: "depth", values: Float32Array, w, h, metric: bool[, points: xyz (m), rgb]}
//   alpha     {kind: "alpha", values: Float32Array, w, h}
//   text      {kind: "text", items: [{poly, text, score}]}            (ocr.js)
//   mask      {kind: "mask", w, h, mask: Uint8Array, score, points}   (sam.js)
//   sr        {kind: "sr", w, h, data: RGBA (x4), lr: RGBA input image}
//   semantic  {kind: "semantic", w, h, classes: Uint8Array, names, stats: [{id, name, frac}]}
//   poses with 133 keypoints: whole body (COCO-WholeBody layout)

import {
  cropImage, cv2ResizeCubic, cv2ResizeLinear, cv2WarpAffineLinear, letterbox, nms, pilResize, pixels, resample, tensorFloat, toCHW,
} from "./imgproc.js";
import { PPOCR } from "./ocr.js";
import { Sam2 } from "./sam.js";

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

class Runner {
  constructor(ort, session, model, ctx) {
    this.ort = ort;
    this.session = session;
    this.model = model;
    this.s = model.settings || {};
    this.ctx = ctx; // {labels, classnames}
    this.inputName = session.inputNames[0];
  }

  tensor(data, dims, type = "float32") {
    return new this.ort.Tensor(type, data, dims);
  }

  /** Run on a drawable source of size W x H; returns {result, ms: {pre, infer, post}}. */
  async run(src, W, H) {
    const t0 = performance.now();
    const { feeds, meta } = this.preprocess(src, W, H);
    const t1 = performance.now();
    const out = await this.session.run(feeds);
    const t2 = performance.now();
    const result = this.postprocess(out, meta, W, H);
    const t3 = performance.now();
    for (const t of Object.values(feeds)) t.dispose?.();
    return { result, ms: { pre: t1 - t0, infer: t2 - t1, post: t3 - t2 } };
  }
}

/** Long side capped at max_side (dynamic-shape graphs only). */
function capSize(W, H, maxSide) {
  const r = maxSide ? Math.min(1, maxSide / Math.max(W, H)) : 1;
  return { w: Math.max(1, Math.round(W * r)), h: Math.max(1, Math.round(H * r)), r };
}

/** Python's round(): halves go to the even neighbour. */
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// --- image classification -------------------------------------------------

/** tools/mlmc/classification.py TimmClassifier: shorter side to size / crop_pct, centre crop, ImageNet mean/std. */
class TimmClassifier extends Runner {
  preprocess(src, W, H) {
    const size = this.s.size, short = Math.floor(size / this.s.crop_pct);
    const nw = W < H ? short : Math.floor(short * W / H);
    const nh = W < H ? Math.floor(short * H / W) : short;
    const left = roundHalfEven((nw - size) / 2), top = roundHalfEven((nh - size) / 2);
    // PIL resize of the whole frame (as the Python runner), then the centre crop.
    const resized = pilResize(pixels(src, W, H), nw, nh, this.s.interpolation || "bicubic");
    const img = cropImage(resized, left, top, size, size);
    const x = toCHW(img, { mean: IMAGENET_MEAN, std: IMAGENET_STD });
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, size, size]) } };
  }

  postprocess(out) {
    const z = tensorFloat(out[this.session.outputNames[0]]);
    let m = -Infinity;
    for (const v of z) m = Math.max(m, v);
    const p = Array.from(z, (v) => Math.exp(v - m));
    const sum = p.reduce((a, b) => a + b, 0);
    const idx = p.map((v, i) => i).sort((a, b) => p[b] - p[a]).slice(0, 5);
    return { kind: "classes", items: idx.map((i) => ({ name: this.ctx.classnames[i], score: p[i] / sum })) };
  }
}

// --- object detection -----------------------------------------------------

/** tools/mlmc/detectors/hf_detr.py: plain resize to S x S, RGB [0, 1]; sigmoid, top-300 over (query, class). */
class HfDetr extends Runner {
  preprocess(src, W, H) {
    const S = this.model.input_shape[2];
    // cv2.resize(frame, (S, S)): INTER_LINEAR, as tools/mlmc/detectors/hf_detr.py
    const img = cv2ResizeLinear(pixels(src, W, H), S, S, { width: S, height: S, data: new Uint8ClampedArray(S * S * 4) });
    const x = toCHW(img);
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, S, S]) } };
  }

  postprocess(out, meta, W, H) {
    const [ln, bn] = this.session.outputNames;
    const logits = tensorFloat(out[ln]), boxes = tensorFloat(out[bn]);
    const C = out[ln].dims[2], thr = this.s.score_thr;
    const cand = [];
    for (let i = 0; i < logits.length; i++) {
      const p = 1 / (1 + Math.exp(-logits[i]));
      if (p > thr) cand.push([p, i]);
    }
    cand.sort((a, b) => b[0] - a[0]);
    const labels = this.ctx.labels.coco80;
    const items = cand.slice(0, 300).map(([p, i]) => {
      const q = Math.floor(i / C), c = i % C;
      const [cx, cy, bw, bh] = boxes.subarray(4 * q, 4 * q + 4);
      return { box: [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H], score: p, label: labels[c] };
    });
    return { kind: "boxes", items };
  }
}

/** object_detection/yolox_s/detector.py: top-left letterbox pad 114, BGR 0-255; grid decode, class-aware NMS. */
class Yolox extends Runner {
  preprocess(src, W, H) {
    const S = this.model.input_shape[2];
    const { img, r } = letterbox(src, W, H, S, false);
    const x = toCHW(img, { scale: 1, bgr: true });
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, S, S]) }, meta: { r, S } };
  }

  postprocess(out, { r, S }) {
    const t = out[this.session.outputNames[0]];
    const d = tensorFloat(t), N = t.dims[1], D = t.dims[2], nc = D - 5;
    const boxes = [], scores = [], cls = [];
    let row = 0;
    for (const s of [8, 16, 32]) {
      const n = S / s;
      for (let gy = 0; gy < n; gy++) {
        for (let gx = 0; gx < n; gx++, row++) {
          if (row >= N) break;
          const o = row * D, obj = d[o + 4];
          let best = 0, bc = 0;
          for (let c = 0; c < nc; c++) {
            const v = obj * d[o + 5 + c];
            if (v > best) { best = v; bc = c; }
          }
          if (best <= this.s.score_thr) continue;
          const cx = (d[o] + gx) * s, cy = (d[o + 1] + gy) * s;
          const w = Math.exp(d[o + 2]) * s, h = Math.exp(d[o + 3]) * s;
          boxes.push([(cx - w / 2) / r, (cy - h / 2) / r, (cx + w / 2) / r, (cy + h / 2) / r]);
          scores.push(best);
          cls.push(bc);
        }
      }
    }
    const keep = nms(boxes, scores, this.s.iou_thr, cls);
    const labels = this.ctx.labels.coco80;
    return { kind: "boxes", items: keep.map((i) => ({ box: boxes[i], score: scores[i], label: labels[cls[i]] })) };
  }
}

/** object_detection/yolo26n/detector.py: centred letterbox, RGB [0, 1]; rows x1 y1 x2 y2 score class, NMS-free. */
class YoloE2E extends Runner {
  preprocess(src, W, H) {
    const S = this.model.input_shape[2];
    const { img, r, px, py } = letterbox(src, W, H, S, true);
    return { feeds: { [this.inputName]: this.tensor(toCHW(img), [1, 3, S, S]) }, meta: { r, px, py } };
  }

  rows(out) {
    const t = out[this.session.outputNames[0]];
    const d = tensorFloat(t), N = t.dims[1], D = t.dims[2];
    const rows = [];
    for (let i = 0; i < N; i++) {
      const row = d.subarray(i * D, (i + 1) * D);
      if (row[4] > this.s.score_thr) rows.push(row);
    }
    return rows;
  }

  postprocess(out, { r, px, py }) {
    const labels = this.ctx.labels.coco80;
    const items = this.rows(out).map((v) => ({
      box: [(v[0] - px) / r, (v[1] - py) / r, (v[2] - px) / r, (v[3] - py) / r],
      score: v[4], label: labels[Math.round(v[5])],
    }));
    return { kind: "boxes", items };
  }
}

/** pose_estimation/yolo26n_pose/pose.py: as YoloE2E, plus 17 x (x, y, conf). */
class YoloE2EPose extends YoloE2E {
  postprocess(out, { r, px, py }) {
    const items = this.rows(out).map((v) => {
      const keypoints = [];
      for (let k = 0; k < 17; k++) {
        keypoints.push([(v[6 + 3 * k] - px) / r, (v[7 + 3 * k] - py) / r, v[8 + 3 * k]]);
      }
      return { box: [(v[0] - px) / r, (v[1] - py) / r, (v[2] - px) / r, (v[3] - py) / r], score: v[4], keypoints };
    });
    return { kind: "poses", items };
  }
}

// --- face detection -------------------------------------------------------

/** face_detection/yunet_n/face.py: BGR 0-255, zero-pad to a multiple of 32; score = sqrt(cls * obj); NMS 0.3. */
class YuNet extends Runner {
  preprocess(src, W, H) {
    const { w, h, r } = capSize(W, H, this.s.max_side);
    const PH = Math.ceil(h / 32) * 32, PW = Math.ceil(w / 32) * 32;
    const img = resample(src, PW, PH, null, { fill: "#000", dw: w, dh: h });
    const x = toCHW(img, { scale: 1, bgr: true });
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, PH, PW]) }, meta: { r, PH, PW } };
  }

  postprocess(out, { r, PW }) {
    const boxes = [], scores = [], lms = [];
    for (const s of [8, 16, 32]) {
      const cols = PW / s;
      const cls = tensorFloat(out[`cls_${s}`]), obj = tensorFloat(out[`obj_${s}`]);
      const b = tensorFloat(out[`bbox_${s}`]), k = tensorFloat(out[`kps_${s}`]);
      for (let i = 0; i < cls.length; i++) {
        const sc = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (sc <= this.s.score_thr) continue;
        const row = Math.floor(i / cols), col = i % cols;
        const cx = (col + b[4 * i]) * s, cy = (row + b[4 * i + 1]) * s;
        const bw = Math.exp(b[4 * i + 2]) * s, bh = Math.exp(b[4 * i + 3]) * s;
        boxes.push([(cx - bw / 2) / r, (cy - bh / 2) / r, (cx + bw / 2) / r, (cy + bh / 2) / r]);
        scores.push(sc);
        const pts = [];
        for (let j = 0; j < 5; j++) pts.push([(k[10 * i + 2 * j] + col) * s / r, (k[10 * i + 2 * j + 1] + row) * s / r]);
        lms.push(pts);
      }
    }
    const keep = nms(boxes, scores, this.s.nms_iou);
    return { kind: "faces", items: keep.map((i) => ({ box: boxes[i], score: scores[i], landmarks: lms[i] })) };
  }
}

// --- depth estimation -----------------------------------------------------

/** tools/mlmc/estimators/hf_depth.py: fixed-size graph, stretched resize, ImageNet mean/std; relative disparity. */
class HfDepth extends Runner {
  preprocess(src) {
    const [, , h, w] = this.model.input_shape;
    const x = toCHW(resample(src, w, h), { mean: IMAGENET_MEAN, std: IMAGENET_STD });
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, h, w]) } };
  }

  postprocess(out) {
    const t = out[this.session.outputNames[0]];
    const [h, w] = t.dims.slice(-2);
    return { kind: "depth", values: tensorFloat(t), w, h, metric: false };
  }
}

/** depth_estimation/moge2_vits/estimator.py: RGB [0, 1] at any size; recover z-shift, depth in metres. */
class MoGe2 extends Runner {
  preprocess(src, W, H) {
    const { w, h } = capSize(W, H, this.s.max_side);
    const img = resample(src, w, h);
    const image = this.tensor(toCHW(img), [1, 3, h, w]);
    const n = this.tensor(BigInt64Array.from([BigInt(this.s.num_tokens)]), [], "int64");
    return { feeds: { image, num_tokens: n }, meta: { w, h, img } };
  }

  postprocess(out, { w, h, img }) {
    const names = this.session.outputNames;
    const pick = (key, i) => out[names.find((n) => n.includes(key)) ?? names[i]];
    const points = tensorFloat(pick("points", 0));
    const maskP = tensorFloat(pick("mask", 2));
    const scale = tensorFloat(pick("scale", 3))[0];
    const mask = Uint8Array.from(maskP, (v) => (v > 0.5 ? 1 : 0));
    const shift = recoverShift(points, mask, w, h);
    const values = new Float32Array(w * h);
    // the point map in metres (camera frame: x right, y down, z forward) and its colours, for the 3D view
    const cloud = new Float32Array(3 * w * h), rgb = new Uint8Array(3 * w * h);
    for (let i = 0; i < w * h; i++) {
      const d = (points[3 * i + 2] + shift) * scale;
      values[i] = mask[i] && d > 0 ? d : Infinity;
      cloud[3 * i] = points[3 * i] * scale;
      cloud[3 * i + 1] = points[3 * i + 1] * scale;
      cloud[3 * i + 2] = d;
      for (let c = 0; c < 3; c++) rgb[3 * i + c] = img.data[4 * i + c];
    }
    return { kind: "depth", values, w, h, metric: true, points: cloud, rgb };
  }
}

/** Port of recover_shift (estimator.py): 1-D Levenberg-Marquardt on a 64x64 nearest-neighbour sample. */
function recoverShift(points, mask, w, h) {
  const aspect = w / h;
  const spanX = aspect / Math.sqrt(1 + aspect * aspect), spanY = 1 / Math.sqrt(1 + aspect * aspect);
  const lin = (span, n, i) => (n === 1 ? 0 : -span * (n - 1) / n + (2 * span * (n - 1) / n) * i / (n - 1));
  const xy = [], z = [], uv = [];
  for (let a = 0; a < 64; a++) {
    const y = Math.min(Math.floor(a * (h / 64)), h - 1);
    for (let b = 0; b < 64; b++) {
      const x = Math.min(Math.floor(b * (w / 64)), w - 1);
      const i = y * w + x;
      if (!mask[i]) continue;
      xy.push(points[3 * i], points[3 * i + 1]);
      z.push(points[3 * i + 2]);
      uv.push(lin(spanX, w, x), lin(spanY, h, y));
    }
  }
  if (z.length < 2) return 0;
  const residual = (shift) => {
    const n = z.length, proj = new Float64Array(2 * n);
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const zz = z[i] + shift;
      proj[2 * i] = xy[2 * i] / zz;
      proj[2 * i + 1] = xy[2 * i + 1] / zz;
      num += proj[2 * i] * uv[2 * i] + proj[2 * i + 1] * uv[2 * i + 1];
      den += proj[2 * i] ** 2 + proj[2 * i + 1] ** 2;
    }
    const f = num / den;
    for (let i = 0; i < 2 * n; i++) proj[i] = f * proj[i] - uv[i];
    return proj;
  };
  const cost = (r) => r.reduce((a, v) => a + v * v, 0) / 2;
  let s = 0, r = residual(s), c = cost(r), lambda = 1e-3;
  for (let it = 0; it < 100; it++) {
    const eps = 1e-6 * Math.max(1, Math.abs(s));
    const r2 = residual(s + eps);
    let jj = 0, jr = 0;
    for (let i = 0; i < r.length; i++) {
      const j = (r2[i] - r[i]) / eps;
      jj += j * j;
      jr += j * r[i];
    }
    if (!(jj > 0)) break;
    const sNew = s - jr / (jj * (1 + lambda));
    const rNew = residual(sNew), cNew = cost(rNew);
    if (Number.isFinite(cNew) && cNew < c) {
      const done = (c - cNew) < 1e-3 * c;
      s = sNew; r = rNew; c = cNew; lambda /= 10;
      if (done) break;
    } else {
      lambda *= 10;
      if (lambda > 1e8) break;
    }
  }
  return s;
}

// --- background removal ---------------------------------------------------

/** background_removal/rvm_mobilenetv3/remover.py: recurrent; RGB [0, 1]; states r1-r4 fed back each frame. */
class Rvm extends Runner {
  constructor(...a) {
    super(...a);
    this.reset();
  }

  reset() {
    this.rec = null;
  }

  preprocess(src, W, H) {
    const { w, h } = capSize(W, H, this.s.max_side);
    if (this.size !== `${w}x${h}`) { this.size = `${w}x${h}`; this.reset(); }
    const zero = () => this.tensor(new Float32Array(1), [1, 1, 1, 1]);
    const [r1i, r2i, r3i, r4i] = this.rec ?? [zero(), zero(), zero(), zero()];
    const feeds = {
      src: this.tensor(toCHW(resample(src, w, h)), [1, 3, h, w]),
      r1i, r2i, r3i, r4i,
      downsample_ratio: this.tensor(Float32Array.from([Math.min(512 / Math.max(h, w), 1)]), [1]),
    };
    return { feeds, meta: { w, h } };
  }

  async run(src, W, H) {
    const t0 = performance.now();
    const { feeds, meta } = this.preprocess(src, W, H);
    const t1 = performance.now();
    const out = await this.session.run(feeds);
    const t2 = performance.now();
    feeds.src.dispose?.();
    feeds.downsample_ratio.dispose?.();
    this.rec?.forEach((t) => t.dispose?.());
    this.rec = ["r1o", "r2o", "r3o", "r4o"].map((k) => out[k]);
    const pha = tensorFloat(out.pha);
    const values = Float32Array.from(pha, (v) => Math.min(Math.max(v, 0), 1));
    out.fgr?.dispose?.();
    return { result: { kind: "alpha", values, w: meta.w, h: meta.h }, ms: { pre: t1 - t0, infer: t2 - t1, post: performance.now() - t2 } };
  }
}


// --- super-resolution -------------------------------------------------------

/**
 * tools/mlmc/sr.py SuperRes: the frame is first downscaled (cv2 INTER_CUBIC) to the
 * low-resolution input — long side ``lr_max_side`` (1280x720 -> 320x180, the
 * Python deployment setting) — reflect-padded to ``pad_multiple``, RGB [0, 1];
 * output x4, clipped, rounded. Smaller images are upscaled as they are.
 */
class SuperRes extends Runner {
  preprocess(src, W, H) {
    const full = pixels(src, W, H);
    const r = Math.min(1, (this.s.lr_max_side || 320) / Math.max(W, H));
    const w = Math.max(1, Math.round(W * r)), h = Math.max(1, Math.round(H * r));
    const lr = r < 1 ? cv2ResizeCubic(full, w, h) : full;
    const m = this.s.pad_multiple || 1, ph = h + ((m - (h % m)) % m), pw = w + ((m - (w % m)) % m);
    const refl = (i, n) => (i < n ? i : 2 * (n - 1) - i); // BORDER_REFLECT_101
    const x = new Float32Array(3 * ph * pw);
    for (let y = 0; y < ph; y++) {
      const sy = refl(y, h);
      for (let xx = 0; xx < pw; xx++) {
        const o = 4 * (sy * w + refl(xx, w));
        for (let c = 0; c < 3; c++) x[c * ph * pw + y * pw + xx] = Math.fround(lr.data[o + c] / 255);
      }
    }
    return { feeds: { [this.inputName]: this.tensor(x, [1, 3, ph, pw]) }, meta: { lr, w, h } };
  }

  postprocess(out, { lr, w, h }) {
    const t = out[this.session.outputNames[0]];
    const v = tensorFloat(t), [, , PH, PW] = t.dims, S = 4, ow = w * S, oh = h * S;
    const data = new Uint8ClampedArray(ow * oh * 4);
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const o = 4 * (y * ow + x);
        for (let c = 0; c < 3; c++) {
          const q = Math.fround(Math.min(Math.max(v[c * PH * PW + y * PW + x], 0), 1) * 255);
          data[o + c] = roundEven(q);
        }
        data[o + 3] = 255;
      }
    }
    return { kind: "sr", w: ow, h: oh, data, lr, scale: S };
  }
}

// --- semantic segmentation ---------------------------------------------------

/**
 * tools/mlmc/segmenters/hf_semantic.py (SegFormer): cv2 INTER_LINEAR to the fixed input,
 * ImageNet mean/std; class logits upsampled (bilinear) to the source size for the
 * classes that are top-2 somewhere at low resolution, then argmax.
 */
class HfSemantic extends Runner {
  preprocess(src, W, H) {
    const [, , th, tw] = this.model.input_shape;
    const img = cv2ResizeLinear(pixels(src, W, H), tw, th, { width: tw, height: th, data: new Uint8ClampedArray(tw * th * 4) });
    return { feeds: { [this.inputName]: this.tensor(toCHW(img, { mean: IMAGENET_MEAN, std: IMAGENET_STD }), [1, 3, th, tw]) } };
  }

  postprocess(out, meta, W, H) {
    const t = out[this.session.outputNames[0]];
    const z = tensorFloat(t), [, C, lh, lw] = t.dims, n = lh * lw;
    const cand = new Set();
    for (let i = 0; i < n; i++) {
      let a = -1, b = -1;
      for (let c = 0; c < C; c++) {
        const v = z[c * n + i];
        if (a < 0 || v > z[a * n + i]) { b = a; a = c; } else if (b < 0 || v > z[b * n + i]) b = c;
      }
      cand.add(a);
      cand.add(b);
    }
    const ids = [...cand].sort((p, q) => p - q);
    const { w, h } = capSize(W, H, this.s.max_side);
    // cv2.resize INTER_LINEAR (half-pixel centres, clamped), evaluated only for the candidates
    const ax = (sn, dn) => {
      const i0 = new Int32Array(dn), i1 = new Int32Array(dn), f = new Float32Array(dn);
      for (let d = 0; d < dn; d++) {
        let s = (d + 0.5) * (sn / dn) - 0.5;
        s = Math.min(Math.max(s, 0), sn - 1);
        i0[d] = Math.floor(s); i1[d] = Math.min(i0[d] + 1, sn - 1); f[d] = s - i0[d];
      }
      return { i0, i1, f };
    };
    const X = ax(lw, w), Y = ax(lh, h);
    const classes = new Uint8Array(w * h), count = new Float64Array(C);
    for (let y = 0; y < h; y++) {
      const r0 = Y.i0[y] * lw, r1 = Y.i1[y] * lw, fy = Y.f[y];
      for (let x = 0; x < w; x++) {
        const a = r0 + X.i0[x], b = r0 + X.i1[x], c = r1 + X.i0[x], d = r1 + X.i1[x], fx = X.f[x];
        let best = -Infinity, bi = 0;
        for (const k of ids) {
          const o = k * n;
          const top = z[o + a] + (z[o + b] - z[o + a]) * fx, bot = z[o + c] + (z[o + d] - z[o + c]) * fx;
          const v = top + (bot - top) * fy;
          if (v > best) { best = v; bi = k; }
        }
        classes[y * w + x] = bi;
        count[bi]++;
      }
    }
    const names = this.ctx.labels[this.s.labels];
    const stats = [];
    count.forEach((k, i) => { if (k) stats.push({ id: i, name: names[i].trim(), frac: k / (w * h) }); });
    stats.sort((p, q) => q.frac - p.frac);
    return { kind: "semantic", w, h, classes, names, stats };
  }
}

// --- whole-body pose ---------------------------------------------------------

/**
 * tools/mlmc/posers/rtmpose.py (DWPose / RTMPose, SimCC): person boxes from a detector
 * in the catalog (D-FINE-N), padding 1.25, aspect-corrected affine warp (cv2.warpAffine
 * INTER_LINEAR) to the model input, RGB mean/std; x / y = argmax / split ratio.
 * Float32 arithmetic of the crop follows the Python runner.
 */
class RtmPose extends Runner {
  async init({ loadModel }) {
    this.det = await loadModel(this.s.detector || "dfine_n", { score_thr: this.s.score_thr });
  }

  release() {
    this.det?.release?.();
    this.det?.session?.release?.();
    this.det = null;
  }

  async run(src, W, H) {
    const f = Math.fround, t0 = performance.now();
    this.det.s = { ...this.det.s, score_thr: this.s.score_thr }; // the page's threshold slider
    const det = (await this.det.run(src, W, H)).result.items
      .filter((d) => d.label === "person").sort((a, b) => b.score - a.score).slice(0, this.s.max_people || 20);
    const [, , mh, mw] = this.model.input_shape;
    const full = pixels(src, W, H), n = det.length;
    const MEAN = [123.675, 116.28, 103.53].map(f), STD = [58.395, 57.12, 57.375].map(f);
    const x = new Float32Array(n * 3 * mh * mw), crops = [];
    det.forEach((d, i) => {
      const [x1, y1, x2, y2] = d.box.map(f);
      const cx = f(f(x1 + x2) / 2), cy = f(f(y1 + y2) / 2);
      let sw = f(f(x2 - x1) * 1.25), sh = f(f(y2 - y1) * 1.25);
      const ar = mw / mh;
      if (sw > f(sh * ar)) sh = f(sw / ar); else sw = f(sh * ar);
      const s = f(mw / sw);
      const M = [s, 0, f(mw / 2 - f(s * cx)), 0, s, f(mh / 2 - f(s * cy))];
      const img = cv2WarpAffineLinear(full, M, mw, mh);
      for (let c = 0; c < 3; c++) {
        const o = (i * 3 + c) * mh * mw;
        for (let p = 0; p < mh * mw; p++) x[o + p] = f(f(img.data[4 * p + c] - MEAN[c]) / STD[c]);
      }
      crops.push({ cx, cy, sw, sh });
    });
    const t1 = performance.now();
    if (!n) return { result: { kind: "poses", items: [] }, ms: { pre: t1 - t0, infer: 0, post: 0 } };
    const out = await this.session.run({ [this.inputName]: this.tensor(x, [n, 3, mh, mw]) });
    const t2 = performance.now();
    const [xn, yn] = this.session.outputNames;
    const sx = tensorFloat(out[xn]), sy = tensorFloat(out[yn]);
    const K = out[xn].dims[1], LX = out[xn].dims[2], LY = out[yn].dims[2], split = f(this.s.split_ratio || 2);
    const items = det.map((d, i) => {
      const { cx, cy, sw, sh } = crops[i], keypoints = [];
      for (let k = 0; k < K; k++) {
        const ox = (i * K + k) * LX, oy = (i * K + k) * LY;
        let ax = 0, ay = 0;
        for (let j = 1; j < LX; j++) if (sx[ox + j] > sx[ox + ax]) ax = j;
        for (let j = 1; j < LY; j++) if (sy[oy + j] > sy[oy + ay]) ay = j;
        const px = f(ax / split), py = f(ay / split);
        const X = f(f(f(f(px / mw) * sw) + cx) - f(sw / 2)), Y = f(f(f(f(py / mh) * sh) + cy) - f(sh / 2));
        keypoints.push([X, Y, f(f(0.5) * f(sx[ox + ax] + sy[oy + ay]))]);
      }
      return { box: d.box, score: d.score, keypoints };
    });
    return { result: { kind: "poses", items }, ms: { pre: t1 - t0, infer: t2 - t1, post: performance.now() - t2 } };
  }
}

const roundEven = roundHalfEven;

export const RUNNERS = {
  timm_classifier: TimmClassifier,
  hf_detr: HfDetr,
  yolox: Yolox,
  yolo_e2e: YoloE2E,
  yolo_e2e_pose: YoloE2EPose,
  yunet: YuNet,
  hf_depth: HfDepth,
  moge2: MoGe2,
  rvm: Rvm,
  ppocr: PPOCR,
  sam2: Sam2,
  super_res: SuperRes,
  hf_semantic: HfSemantic,
  rtmpose: RtmPose,
};

export function createRunner(ort, session, model, ctx) {
  const R = RUNNERS[model.runner];
  if (!R) throw new Error(`no JavaScript runner '${model.runner}'`);
  return new R(ort, session, model, ctx);
}
