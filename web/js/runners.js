// JavaScript ports of the Python runners' pre/post-processing.
//
// Each runner mirrors one Python file (named in its comment) and returns the
// same kind of result as the task's Python result type, in source pixels:
//   classes   {kind: "classes", items: [{name, score}]}
//   boxes     {kind: "boxes", items: [{box: [x1, y1, x2, y2], score, label}]}
//   faces     {kind: "faces", items: [{box, score, landmarks: [[x, y] x5]}]}
//   poses     {kind: "poses", items: [{box, score, keypoints: [[x, y, conf] x17]}]}
//   depth     {kind: "depth", values: Float32Array, w, h, metric: bool}
//   alpha     {kind: "alpha", values: Float32Array, w, h}
//   text      {kind: "text", items: [{poly, text, score}]}            (ocr.js)
//   mask      {kind: "mask", w, h, mask: Uint8Array, score, points}   (sam.js)

import {
  cropImage, cv2ResizeLinear, letterbox, nms, pilResize, pixels, resample, tensorFloat, toCHW,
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
    const image = this.tensor(toCHW(resample(src, w, h)), [1, 3, h, w]);
    const n = this.tensor(BigInt64Array.from([BigInt(this.s.num_tokens)]), [], "int64");
    return { feeds: { image, num_tokens: n }, meta: { w, h } };
  }

  postprocess(out, { w, h }) {
    const names = this.session.outputNames;
    const pick = (key, i) => out[names.find((n) => n.includes(key)) ?? names[i]];
    const points = tensorFloat(pick("points", 0));
    const maskP = tensorFloat(pick("mask", 2));
    const scale = tensorFloat(pick("scale", 3))[0];
    const mask = Uint8Array.from(maskP, (v) => (v > 0.5 ? 1 : 0));
    const shift = recoverShift(points, mask, w, h);
    const values = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const d = (points[3 * i + 2] + shift) * scale;
      values[i] = mask[i] && d > 0 ? d : Infinity;
    }
    return { kind: "depth", values, w, h, metric: true };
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
};

export function createRunner(ort, session, model, ctx) {
  const R = RUNNERS[model.runner];
  if (!R) throw new Error(`no JavaScript runner '${model.runner}'`);
  return new R(ort, session, model, ctx);
}
