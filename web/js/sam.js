// SAM 2-family promptable segmentation (SAM2.1-Hiera-T, EdgeTAM): port of
// tools/mlmc/segmenters/sam2_prompted.py, prompted with the user's taps.
//
// Two graphs (onnx-community exports):
//   vision_encoder               pixel_values [1,3,1024,1024] -> image_embeddings.0/.1/.2
//   prompt_encoder_mask_decoder  points / labels / boxes in the 1024 x 1024 frame
//                                -> iou_scores [1,n,3], pred_masks [1,n,3,256,256]
// The encoder runs once per image (about 1 s on WebAssembly for EdgeTAM); each tap
// only re-runs the decoder (tens of milliseconds) on the kept embeddings.
//
// Result: {kind: "mask", w, h, mask: Uint8Array | null, score, area, box, points}
//   mask   w x h (the source size, long side capped at MASK_MAX), 1 = object
//   score  the decoder's predicted IoU of the chosen mask
//   points [{x, y, label}] in source pixels (label 1 = include, 0 = exclude)

import { cv2ResizeLinear, pixels, resizeBilinear, toCHW } from "./imgproc.js";

const S = 1024;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const MASK_MAX = 2048;
const DECODER = "prompt_encoder_mask_decoder.onnx";

/** Cheap fingerprint of an RGBA buffer (to skip re-encoding an unchanged frame). */
function fingerprint(data) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < data.length; i += 61) h = Math.imul(h ^ data[i], 16777619) >>> 0;
  return h;
}

export class Sam2 {
  constructor(ort, session, model) {
    this.ort = ort;
    this.session = session; // vision encoder
    this.model = model;
    this.s = model.settings || {};
    this.points = []; // {x, y, label}, x / y in 0..1 of the source
    this.emb = null;
    this.key = null;
  }

  /** extra: {files: {name: Uint8Array}, createSession(bytes, name) -> session} */
  async init({ files, createSession }) {
    this.dec = await createSession(files[DECODER], DECODER);
  }

  release() {
    this.dec?.release?.();
    this.dec = null;
    this.emb = null;
  }

  /** New source (another image, the camera, ...): forget the prompts and the encoded frame. */
  reset() {
    this.points = [];
    this.key = null;
  }

  /** Add a prompt at (x, y) in 0..1 of the source; label 1 = include, 0 = exclude. */
  addPoint(x, y, label = 1) {
    this.points.push({ x, y, label });
  }

  undo() {
    this.points.pop();
  }

  clear() {
    this.points = [];
  }

  /** Encode the frame (unless it is the one already encoded), then decode the prompts. */
  async run(src, W, H) {
    const t0 = performance.now();
    const img = { width: S, height: S, data: new Uint8ClampedArray(S * S * 4) };
    cv2ResizeLinear(pixels(src, W, H), S, S, img);
    const key = `${W}x${H}:${fingerprint(img.data)}`;
    let pre = performance.now() - t0, enc = 0;
    if (key !== this.key || !this.emb) {
      const x = toCHW(img, { mean: MEAN, std: STD });
      const t1 = performance.now();
      pre = t1 - t0;
      const feeds = { [this.session.inputNames[0]]: new this.ort.Tensor("float32", x, [1, 3, S, S]) };
      const out = await this.session.run(feeds);
      this.emb = {};
      for (const name of this.session.outputNames) this.emb[name] = out[name];
      this.key = key;
      enc = performance.now() - t1;
    }
    this.W = W;
    this.H = H;
    const r = await this.decode();
    r.ms.pre = pre;
    r.ms.infer += enc;
    return r;
  }

  /** Decoder only, on the last encoded frame: what a tap runs. */
  async decode() {
    const { W, H } = this;
    const pts = this.points;
    const points = pts.map((p) => ({ x: p.x * W, y: p.y * H, label: p.label }));
    const empty = { kind: "mask", w: 0, h: 0, mask: null, score: 0, area: 0, box: null, points };
    if (!pts.length || !this.emb || !this.dec) return { result: empty, ms: { pre: 0, infer: 0, post: 0 } };
    const t0 = performance.now();
    const n = pts.length;
    const xy = new Float32Array(2 * n), lab = new BigInt64Array(n);
    // the Python runner scales source pixels by S / w (float32)
    const sx = Math.fround(S / W), sy = Math.fround(S / H);
    pts.forEach((p, i) => {
      xy[2 * i] = Math.fround(Math.fround(p.x * W) * sx);
      xy[2 * i + 1] = Math.fround(Math.fround(p.y * H) * sy);
      lab[i] = BigInt(p.label);
    });
    const T = this.ort.Tensor;
    // a copy of the image embedding: ONNX Runtime's worker takes the buffers it is sent
    const emb = Object.fromEntries(Object.entries(this.emb).map(([k, v]) => [k, new T(v.type, v.data.slice(), v.dims)]));
    const feeds = {
      ...emb,
      input_points: new T("float32", xy, [1, 1, n, 2]),
      input_labels: new T("int64", lab, [1, 1, n]),
      input_boxes: new T("float32", new Float32Array(0), [1, 0, 4]),
    };
    const out = await this.dec.run(feeds, ["iou_scores", "pred_masks"]);
    const t1 = performance.now();
    const iou = out.iou_scores.data, pred = out.pred_masks.data;
    const [mh, mw] = out.pred_masks.dims.slice(-2);
    let best = 0;
    for (let k = 1; k < 3; k++) if (iou[k] > iou[best]) best = k;
    const logits = pred.subarray(best * mh * mw, (best + 1) * mh * mw);
    // cv2.resize(INTER_LINEAR) to the source size, then > 0
    const r = Math.min(1, MASK_MAX / Math.max(W, H));
    const w = Math.max(1, Math.round(W * r)), h = Math.max(1, Math.round(H * r));
    const up = resizeBilinear(logits, mw, mh, w, h);
    const mask = new Uint8Array(w * h);
    let area = 0, x1 = w, y1 = h, x2 = -1, y2 = -1;
    for (let y = 0, i = 0; y < h; y++) {
      for (let x = 0; x < w; x++, i++) {
        if (up[i] > 0) {
          mask[i] = 1;
          area++;
          if (x < x1) x1 = x;
          if (x > x2) x2 = x;
          if (y < y1) y1 = y;
          if (y > y2) y2 = y;
        }
      }
    }
    const box = area ? [x1 / r, y1 / r, (x2 + 1) / r, (y2 + 1) / r] : null;
    const result = { kind: "mask", w, h, mask, score: iou[best], area: area / (w * h), box, points };
    return { result, ms: { pre: 0, infer: t1 - t0, post: performance.now() - t1 } };
  }
}
