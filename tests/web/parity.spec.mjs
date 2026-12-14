// The JavaScript runners must reproduce the Python runners: same detections,
// same classes, same masks, on the same image (golden files: make_golden.py).
import fs from "node:fs";
import { test, expect } from "@playwright/test";
import { fixture, runOnFixture, watchErrors } from "./helpers.mjs";

const MODELS = ["yunet_n", "mobilenetv4_conv_small", "yolox_s", "yolo26n_pose", "rvm_mobilenetv3",
  "ppocrv5_mobile_en", "ppocrv6_small", "ppocrv6_tiny", "edgetam", "sam21_hiera_tiny",
  "realesr_general_x4v3", "safmn_x4", "segformer_b0_ade", "dwpose_s"];
const MIN_IOU = 0.99;       // matched boxes (measured: 1.000 for these models)
// person boxes from D-FINE-N, whose served copy has float64 parts cast to float32:
// small boxes move by a fraction of a pixel (measured: IoU >= 0.985 on 20-px people)
const MIN_IOU_BY_MODEL = { dwpose_s: 0.97 };
const MAX_DSCORE = 0.01;    // matched scores (measured: <= 0.001)
const MAX_KPT_PX = 3;       // mean keypoint distance, confident keypoints
const MIN_CORR = 0.999;     // dense maps (measured: RVM identical)
const OCR_MIN_IOU = 0.9;    // text-line boxes (measured: within 1-2 px)
const OCR_SURE = 0.9;       // lines the reference reads with this confidence must read the same
const OCR_DSCORE = 0.05;    // recognition confidence (measured: <= 0.04)
const MASK_MIN_IOU = 0.98;  // SAM 2 masks from the same point prompts
const MASK_DSCORE = 0.02;   // SAM 2 predicted IoU
const SR_MIN_PSNR = 40;     // super-resolution output vs Python (dB, sampled pixels)
const SEG_MIN_AGREE = 0.99; // semantic class map: fraction of sampled pixels with the same class

const b64 = (s) => Uint8Array.from(Buffer.from(s, "base64"));

/** Run lengths (starting with 0s) -> 0/1 array. */
function unrle(runs) {
  const n = runs.reduce((s, v) => s + v, 0), out = new Uint8Array(n);
  let o = 0;
  runs.forEach((r, i) => { if (i % 2) out.fill(1, o, o + r); o += r; });
  return out;
}

const golden = (m) => JSON.parse(fs.readFileSync(new URL(`./golden/${m}.json`, import.meta.url), "utf8"));

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = w * h;
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
}

function corr(x, y) {
  const n = x.length;
  const mx = x.reduce((s, v) => s + v, 0) / n, my = y.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : (sxx === syy ? 1 : 0);
}

/** Each reference item matched to the unused JS item of the same label with the highest IoU. */
function matchItems(ref, got) {
  const used = new Set();
  return ref.map((r) => {
    let best = -1, bi = -1;
    got.forEach((g, i) => {
      if (used.has(i) || (r.label !== undefined && g.label !== r.label)) return;
      const v = iou(r.box, g.box);
      if (v > best) { best = v; bi = i; }
    });
    used.add(bi);
    return { ref: r, got: got[bi], iou: best };
  });
}

for (const model of MODELS) {
  test(`${model} matches the Python runner`, async ({ page }) => {
    const errors = watchErrors(page);
    const g = golden(model);
    const ref = g.result;
    const got = await runOnFixture(page, model, fixture(g.image.replace("fixtures/", "")));
    expect(got.kind).toBe(ref.kind);

    if (ref.kind === "sr") {
      expect([got.w, got.h], "output size").toEqual([ref.w, ref.h]);
      const a = b64(ref.rgb);
      let se = 0;
      for (let i = 0; i < a.length; i++) se += (a[i] - got.rgb[i]) ** 2;
      const psnr = se ? 10 * Math.log10(255 ** 2 / (se / a.length)) : Infinity;
      expect(psnr, "PSNR against the Python output (dB)").toBeGreaterThanOrEqual(SR_MIN_PSNR);
    } else if (ref.kind === "semantic") {
      expect([got.w, got.h], "map size").toEqual([ref.w, ref.h]);
      const a = b64(ref.classes);
      let same = 0;
      for (let i = 0; i < a.length; i++) same += a[i] === got.classes[i];
      expect(same / a.length, "pixels with the same class").toBeGreaterThanOrEqual(SEG_MIN_AGREE);
    } else if (ref.kind === "mask") {
      for (const c of ref.cases) {
        const r = await page.evaluate(async (pts) => {
          const m = await window.mlmcPrompt(pts);
          const runs = [];
          let cur = 0, n = 0;
          for (const v of m.mask) { if (v !== cur) { runs.push(n); cur = v; n = 0; } n++; }
          runs.push(n);
          return { w: m.w, h: m.h, score: m.score, runs };
        }, c.points);
        expect([r.w, r.h], "mask size").toEqual([c.w, c.h]);
        const a = unrle(c.rle), b = unrle(r.runs);
        let inter = 0, uni = 0;
        for (let i = 0; i < a.length; i++) { inter += a[i] & b[i]; uni += a[i] | b[i]; }
        expect(inter / uni, `mask IoU for ${JSON.stringify(c.points)}`).toBeGreaterThanOrEqual(MASK_MIN_IOU);
        expect(Math.abs(r.score - c.score), "predicted IoU").toBeLessThanOrEqual(MASK_DSCORE);
      }
    } else if (ref.kind === "text") {
      const bbox = (poly) => [Math.min(...poly.map((p) => p[0])), Math.min(...poly.map((p) => p[1])),
        Math.max(...poly.map((p) => p[0])), Math.max(...poly.map((p) => p[1]))];
      expect(got.items.map((i) => i.text).length, "number of text lines").toBe(ref.items.length);
      ref.items.forEach((r, i) => {
        const m = got.items[i]; // both are in reading order (sorted_boxes)
        expect(iou(bbox(r.poly), bbox(m.poly)), `box of "${r.text}"`).toBeGreaterThanOrEqual(OCR_MIN_IOU);
        if (r.score >= OCR_SURE) {
          expect(m.text, "recognised text").toBe(r.text);
          expect(Math.abs(m.score - r.score), `confidence of "${r.text}"`).toBeLessThanOrEqual(OCR_DSCORE);
        }
      });
    } else if (ref.kind === "classes") {
      expect(got.items[0].name, "top-1 class").toBe(ref.items[0].name);
      for (const r of ref.items) {
        const g = got.items.find((x) => x.name === r.name);
        expect(g, `${r.name} in the JS top-k`).toBeTruthy();
        expect(Math.abs(g.score - r.score), `${r.name} score`).toBeLessThanOrEqual(0.01);
      }
    } else if (ref.kind === "alpha" || ref.kind === "depth") {
      const idx = ref.grid.map((v, i) => i).filter((i) => ref.grid[i] != null && got.grid[i] != null);
      expect(idx.length).toBeGreaterThan(ref.grid.length * 0.9);
      const c = corr(idx.map((i) => ref.grid[i]), idx.map((i) => got.grid[i]));
      expect(c, "correlation with the Python map").toBeGreaterThanOrEqual(MIN_CORR);
    } else {
      expect(got.items.length, "number of detections").toBe(ref.items.length);
      for (const m of matchItems(ref.items, got.items)) {
        expect(m.iou, `IoU of ${JSON.stringify(m.ref.box)}`).toBeGreaterThanOrEqual(MIN_IOU_BY_MODEL[model] ?? MIN_IOU);
        expect(Math.abs(m.got.score - m.ref.score), "score").toBeLessThanOrEqual(MAX_DSCORE);
        if (ref.kind === "poses") {
          const d = m.ref.keypoints
            .map((k, j) => [k, m.got.keypoints[j]])
            .filter(([k]) => k[2] > 0.5)
            .map(([k, g]) => Math.hypot(k[0] - g[0], k[1] - g[1]));
          if (d.length) expect(d.reduce((s, v) => s + v, 0) / d.length, "mean keypoint distance (px)").toBeLessThanOrEqual(MAX_KPT_PX);
        }
      }
    }
    expect(errors).toEqual([]);
  });
}
