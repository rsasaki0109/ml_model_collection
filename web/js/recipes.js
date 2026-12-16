// Pipeline recipes: fixed chains of catalog models, run in the browser like a model.
//
// A recipe is shown as a card of the "Pipelines" task. Its catalog-like entry
// lists the models it runs (``requires``: downloaded, cached and sized like
// DWPose's person detector) and the license of the whole chain, which is the
// most restrictive of its parts. Each run reports the time of every stage.

import { hslRgb } from "./render.js";
import { labelColor } from "./imgproc.js";

/** name -> stages (catalog models, in order), runner and settings. */
export const RECIPES = [
  { name: "recipe_face_blur", stages: ["yunet_n"], runner: "face_blur", settings: { score_thr: 0.5, block: 7 } },
  { name: "recipe_labeled_3d", stages: ["moge2_vits", "segformer_b0_ade"], runner: "labeled_3d", settings: {} },
];

const RANK = { permissive: 0, copyleft: 1, unknown: 2, restricted: 3 };

/** The license of a chain: the most restrictive weights license of its models, and where it comes from. */
export function chainLicense(models) {
  const worst = models.reduce((a, m) => (RANK[m.license.weights_category] > RANK[a.license.weights_category] ? m : a));
  const names = [...new Set(models.map((m) => m.license.weights ?? "unknown"))];
  return {
    code: [...new Set(models.map((m) => m.license.code ?? "unknown"))].join(" + "),
    weights: names.join(" + "),
    weights_category: worst.license.weights_category,
    from: worst,
  };
}

/**
 * Catalog-like entries for the recipes whose models are all in ``catalog``.
 * ``t`` translates the name and summary (they follow the page language).
 */
export function recipeEntries(catalog, t) {
  const byName = (n) => catalog.models.find((m) => m.name === n);
  return RECIPES.filter((r) => r.stages.every(byName)).map((r) => {
    const parts = r.stages.map(byName);
    const lic = chainLicense(parts);
    return {
      name: r.name,
      recipe: true,
      task: "pipeline",
      runner: r.runner,
      settings: { ...r.settings },
      requires: r.stages,
      license: lic,
      license_file: parts.find((m) => m.license_file && m === lic.from)?.license_file ?? null,
      page: "web#pipeline-recipes",
      get display_name() { return t(`recipe.${r.name}.name`); },
      get summary() { return `${t(`recipe.${r.name}.summary`)} ${parts.map((m) => m.display_name).join(" → ")}.`; },
    };
  });
}

const msOf = (o) => o.ms.pre + o.ms.infer + o.ms.post;

class Recipe {
  constructor(model, ctx) {
    this.model = model;
    this.s = model.settings || {};
    this.ctx = ctx;
    this.session = null;
    this.parts = [];
  }

  async init({ loadModel }) {
    for (const name of this.model.requires) this.parts.push(await loadModel(name, this.partSettings(name)));
  }

  partSettings() { return {}; }

  release() {
    for (const p of this.parts) { p.release?.(); p.session?.release?.(); }
    this.parts = [];
  }

  reset() { for (const p of this.parts) p.reset?.(); }

  /** Run the stages in order on the same frame; returns [outputs], and the per-stage times as ``stages``. */
  async runParts(src, W, H) {
    const outs = [];
    for (const p of this.parts) outs.push(await p.run(src, W, H));
    const stages = outs.map((o, i) => ({ name: this.parts[i].model.display_name, ms: msOf(o) }));
    return { outs, stages };
  }
}

/** YuNet faces -> mosaic over each face (drawn by render.js, so the snapshot is anonymized too). */
class FaceBlur extends Recipe {
  partSettings() { return { score_thr: this.s.score_thr }; }

  async run(src, W, H) {
    this.parts[0].s = { ...this.parts[0].s, score_thr: this.s.score_thr }; // the page's threshold slider
    const t0 = performance.now();
    const { outs, stages } = await this.runParts(src, W, H);
    const items = outs[0].result.items;
    const ms = performance.now() - t0;
    return {
      result: { kind: "anonymized", items, block: this.s.block, stages },
      ms: { pre: 0, infer: ms, post: 0 },
    };
  }
}

/** MoGe-2 point map + SegFormer classes sampled at each point: a labelled 3D point cloud. */
class Labeled3d extends Recipe {
  async run(src, W, H) {
    const t0 = performance.now();
    const { outs, stages } = await this.runParts(src, W, H);
    const t1 = performance.now();
    const depth = outs[0].result, sem = outs[1].result;
    const { w, h } = depth, n = w * h;
    const labels = new Uint8Array(n), classRgb = new Uint8Array(3 * n);
    const pal = sem.names.map((nm) => hslRgb(labelColor(nm.trim())));
    for (let y = 0; y < h; y++) {
      const sy = Math.min(sem.h - 1, Math.floor(((y + 0.5) * sem.h) / h));
      for (let x = 0; x < w; x++) {
        const sx = Math.min(sem.w - 1, Math.floor(((x + 0.5) * sem.w) / w));
        const i = y * w + x, c = sem.classes[sy * sem.w + sx];
        labels[i] = c;
        classRgb.set(pal[c], 3 * i);
      }
    }
    stages.push({ name: "labels → points", ms: performance.now() - t1 });
    return {
      result: { ...depth, semantic: sem, labels, classRgb, stages },
      ms: { pre: 0, infer: performance.now() - t0, post: 0 },
    };
  }
}

const RECIPE_RUNNERS = { face_blur: FaceBlur, labeled_3d: Labeled3d };

export function createRecipe(model, ctx) {
  const R = RECIPE_RUNNERS[model.runner];
  if (!R) throw new Error(`no recipe runner '${model.runner}'`);
  return new R(model, ctx);
}
