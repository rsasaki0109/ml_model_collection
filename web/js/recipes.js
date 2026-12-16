// Pipeline recipes: fixed chains of catalog models, run in the browser like a model.
//
// A recipe is shown as a card of the "Pipelines" task. Its catalog-like entry
// lists the models it runs (``requires``: downloaded, cached and sized like
// DWPose's person detector) and the license of the whole chain, which is the
// most restrictive of its parts. Each run reports the time of every stage.

import { hslRgb } from "./render.js";
import { labelColor } from "./imgproc.js";
import { LineCounter, createTracker } from "./tracker.js";
import { RepCounter } from "./reps.js";

// tracking/<tracker>/model.yaml (tracker:): detector boxes down to 0.1, the pedestrians' aspect limit, and the
// published defaults (ByteTrack: tools/demo_track.py; OC-SORT: OCSort(...)). Checked by tests/web/tracker.spec.mjs.
export const TRACKERS = {
  bytetrack: {
    display: "ByteTrack", det_score_floor: 0.1, aspect_ratio_max: 1.6,
    params: { track_thresh: 0.5, low_thresh: 0.1, match_thresh: 0.8, second_thresh: 0.5, unconfirmed_thresh: 0.7, track_buffer: 30, min_box_area: 10 },
  },
  ocsort: {
    display: "OC-SORT", det_score_floor: 0.1, aspect_ratio_max: 1.6,
    params: { det_thresh: 0.6, max_age: 30, min_hits: 3, iou_threshold: 0.3, delta_t: 3, inertia: 0.2, min_box_area: 10 },
  },
};

/** name -> stages (catalog models, in order), runner and settings. */
export const RECIPES = [
  { name: "recipe_face_blur", stages: ["yunet_n"], runner: "face_blur", settings: { score_thr: 0.5, block: 7 } },
  { name: "recipe_people_count", stages: ["dfine_n"], runner: "people_count", settings: { tracker: "bytetrack", line_axis: "x", line_pos: 0.5, trail: 30 } },
  { name: "recipe_people_count_ocsort", stages: ["dfine_n"], runner: "people_count", settings: { tracker: "ocsort", line_axis: "x", line_pos: 0.5, trail: 30 } },
  { name: "recipe_rep_count", stages: ["dwpose_s"], runner: "rep_count", settings: { exercise: "squat", max_people: 3 } },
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
    const all = [];  // the stages and the models they load (DWPose: its person detector)
    const add = (m) => { if (m && !all.includes(m)) { all.push(m); (m.requires || []).map(byName).forEach(add); } };
    parts.forEach(add);
    const lic = chainLicense(all);
    return {
      name: r.name,
      recipe: true,
      task: "pipeline",
      runner: r.runner,
      settings: { ...r.settings },
      requires: r.stages,
      license: lic,
      license_file: all.find((m) => m.license_file && m === lic.from)?.license_file ?? null,
      page: "web#pipeline-recipes",
      get display_name() { return t(`recipe.${r.name}.name`); },
      get summary() { return `${t(`recipe.${r.name}.summary`)} ${parts.map((m) => m.display_name).join(" → ")}.`; },
    };
  });
}

const msOf = (o) => o.ms.pre + o.ms.infer + o.ms.post;
/** A recipe's time: the sum of its stages (a stage shared with the other compare panel counts in both). */
const cost = (stages) => ({ pre: 0, infer: stages.reduce((a, st) => a + st.ms, 0), post: 0 });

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

  /**
   * Run the stages in order on the same frame; returns [outputs], and the per-stage times as ``stages``.
   * In compare mode both panels get the same frame object: a stage with the same model and
   * settings (two trackers on D-FINE-N) runs once, and the other panel reuses its output
   * (``src._shared``, set per frame by the page; the outputs are not modified downstream).
   */
  async runParts(src, W, H) {
    const outs = [], shared = [];
    for (const p of this.parts) {
      const key = `${p.model.name} ${JSON.stringify(p.s)}`, cache = src._shared;
      let run = cache?.get(key);
      shared.push(Boolean(run));
      if (!run) {
        run = p.run(src, W, H);
        cache?.set(key, run);
      }
      outs.push(await run);
    }
    const stages = outs.map((o, i) => ({ name: this.parts[i].model.display_name, ms: msOf(o), shared: shared[i] }));
    return { outs, stages };
  }
}

/** YuNet faces -> mosaic over each face (drawn by render.js, so the snapshot is anonymized too). */
class FaceBlur extends Recipe {
  partSettings() { return { score_thr: this.s.score_thr }; }

  async run(src, W, H) {
    this.parts[0].s = { ...this.parts[0].s, score_thr: this.s.score_thr }; // the page's threshold slider
    const { outs, stages } = await this.runParts(src, W, H);
    const items = outs[0].result.items;
    return {
      result: { kind: "anonymized", items, block: this.s.block, stages },
      ms: cost(stages),
    };
  }
}

/** MoGe-2 point map + SegFormer classes sampled at each point: a labelled 3D point cloud. */
class Labeled3d extends Recipe {
  async run(src, W, H) {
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
      ms: cost(stages),
    };
  }
}

/**
 * D-FINE-N people -> ByteTrack or OC-SORT (tracker.js, checked against tools/mlmc/tracking.py) -> line counter.
 * Stateful: tracks, trails and counts carry over frames until reset() (a new video, camera or photo).
 */
class PeopleCount extends Recipe {
  get cfg() { return TRACKERS[this.s.tracker]; }

  partSettings() { return { score_thr: this.cfg.det_score_floor }; }

  async init(ctx) {
    await super.init(ctx);
    this.tracker = createTracker(this.s.tracker, this.cfg.params);
    this.lastSeen = new Map();
    this.counter = new LineCounter(this.s.line_axis, this.s.line_pos);
    this.trails = new Map();
  }

  reset() {
    super.reset();
    this.tracker?.reset();
    this.counter?.reset();
    this.trails?.clear();
    this.lastSeen?.clear();
  }

  /** Move the counting line (counts start again). */
  setLine(axis, pos) {
    this.s = { ...this.s, line_axis: axis, line_pos: pos };
    this.counter.set(axis, pos);
  }

  async run(src, W, H) {
    const { outs, stages } = await this.runParts(src, W, H);
    const t1 = performance.now();
    const dets = outs[0].result.items.filter((d) => d.label === "person");
    const tracks = this.tracker.update(dets)
      .filter((t) => (t.box[2] - t.box[0]) / Math.max(t.box[3] - t.box[1], 1e-6) <= this.cfg.aspect_ratio_max);
    const crossed = this.counter.update(tracks, W, H);
    const step = this.tracker.frame;
    for (const t of tracks) {
      const tr = this.trails.get(t.id) ?? [];
      tr.push([(t.box[0] + t.box[2]) / 2, t.box[3]]);
      if (tr.length > this.s.trail) tr.shift();
      this.trails.set(t.id, tr);
      this.lastSeen.set(t.id, step);
    }
    for (const [id, k] of this.lastSeen) if (step - k > 30) { this.trails.delete(id); this.lastSeen.delete(id); }
    stages.push({ name: this.cfg.display, ms: performance.now() - t1 });
    return {
      result: {
        kind: "tracks",
        items: tracks,
        trails: tracks.map((t) => [t.id, this.trails.get(t.id).slice()]),
        crossed,
        line: { axis: this.counter.axis, pos: this.counter.pos },
        counts: { fwd: this.counter.fwd, back: this.counter.back, seen: this.counter.seen.size },
        stages,
      },
      ms: cost(stages),
    };
  }
}

/**
 * DWPose-s body keypoints (person boxes from D-FINE-N) -> repetition counter (reps.js):
 * squats, push-ups or curls of the person in front of the camera. Stateful like PeopleCount.
 */
class RepCount extends Recipe {
  partSettings() { return { max_people: this.s.max_people }; }

  async init(ctx) {
    await super.init(ctx);
    this.counter = new RepCounter(this.s.exercise);
  }

  reset() {
    super.reset();
    this.counter?.reset();
  }

  /** Change the exercise (the count starts again). */
  setExercise(name) {
    this.s = { ...this.s, exercise: name };
    this.counter.setExercise(name);
  }

  async run(src, W, H) {
    const { outs, stages } = await this.runParts(src, W, H);
    const t1 = performance.now();
    const poses = outs[0].result.items;
    const st = this.counter.update(poses);
    stages.push({ name: "reps", ms: performance.now() - t1 });
    return {
      result: { kind: "reps", poses, ...st, stages },
      ms: cost(stages),
    };
  }
}

const RECIPE_RUNNERS = { face_blur: FaceBlur, labeled_3d: Labeled3d, people_count: PeopleCount, rep_count: RepCount };

export function createRecipe(model, ctx) {
  const R = RECIPE_RUNNERS[model.runner];
  if (!R) throw new Error(`no recipe runner '${model.runner}'`);
  return new R(model, ctx);
}
