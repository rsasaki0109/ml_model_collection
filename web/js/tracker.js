// ByteTrack and OC-SORT. ByteTrack: a port of tools/mlmc/tracking.py ByteTracker (mode "xyah", no camera-motion
// compensation): two-stage IoU association that also uses low-score detections, with a
// constant-velocity Kalman filter on (centre x, centre y, aspect ratio, height).
// Both are checked against the Python trackers on recorded detections (tests/web/golden/<tracker>.json).
//
// No DOM: plain arrays in, plain objects out, so it also runs in Node for the tests.

const W_POS = 1 / 20, W_VEL = 1 / 160;

// --- small dense linear algebra (row-major arrays of arrays) ---------------------------------

const zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));
const T = (A) => A[0].map((_, j) => A.map((row) => row[j]));
function mm(A, B) {
  const n = A.length, m = B[0].length, k = B.length, C = zeros(n, m);
  for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) {
    const a = A[i][p];
    if (a === 0) continue;
    for (let j = 0; j < m; j++) C[i][j] += a * B[p][j];
  }
  return C;
}
const mv = (A, v) => A.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
const diag = (v) => v.map((x, i) => v.map((_, j) => (i === j ? x : 0)));

/** Solve S X = B (S square, partial pivoting). */
function solve(S, B) {
  const n = S.length, m = B[0].length;
  const A = S.map((row, i) => [...row, ...B[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      if (f === 0) continue;
      for (let j = c; j < n + m; j++) A[r][j] -= f * A[c][j];
    }
  }
  return A.map((row, i) => row.slice(n).map((x) => x / A[i][i]));
}

// --- Kalman filter (CVKalman, mode "xyah") ----------------------------------------------------

const F = (() => { const f = diag(new Array(8).fill(1)); for (let i = 0; i < 4; i++) f[i][i + 4] = 1; return f; })();
const FT = T(F);
const H = Array.from({ length: 4 }, (_, i) => Array.from({ length: 8 }, (__, j) => (i === j ? 1 : 0)));
const HT = T(H);

function initiate(z) {
  const s = z[3];
  const pos = [2 * W_POS * s, 2 * W_POS * s, 1e-2, 2 * W_POS * s];
  const vel = [10 * W_VEL * s, 10 * W_VEL * s, 1e-5, 10 * W_VEL * s];
  return { mean: [...z, 0, 0, 0, 0], cov: diag([...pos, ...vel].map((x) => x * x)) };
}

function predict(mean, cov) {
  const s = mean[3];
  const pos = [W_POS * s, W_POS * s, 1e-2, W_POS * s], vel = [W_VEL * s, W_VEL * s, 1e-5, W_VEL * s];
  const Q = diag([...pos, ...vel].map((x) => x * x));
  const c = mm(mm(F, cov), FT);
  return { mean: mv(F, mean), cov: c.map((row, i) => row.map((x, j) => x + Q[i][j])) };
}

function update(mean, cov, z) {
  const s = mean[3];
  const r = [W_POS * s, W_POS * s, 1e-1, W_POS * s];
  const HP = mm(H, cov);                                // 4 x 8
  const S = mm(HP, HT).map((row, i) => row.map((x, j) => x + (i === j ? r[i] * r[i] : 0)));
  const K = T(solve(S, HP));                            // 8 x 4
  const y = z.map((v, i) => v - mean[i]);
  const KS = mm(K, S);
  const KSKt = mm(KS, T(K));
  return {
    mean: mean.map((m, i) => m + K[i].reduce((a, k, j) => a + k * y[j], 0)),
    cov: cov.map((row, i) => row.map((x, j) => x - KSKt[i][j])),
  };
}

const toMeas = ([x1, y1, x2, y2]) => {
  const w = x2 - x1, h = y2 - y1;
  return [x1 + w / 2, y1 + h / 2, w / Math.max(h, 1e-6), h];
};
const fromMeas = (z) => {
  const w = z[2] * z[3], h = z[3];
  return [z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2];
};

// --- association ------------------------------------------------------------------------------

export function iouMatrix(a, b) {
  return a.map((p) => b.map((q) => {
    const iw = Math.max(Math.min(p[2], q[2]) - Math.max(p[0], q[0]), 0);
    const ih = Math.max(Math.min(p[3], q[3]) - Math.max(p[1], q[1]), 0);
    const inter = iw * ih;
    const u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter;
    return inter / Math.max(u, 1e-9);
  }));
}

/** Minimum-cost assignment of a rows x cols matrix (Hungarian, as scipy's linear_sum_assignment): [[r, c]]. */
export function linearSumAssignment(cost) {
  const n0 = cost.length, m0 = n0 ? cost[0].length : 0;
  if (!n0 || !m0) return [];
  const flip = n0 > m0; // the algorithm wants rows <= cols
  const a = flip ? T(cost) : cost, n = a.length, m = a[0].length;
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1), p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = a[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const pairs = [];
  for (let j = 1; j <= m; j++) if (p[j]) pairs.push(flip ? [j - 1, p[j] - 1] : [p[j] - 1, j - 1]);
  return pairs.sort((x, y) => x[0] - y[0]);
}

/** Matching keeping pairs with cost <= thresh: {matches, rows, cols} (unmatched rows / cols). */
function assign(cost, nRows, nCols, thresh) {
  const matches = linearSumAssignment(cost).filter(([i, j]) => cost[i][j] <= thresh);
  const mr = new Set(matches.map((x) => x[0])), mc = new Set(matches.map((x) => x[1]));
  return {
    matches,
    rows: [...Array(nRows).keys()].filter((i) => !mr.has(i)),
    cols: [...Array(nCols).keys()].filter((j) => !mc.has(j)),
  };
}

// --- tracks -------------------------------------------------------------------------------------

class Track {
  constructor(tracker, box, score, label, frame, activated) {
    this.tracker = tracker;
    Object.assign(this, initiate(toMeas(box)));
    this.score = score;
    this.label = label;
    this.id = null;
    this.state = "tracked";
    this.activated = activated;
    this.start = this.last = frame;
    if (activated) this.id = tracker.nextId++;
  }

  get box() { return fromMeas(this.mean.slice(0, 4)); }

  predict() {
    if (this.state !== "tracked") this.mean[7] = 0; // lost tracks keep their height
    Object.assign(this, predict(this.mean, this.cov));
  }

  update(box, score, frame) {
    Object.assign(this, update(this.mean, this.cov, toMeas(box)));
    this.score = score;
    this.last = frame;
    this.state = "tracked";
    if (!this.activated) { this.activated = true; this.id = this.tracker.nextId++; }
  }
}

export class ByteTracker {
  constructor({ track_thresh = 0.5, low_thresh = 0.1, new_thresh = null, match_thresh = 0.8, second_thresh = 0.5,
    unconfirmed_thresh = 0.7, track_buffer = 30, fps = 30, min_box_area = 10 } = {}) {
    Object.assign(this, { track_thresh, low_thresh, match_thresh, second_thresh, unconfirmed_thresh, min_box_area });
    this.new_thresh = new_thresh ?? track_thresh + 0.1;
    this.max_lost = Math.trunc((fps / 30) * track_buffer);
    this.reset();
  }

  reset() {
    this.tracked = [];
    this.lost = [];
    this.frame = 0;
    this.nextId = 1;
  }

  static fused(tracks, boxes, scores) {
    const iou = iouMatrix(tracks.map((t) => t.box), boxes);
    return iou.map((row) => row.map((x, j) => 1 - x * scores[j]));
  }

  /** One frame: detections [{box, score, label}] -> active tracks [{id, box, score, label}]. */
  update(dets) {
    const f = ++this.frame;
    const hi = dets.filter((d) => d.score >= this.track_thresh);
    const lo = dets.filter((d) => d.score > this.low_thresh && d.score < this.track_thresh);
    const unconfirmed = this.tracked.filter((t) => !t.activated);
    const active = this.tracked.filter((t) => t.activated);
    const pool = [...active, ...this.lost];
    for (const t of [...pool, ...unconfirmed]) t.predict();

    // 1st association: high-score detections, IoU fused with score
    const hb = hi.map((d) => d.box), hs = hi.map((d) => d.score);
    const a1 = assign(ByteTracker.fused(pool, hb, hs), pool.length, hi.length, this.match_thresh);
    for (const [i, j] of a1.matches) pool[i].update(hb[j], hs[j], f);
    // 2nd association: remaining tracked (not lost) tracks with low-score detections
    const rest = a1.rows.map((i) => pool[i]).filter((t) => t.state === "tracked");
    const cost2 = iouMatrix(rest.map((t) => t.box), lo.map((d) => d.box)).map((row) => row.map((x) => 1 - x));
    const a2 = assign(cost2, rest.length, lo.length, this.second_thresh);
    for (const [i, j] of a2.matches) rest[i].update(lo[j].box, lo[j].score, f);
    for (const i of a2.rows) rest[i].state = "lost";
    // unconfirmed tracks with the remaining high-score detections
    const rd = a1.cols.map((j) => hi[j]);
    const a3 = assign(ByteTracker.fused(unconfirmed, rd.map((d) => d.box), rd.map((d) => d.score)),
      unconfirmed.length, rd.length, this.unconfirmed_thresh);
    for (const [i, j] of a3.matches) unconfirmed[i].update(rd[j].box, rd[j].score, f);
    for (const i of a3.rows) unconfirmed[i].state = "removed";
    // new tracks
    const fresh = a3.cols.map((j) => rd[j]).filter((d) => d.score >= this.new_thresh)
      .map((d) => new Track(this, d.box, d.score, d.label, f, f === 1));

    const everyone = [...pool, ...unconfirmed, ...fresh];
    this.tracked = everyone.filter((t) => t.state === "tracked");
    this.lost = everyone.filter((t) => t.state === "lost" && f - t.last <= this.max_lost);
    this.dedup();
    return this.tracked.filter((t) => {
      const b = t.box;
      return t.activated && (b[2] - b[0]) * (b[3] - b[1]) > this.min_box_area;
    }).map((t) => ({ id: t.id, box: t.box, score: t.score, label: t.label }));
  }

  /** Drop the shorter of a tracked / lost pair that overlap (IoU > 0.85). */
  dedup() {
    if (!this.tracked.length || !this.lost.length) return;
    const iou = iouMatrix(this.tracked.map((t) => t.box), this.lost.map((t) => t.box));
    const dropT = new Set(), dropL = new Set();
    iou.forEach((row, i) => row.forEach((x, j) => {
      if (x <= 0.85) return;
      const a = this.tracked[i], b = this.lost[j];
      if (a.last - a.start > b.last - b.start) dropL.add(j); else dropT.add(i);
    }));
    this.tracked = this.tracked.filter((_, k) => !dropT.has(k));
    this.lost = this.lost.filter((_, k) => !dropL.has(k));
  }
}

// --- OC-SORT ------------------------------------------------------------------------------------
// Port of tools/mlmc/tracking.py OCSortTracker: SORT Kalman filter on (x, y, s = area, r = aspect)
// with observation-centric re-update (OCR), momentum (direction consistency) and recovery.

const xysr = (b) => { const w = b[2] - b[0], h = b[3] - b[1]; return [b[0] + w / 2, b[1] + h / 2, w * h, w / Math.max(h, 1e-6)]; };
const boxFromXysr = (x) => {
  const w = Math.sqrt(Math.max(x[2] * x[3], 0)), h = x[2] / Math.max(w, 1e-6);
  return [x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2];
};
const OC_F = (() => { const f = diag(new Array(7).fill(1)); f[0][4] = f[1][5] = f[2][6] = 1; return f; })();
const OC_FT = T(OC_F);
const OC_H = Array.from({ length: 4 }, (_, i) => Array.from({ length: 7 }, (__, j) => (i === j ? 1 : 0)));
const OC_HT = T(OC_H);
const OC_R = diag([1, 1, 10, 10]);
const OC_Q = diag([1, 1, 1, 1, 0.01, 0.01, 0.0001]);
const add = (A, B) => A.map((row, i) => row.map((x, j) => x + B[i][j]));

class OCTrack {
  constructor(tracker, box, score, label) {
    this.x = [...xysr(box), 0, 0, 0];
    this.P = diag([10, 10, 10, 10, 10000, 10000, 10000]);
    this.id = tracker.nextId++;
    this.score = score;
    this.label = label;
    this.delta_t = tracker.delta_t;
    this.age = this.hits = this.hit_streak = this.time_since_update = 0;
    this.observations = new Map(); // age -> observed box
    this.last_obs = null;
    this.velocity = [0, 0];
    this.frozen = null; // {x, P} at the first miss
  }

  propagate() {
    this.x = mv(OC_F, this.x);
    this.P = add(mm(mm(OC_F, this.P), OC_FT), OC_Q);
  }

  predict() {
    if (this.x[6] + this.x[2] <= 0) this.x[6] = 0;
    this.propagate();
    this.age++;
    if (this.time_since_update > 0) this.hit_streak = 0;
    this.time_since_update++;
    return boxFromXysr(this.x);
  }

  kfUpdate(z) {
    const HP = mm(OC_H, this.P);
    const S = add(mm(HP, OC_HT), OC_R);
    const K = T(solve(S, HP)); // 7 x 4
    const y = z.map((v, i) => v - this.x[i]);
    this.x = this.x.map((v, i) => v + K[i].reduce((a, k, j) => a + k * y[j], 0));
    const KH = mm(K, OC_H);
    this.P = mm(KH.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - v)), this.P);
  }

  /** Observation delta_t steps back (else the closest one in that window, else the latest). */
  prevObs() {
    for (let dt = this.delta_t; dt > 0; dt--) if (this.observations.has(this.age - dt)) return this.observations.get(this.age - dt);
    return this.last_obs;
  }

  update(box, score) {
    const prev = this.prevObs();
    if (prev) {
      const v = [(box[0] + box[2]) / 2 - (prev[0] + prev[2]) / 2, (box[1] + box[3]) / 2 - (prev[1] + prev[3]) / 2];
      const n = Math.hypot(v[0], v[1]) + 1e-6;
      this.velocity = [v[0] / n, v[1] / n];
    }
    if (this.frozen && this.last_obs) {
      // observation-centric re-update along a straight line from the last observation
      this.x = this.frozen.x;
      this.P = this.frozen.P;
      const gap = this.time_since_update;
      for (let i = 0; i < gap; i++) {
        this.kfUpdate(xysr(this.last_obs.map((v, c) => v + (box[c] - v) * (i + 1) / gap)));
        if (i < gap - 1) this.propagate();
      }
    }
    this.kfUpdate(xysr(box));
    this.frozen = null;
    this.last_obs = box;
    this.observations.set(this.age, box);
    this.time_since_update = 0;
    this.hits++;
    this.hit_streak++;
    this.score = score;
  }

  miss() {
    if (!this.frozen) this.frozen = { x: this.x.slice(), P: this.P.map((r) => r.slice()) };
  }
}

export class OCSortTracker {
  constructor({ det_thresh = 0.6, max_age = 30, min_hits = 3, iou_threshold = 0.3, delta_t = 3, inertia = 0.2, min_box_area = 10 } = {}) {
    Object.assign(this, { det_thresh, max_age, min_hits, iou_threshold, delta_t, inertia, min_box_area });
    this.reset();
  }

  reset() {
    this.trackers = [];
    this.frame = 0;
    this.nextId = 1;
  }

  update(all) {
    this.frame++;
    const dets = all.filter((d) => d.score > this.det_thresh);
    const db = dets.map((d) => d.box), ds = dets.map((d) => d.score);
    let trks = this.trackers;
    const pred = trks.map((t) => t.predict());
    const ok = pred.map((b) => b.every(Number.isFinite));
    trks = trks.filter((_, i) => ok[i]);
    const preds = pred.filter((_, i) => ok[i]);
    this.trackers = trks;

    // first round: IoU + observation-centric momentum
    const iou = iouMatrix(preds, db);
    let matches = [], umT = [...trks.keys()], umD = [...dets.keys()];
    if (trks.length && dets.length) {
      const cost = trks.map((t, i) => {
        const p = t.prevObs() ?? [0, 0, 0, 0];
        const pc = [(p[0] + p[2]) / 2, (p[1] + p[3]) / 2], vel = t.velocity;
        const valid = Math.hypot(vel[0], vel[1]) > 0 ? 1 : 0;
        return db.map((b, j) => {
          let dx = (b[0] + b[2]) / 2 - pc[0], dy = (b[1] + b[3]) / 2 - pc[1];
          const n = Math.hypot(dx, dy) + 1e-6;
          dx /= n; dy /= n;
          const cos = Math.min(Math.max(dx * vel[0] + dy * vel[1], -1), 1);
          const diff = (Math.PI / 2 - Math.abs(Math.acos(cos))) / Math.PI;
          return -(iou[i][j] + valid * diff * this.inertia * ds[j]);
        });
      });
      matches = linearSumAssignment(cost).filter(([i, j]) => iou[i][j] >= this.iou_threshold);
      const mt = new Set(matches.map((m) => m[0])), md = new Set(matches.map((m) => m[1]));
      umT = umT.filter((i) => !mt.has(i));
      umD = umD.filter((j) => !md.has(j));
    }
    for (const [i, j] of matches) trks[i].update(db[j], ds[j]);
    // second round (observation-centric recovery): last observations vs. the leftovers
    if (umT.length && umD.length) {
      const last = umT.map((i) => trks[i].last_obs ?? [-1, -1, -1, -1]);
      const iou2 = iouMatrix(last, umD.map((j) => db[j]));
      const m2 = linearSumAssignment(iou2.map((row) => row.map((x) => -x))).filter(([a, b]) => -iou2[a][b] <= -this.iou_threshold);
      const doneT = new Set(), doneD = new Set();
      for (const [a, b] of m2) {
        trks[umT[a]].update(db[umD[b]], ds[umD[b]]);
        doneT.add(umT[a]);
        doneD.add(umD[b]);
      }
      umT = umT.filter((i) => !doneT.has(i));
      umD = umD.filter((j) => !doneD.has(j));
    }
    for (const i of umT) trks[i].miss();
    for (const j of umD) this.trackers.push(new OCTrack(this, db[j], ds[j], dets[j].label));

    const out = [];
    for (const t of this.trackers) {
      if (t.time_since_update < 1 && (t.hit_streak >= this.min_hits || this.frame <= this.min_hits)) {
        const b = t.last_obs ?? boxFromXysr(t.x);
        if ((b[2] - b[0]) * (b[3] - b[1]) > this.min_box_area) out.push({ id: t.id, box: b, score: t.score, label: t.label });
      }
    }
    this.trackers = this.trackers.filter((t) => t.time_since_update <= this.max_age);
    return out;
  }
}

/** A tracker by tracking/<name>/model.yaml algorithm: "bytetrack" or "ocsort". */
export function createTracker(name, params) {
  if (name === "bytetrack") return new ByteTracker(params);
  if (name === "ocsort") return new OCSortTracker(params);
  throw new Error(`no JS tracker '${name}'`);
}

/**
 * Line counter: a track is counted when its foot point (bottom centre) moves from one
 * side of the line to the other. ``axis`` "x": a vertical line at x = pos * W (counts
 * left -> right as "fwd"); "y": a horizontal line at y = pos * H (top -> bottom = "fwd").
 * A side only changes beyond a margin of 1 % of the frame, so jitter on the line is not counted.
 */
export class LineCounter {
  constructor(axis = "x", pos = 0.5) { this.set(axis, pos); }

  set(axis, pos) {
    this.axis = axis;
    this.pos = pos;
    this.reset();
  }

  reset() {
    this.side = new Map();
    this.fwd = 0;
    this.back = 0;
    this.seen = new Set();
  }

  /** tracks: [{id, box}] of one frame, W x H. Returns ids that crossed now: [{id, dir}]. */
  update(tracks, W, H) {
    const size = this.axis === "x" ? W : H, line = this.pos * size, margin = 0.01 * size;
    const crossed = [];
    for (const t of tracks) {
      this.seen.add(t.id);
      const p = this.axis === "x" ? (t.box[0] + t.box[2]) / 2 : t.box[3];
      const d = p - line;
      if (Math.abs(d) <= margin) continue;
      const s = Math.sign(d), prev = this.side.get(t.id);
      this.side.set(t.id, s);
      if (prev === undefined || prev === s) continue;
      if (s > 0) this.fwd++; else this.back++;
      crossed.push({ id: t.id, dir: s > 0 ? "fwd" : "back" });
    }
    return crossed;
  }
}
