// Exercise repetition counter on 2D body keypoints (COCO-17 order; the first 17 of
// COCO-WholeBody's 133 are the same). No DOM: also runs in Node (tests/web/reps.spec.mjs).
//
// One person is followed (the largest, kept while they stay in view). A joint angle
// (knee for squats, elbow for push-ups and curls) is smoothed and passed through a
// two-threshold state machine: a repetition is counted when the angle returns above
// ``up`` after having gone below ``down``. The gap between the thresholds keeps noise
// near one of them from counting.

// COCO-17: 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles
export const EXERCISES = {
  squat: { joints: [[11, 13, 15], [12, 14, 16]], up: 155, down: 115 },
  pushup: { joints: [[5, 7, 9], [6, 8, 10]], up: 150, down: 100 },
  curl: { joints: [[5, 7, 9], [6, 8, 10]], up: 140, down: 70 },
};

/** Angle at ``b`` (degrees, 0..180) between b->a and b->c. */
export function jointAngle(a, b, c) {
  const ux = a[0] - b[0], uy = a[1] - b[1], vx = c[0] - b[0], vy = c[1] - b[1];
  const n = Math.hypot(ux, uy) * Math.hypot(vx, vy);
  if (!n) return null;
  return (Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / n))) * 180) / Math.PI;
}

const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
const centre = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];

export class RepCounter {
  constructor(exercise = "squat", { thr = 0.3, alpha = 0.8, lostAfter = 15 } = {}) {
    this.opts = { thr, alpha, lostAfter };
    this.setExercise(exercise);
  }

  /** Change the exercise (the count starts again). */
  setExercise(name) {
    if (!EXERCISES[name]) throw new Error(`unknown exercise '${name}'`);
    this.exercise = name;
    this.reset();
  }

  reset() {
    this.reps = 0;
    this.phase = null;     // null until the first "up", then "up" | "down"
    this.angle = null;     // smoothed
    this.low = null;       // smallest angle of the current repetition
    this.depths = [];      // smallest angle of each counted repetition
    this.subject = null;   // box of the person followed
    this.missed = 0;
  }

  /** The person to follow: the one nearest the last subject, unless someone much larger came in. */
  pick(people) {
    if (!people.length) return null;
    const big = people.reduce((a, p) => (area(p.box) > area(a.box) ? p : a));
    if (!this.subject) return big;
    const [sx, sy] = centre(this.subject), sw = this.subject[2] - this.subject[0];
    let near = null, nd = Infinity;
    for (const p of people) {
      const [x, y] = centre(p.box), d = Math.hypot(x - sx, y - sy);
      if (d < nd) { nd = d; near = p; }
    }
    if (nd > sw || area(big.box) > 1.5 * area(near.box)) return big;
    return near;
  }

  /** The measured angle of a pose: both sides averaged when both are visible, else the visible one. */
  measure(keypoints) {
    const { thr } = this.opts, angles = [], used = [];
    for (const side of EXERCISES[this.exercise].joints) {
      const [a, b, c] = side.map((i) => keypoints[i]);
      if (!a || !b || !c || Math.min(a[2], b[2], c[2]) <= thr) continue;
      const ang = jointAngle(a, b, c);
      if (ang == null) continue;
      angles.push(ang);
      used.push(side);
    }
    if (!angles.length) return null;
    return { angle: angles.reduce((s, x) => s + x, 0) / angles.length, sides: used };
  }

  /**
   * One frame of poses ([{box, keypoints}]). Returns the state for drawing:
   * {reps, phase, angle, progress (0 = up .. 1 = down), subject, sides, counted, depths}.
   */
  update(poses) {
    const ex = EXERCISES[this.exercise], { alpha, lostAfter } = this.opts;
    const p = this.pick(poses);
    let m = p && this.measure(p.keypoints), counted = false;
    if (p) this.subject = p.box;
    if (!m) {
      if (++this.missed > lostAfter) { this.phase = null; this.angle = null; this.low = null; this.subject = p?.box ?? null; }
    } else {
      this.missed = 0;
      this.angle = this.angle == null ? m.angle : alpha * m.angle + (1 - alpha) * this.angle;
      const a = this.angle;
      if (this.phase !== null) this.low = Math.min(this.low ?? a, a);
      if (a >= ex.up) {
        if (this.phase === "down") {
          this.reps++;
          counted = true;
          this.depths.push(Math.round(this.low));
          if (this.depths.length > 10) this.depths.shift();
        }
        this.phase = "up";
        this.low = null;
      } else if (a <= ex.down && this.phase === "up") {
        this.phase = "down";
      }
    }
    const progress = this.angle == null ? 0 : Math.max(0, Math.min(1, (ex.up - this.angle) / (ex.up - ex.down)));
    return {
      exercise: this.exercise, reps: this.reps, phase: this.phase, angle: this.angle, progress,
      thresholds: { up: ex.up, down: ex.down },
      subject: p ?? null, sides: m?.sides ?? [], counted, depths: this.depths.slice(),
    };
  }
}
