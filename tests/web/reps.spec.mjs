// The workout rep counter (web/js/reps.js) in Node, on synthetic side-view poses whose
// joint angle follows a known curve: counts, hysteresis, low frame rates, who is followed.
import { test, expect } from "@playwright/test";
import { EXERCISES, RepCounter, jointAngle } from "../../web/js/reps.js";

/** A COCO-17 pose at (x, y) with height h whose knees (or elbows) bend to ``deg``. */
function pose(deg, { x = 300, y = 100, h = 300, ex = "squat", conf = 0.9, side = "both" } = {}) {
  const k = Array.from({ length: 17 }, () => [x, y, 0.05]);
  const L = h / 3, r = (deg * Math.PI) / 180;
  for (const [s, [a, b, c]] of EXERCISES[ex].joints.entries()) {
    if (side !== "both" && side !== s) continue;
    const top = [x + s * 4, y + L], mid = [top[0], top[1] + L];       // hip-knee (or shoulder-elbow) vertical
    const end = [mid[0] + L * Math.sin(Math.PI - r), mid[1] + L * Math.cos(Math.PI - r)];
    k[a] = [...top, conf]; k[b] = [...mid, conf]; k[c] = [...end, conf];
  }
  return { box: [x - h / 4, y, x + h / 4, y + h], keypoints: k };
}

/** ``reps`` repetitions of ``up -> down -> up``, ``per`` frames each, with ± ``noise`` degrees. */
function sweep(reps, per, { up = 172, down = 90, noise = 0, seed = 3 } = {}) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647 - 0.5) * 2;
  const out = [up, up];
  for (let i = 0; i < reps; i++)
    for (let j = 1; j <= per; j++) out.push(down + (up - down) * (0.5 + 0.5 * Math.cos((2 * Math.PI * j) / per)) + noise * rnd());
  return out.concat([up, up]);
}

test("joint angle", () => {
  expect(jointAngle([0, 0], [1, 0], [1, 1])).toBeCloseTo(90);
  expect(jointAngle([0, 0], [1, 0], [2, 0])).toBeCloseTo(180);
  expect(pose(100).keypoints[13] && jointAngle(...[11, 13, 15].map((i) => pose(100).keypoints[i]))).toBeCloseTo(100);
});

for (const ex of Object.keys(EXERCISES)) {
  test(`${ex}: counts every repetition, with noise`, () => {
    const { up, down } = EXERCISES[ex];
    const c = new RepCounter(ex);
    let last;
    for (const a of sweep(6, 8, { up: up + 15, down: down - 20, noise: 4 })) last = c.update([pose(a, { ex })]);
    expect(last.reps).toBe(6);
    expect(last.depths).toHaveLength(6);
    for (const d of last.depths) expect(d).toBeLessThan(down);
  });
}

test("squat: four frames per repetition (a slow phone) still count", () => {
  const c = new RepCounter("squat");
  let last;
  for (const a of sweep(5, 4, { up: 170, down: 95 })) last = c.update([pose(a)]);
  expect(last.reps).toBe(5);
});

test("squat: shallow bends and jitter at a threshold do not count", () => {
  const c = new RepCounter("squat");
  let last;
  for (const a of sweep(5, 8, { up: 170, down: 125 })) last = c.update([pose(a)]); // never below 115
  expect(last.reps).toBe(0);
  c.reset();
  for (let i = 0; i < 40; i++) last = c.update([pose(i % 2 ? 150 : 160)]);       // around "up" only
  expect(last.reps).toBe(0);
  for (let i = 0; i < 40; i++) last = c.update([pose(i % 2 ? 110 : 118)]);       // around "down" only
  expect(last.reps).toBe(0);
  last = c.update([pose(170)]);
  expect(last.reps).toBe(1);                                                         // ... then up: one
});

test("one visible side is enough; a hidden joint is not used", () => {
  const c = new RepCounter("squat");
  let last;
  for (const a of sweep(3, 8)) last = c.update([pose(a, { side: 1 })]);
  expect(last.reps).toBe(3);
  expect(last.sides).toEqual([EXERCISES.squat.joints[1]]);
  last = c.update([pose(90, { conf: 0.1 })]);
  expect(last.angle).toBeGreaterThan(150); // the low-confidence frame left the angle as it was
});

test("follows the same person while a smaller one walks by", () => {
  const c = new RepCounter("squat");
  let last;
  sweep(4, 8).forEach((a, i) => {
    const passer = pose(i % 2 ? 95 : 175, { x: 40 + 30 * i, y: 200, h: 150 }); // smaller, bends every other frame
    last = c.update([passer, pose(a)]);
  });
  expect(last.reps).toBe(4);
  expect(last.subject.box[0]).toBe(225);
});

test("after the person leaves for a while, a half-done repetition is dropped", () => {
  const c = new RepCounter("squat");
  for (const a of [170, 170, 100, 95]) c.update([pose(a)]); // down
  for (let i = 0; i < 20; i++) c.update([]);
  const last = c.update([pose(170)]);
  expect(last.reps).toBe(0);
  expect(last.phase).toBe("up");
});
