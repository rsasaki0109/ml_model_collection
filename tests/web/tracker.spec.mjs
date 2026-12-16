// The JS trackers (web/js/tracker.js) against the Python ones (tools/mlmc/tracking.py),
// in Node: the same recorded D-FINE-N person detections (golden/<tracker>.json, written by
// make_golden.py) must give the same track ids and boxes at every step.
import fs from "node:fs";
import { test, expect } from "@playwright/test";
import { LineCounter, createTracker, linearSumAssignment } from "../../web/js/tracker.js";

for (const name of ["bytetrack", "ocsort"]) {
  test(`${name}: same ids and boxes as the Python tracker`, () => {
    const golden = JSON.parse(fs.readFileSync(new URL(`./golden/${name}.json`, import.meta.url)));
    const tracker = createTracker(name, golden.params);
    let ids = 0;
    golden.steps.forEach((step, k) => {
      const out = tracker.update(step.dets.map((d) => ({ ...d, label: "person" })))
        .filter((t) => (t.box[2] - t.box[0]) / Math.max(t.box[3] - t.box[1], 1e-6) <= golden.aspect_ratio_max);
      expect(out.map((t) => t.id), `step ${k}`).toEqual(step.tracks.map((t) => t.id));
      out.forEach((t, i) => t.box.forEach((v, c) => expect(Math.abs(v - step.tracks[i].box[c])).toBeLessThan(1e-3)));
      ids = Math.max(ids, ...out.map((t) => t.id));
    });
    expect(ids).toBeGreaterThan(3); // the clip has several people
  });
}

test("assignment matches brute force on random rectangular costs", () => {
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const best = (C, rows, cols) => { // exhaustive minimum over injective row -> col maps
    let min = Infinity;
    const rec = (i, used, s) => {
      if (i === rows) { min = Math.min(min, s); return; }
      for (let j = 0; j < cols; j++) if (!used.has(j)) { used.add(j); rec(i + 1, used, s + C[i][j]); used.delete(j); }
    };
    rec(0, new Set(), 0);
    return min;
  };
  for (let n = 0; n < 40; n++) {
    const r = 1 + Math.floor(rnd() * 5), c = 1 + Math.floor(rnd() * 5);
    const C = Array.from({ length: r }, () => Array.from({ length: c }, rnd));
    const pairs = linearSumAssignment(C);
    expect(pairs.length).toBe(Math.min(r, c));
    const got = pairs.reduce((s, [i, j]) => s + C[i][j], 0);
    const want = r <= c ? best(C, r, c) : best(C[0].map((_, j) => C.map((row) => row[j])), c, r);
    expect(Math.abs(got - want)).toBeLessThan(1e-9);
  }
});

test("line counter: each way, once per crossing, not on jitter", () => {
  const lc = new LineCounter("x", 0.5);
  const at = (id, x) => ({ id, box: [x - 10, 0, x + 10, 100] });
  for (const x of [100, 300, 495, 505, 498, 700]) lc.update([at(1, x)], 1000, 500); // jitter within 1 % is ignored
  for (const x of [900, 600, 400]) lc.update([at(2, x)], 1000, 500);
  expect([lc.fwd, lc.back]).toEqual([1, 1]);
  lc.set("y", 0.5); // horizontal line: foot point = box bottom
  lc.update([{ id: 3, box: [0, 0, 10, 100] }], 1000, 500);
  lc.update([{ id: 3, box: [0, 200, 10, 300] }], 1000, 500);
  expect([lc.fwd, lc.back]).toEqual([1, 0]);
});
