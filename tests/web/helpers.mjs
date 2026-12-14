// Shared helpers for the browser tests.
import { fileURLToPath } from "node:url";
import path from "node:path";
import { expect } from "@playwright/test";

const FIXTURES = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");
export const FIXTURE = path.join(FIXTURES, "frame.png");
export const fixture = (name) => path.join(FIXTURES, name);

/** Collect uncaught page errors; assert none at the end of the test. */
export function watchErrors(page) {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

/** Wait until ``predicate`` (a page function) is true; fail at once, with its text, if an error toast appears. */
export async function waitForApp(page, predicate, timeout = 150_000, arg = undefined) {
  const handle = await page.waitForFunction(({ src, arg }) => {
    if (new Function(`return (${src})`)()(arg)) return "ok";
    const t = document.querySelector("#toast");
    return t && !t.hidden && t.classList.contains("error") ? `error toast: ${t.textContent}` : false;
  }, { src: predicate.toString(), arg }, { timeout });
  const v = await handle.jsonValue();
  if (v !== "ok") throw new Error(v);
}

/** Open the app at ``hash`` and wait until the service worker controls it (cross-origin isolated). */
export async function openApp(page, hash = "") {
  await page.goto(`./${hash}`);
  // first visit: coi-sw.js registers and reloads once
  await page.waitForFunction(() => self.crossOriginIsolated && navigator.serviceWorker.controller, null, { timeout: 60_000 });
  await page.waitForSelector(".model-card");
}

/** Load ``model`` and run it on the fixture image via the Photo input; returns window.mlmcLast. */
export async function runOnFixture(page, model, image = FIXTURE) {
  await openApp(page, `#model=${model}`);
  await page.evaluate(() => localStorage.setItem("mlmc-backend", "wasm"));
  await page.setInputFiles("#media-file", image);
  await page.click(".model-card.active");
  await waitForApp(page, () => window.mlmcLast);
  await expect(page.locator("#src-media")).toHaveClass(/active/);
  return page.evaluate(() => {
    const r = window.mlmcLast;
    // super-resolution / semantic maps: nearest samples at grid centres, as make_golden.py
    const sample = (w, h, gx, gy, get) => {
      const out = [];
      for (let y = 0; y < gy; y++) for (let x = 0; x < gx; x++) out.push(...get(Math.floor((x + 0.5) * w / gx), Math.floor((y + 0.5) * h / gy)));
      return out;
    };
    if (r.kind === "sr") return { kind: "sr", w: r.w, h: r.h, rgb: sample(r.w, r.h, 160, 90, (x, y) => [0, 1, 2].map((c) => r.data[4 * (y * r.w + x) + c])) };
    if (r.kind === "semantic") return { kind: "semantic", w: r.w, h: r.h, classes: sample(r.w, r.h, 320, 180, (x, y) => [r.classes[y * r.w + x]]) };
    if (r.kind !== "depth" && r.kind !== "alpha") return r;
    const g = []; // nearest sample on a 64 x 36 grid, as make_golden.py does
    for (let y = 0; y < 36; y++) for (let x = 0; x < 64; x++) {
      const v = r.values[Math.floor(y * r.h / 36) * r.w + Math.floor(x * r.w / 64)];
      g.push(Number.isFinite(v) ? v : null);
    }
    return { kind: r.kind, grid: g };
  });
}
