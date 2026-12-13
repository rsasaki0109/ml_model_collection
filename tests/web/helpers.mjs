// Shared helpers for the browser tests.
import { fileURLToPath } from "node:url";
import path from "node:path";
import { expect } from "@playwright/test";

export const FIXTURE = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures", "frame.png");

/** Collect uncaught page errors; assert none at the end of the test. */
export function watchErrors(page) {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

/** Open the app at ``hash`` and wait until the service worker controls it (cross-origin isolated). */
export async function openApp(page, hash = "") {
  await page.goto(`./${hash}`);
  // first visit: coi-sw.js registers and reloads once
  await page.waitForFunction(() => self.crossOriginIsolated && navigator.serviceWorker.controller, null, { timeout: 60_000 });
  await page.waitForSelector(".model-card");
}

/** Load ``model`` and run it on the fixture image via the Photo input; returns window.mlmcLast. */
export async function runOnFixture(page, model) {
  await openApp(page, `#model=${model}`);
  await page.evaluate(() => localStorage.setItem("mlmc-backend", "wasm"));
  await page.setInputFiles("#media-file", FIXTURE);
  await page.click(".model-card.active");
  await page.waitForFunction(() => window.mlmcLast, null, { timeout: 150_000 });
  await expect(page.locator("#src-media")).toHaveClass(/active/);
  return page.evaluate(() => {
    const r = window.mlmcLast;
    if (r.kind !== "depth" && r.kind !== "alpha") return r;
    const g = []; // nearest sample on a 64 x 36 grid, as make_golden.py does
    for (let y = 0; y < 36; y++) for (let x = 0; x < 64; x++) {
      const v = r.values[Math.floor(y * r.h / 36) * r.w + Math.floor(x * r.w / 64)];
      g.push(Number.isFinite(v) ? v : null);
    }
    return { kind: r.kind, grid: g };
  });
}
