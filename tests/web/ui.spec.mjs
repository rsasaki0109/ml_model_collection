// The demo's features, end to end (desktop and phone viewport): compare mode,
// benchmark, language switch, offline use. Models are ones the browser fetches
// directly (Hugging Face / GitHub raw), so no export is needed.
import fs from "node:fs";
import { test, expect } from "@playwright/test";
import { FIXTURE, fixture, openApp, waitForApp, watchErrors } from "./helpers.mjs";

test("compare mode runs two models on the same frame", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=yunet_n&vs=mobilenetv4_conv_small");
  await expect(page.locator("#compare")).toHaveClass(/active/);
  await page.click("#start"); // loads slot A, then slot B, on the sample video
  await waitForApp(page, () => window.mlmcLast && window.mlmcLastB, 150_000);
  await page.evaluate(() => { window.mlmcLast = window.mlmcLastB = null; });
  await page.setInputFiles("#media-file", FIXTURE);
  await waitForApp(page, () => window.mlmcLast && window.mlmcLastB, 60_000);
  expect(await page.evaluate(() => [window.mlmcLast.kind, window.mlmcLastB.kind])).toEqual(["faces", "classes"]);
  await expect(page.locator("#results .res-col")).toHaveCount(2);
  await expect(page.locator("#thr-list label")).toHaveCount(1); // YuNet has a threshold, the classifier none
  // the canvas holds both panels
  const [w, h] = await page.evaluate(() => [document.getElementById("view").width, document.getElementById("view").height]);
  expect(w === 2 * 1280 || h === 2 * 720).toBe(true);
  // compare off: back to one model
  await page.click("#compare");
  await expect(page.locator("#slots")).toBeHidden();
  expect(page.url()).not.toContain("vs=");
  expect(errors).toEqual([]);
});

test("benchmark measures a model and copies a Markdown table", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const errors = watchErrors(page);
  await openApp(page, "#bench");
  await expect(page.locator("#bench")).toBeVisible();
  await waitForApp(page, () => document.querySelectorAll("#bench-models input").length > 0);
  await page.click("#bench-none");
  await page.check("#bench-models input[value=yunet_n]");
  await page.click("#bench-run");
  await waitForApp(page, () => window.mlmcBench, 150_000);
  const rows = await page.evaluate(() => window.mlmcBench.rows);
  expect(rows).toHaveLength(1);
  expect(rows[0].error).toBeUndefined();
  expect(rows[0].total).toBeGreaterThan(0);
  expect(rows[0].runs).toBeGreaterThanOrEqual(3);
  await expect(page.locator("#bench-table tr")).toHaveCount(2);
  await page.click("#bench-copy");
  const md = await page.evaluate(() => navigator.clipboard.readText());
  expect(md).toContain("| YuNet-n | face_detection |");
  expect(errors).toEqual([]);
});

test("language switch translates the UI", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page);
  await page.evaluate(() => localStorage.setItem("mlmc-lang", "en"));
  await page.reload();
  await page.waitForSelector(".model-card");
  await expect(page.locator("#start")).toContainText("Start");
  await page.click("#lang");
  await expect(page.locator("html")).toHaveAttribute("lang", "ja");
  await expect(page.locator("#start")).toContainText("開始");
  await expect(page.locator("#lang")).toHaveText("English");
  expect(errors).toEqual([]);
});

test("works offline once a model has been run", async ({ page, context }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=yunet_n");
  await page.click("#start");
  await waitForApp(page, () => window.mlmcLast?.kind === "faces", 150_000);
  await page.click("#open-settings");
  await page.click("#off-prepare");
  await expect(page.locator("#off-status")).toHaveText(/✓.*✓.*1 /, { timeout: 60_000 });
  await page.keyboard.press("Escape");

  await context.setOffline(true);
  await page.goto("about:blank");
  await page.goto("./#model=yunet_n");
  await page.waitForSelector(".model-card");
  expect(await page.evaluate(() => self.crossOriginIsolated)).toBe(true);
  await expect(page.locator("#offline-chip")).toBeVisible();
  await page.click("#start");
  await waitForApp(page, () => window.mlmcLast?.kind === "faces", 60_000);
  expect(await page.evaluate(() => window.mlmcLast.items.length)).toBeGreaterThan(0);
  // a model that was never downloaded is greyed out and refuses to load
  await page.click(`#tasks button:has-text("Classify"), #tasks button:has-text("分類")`);
  await expect(page.locator(".model-card.unavailable").first()).toBeVisible();
  await page.locator(".model-card.unavailable").first().click();
  await expect(page.locator("#toast")).toContainText(/Offline|オフライン/);
  await context.setOffline(false);
  expect(errors).toEqual([]);
});

test("OCR lists the text lines and copies them", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const errors = watchErrors(page);
  await openApp(page, "#model=ppocrv6_tiny");
  await page.setInputFiles("#media-file", fixture("ocr_text.png"));
  await page.click(".model-card.active");
  await waitForApp(page, () => window.mlmcLast?.kind === "text", 150_000);
  await expect(page.locator("#results .ocr-lines li")).toHaveCount(6);
  await page.click("#results .copy-text");
  const text = await page.evaluate(() => navigator.clipboard.readText());
  expect(text.split("\n")).toHaveLength(6);
  expect(text).toContain("Slanted text 45 km/h");
  expect(errors).toEqual([]);
});

/** Click frame pixel (x, y) of the viewer canvas (object-fit: contain). */
async function tapFrame(page, x, y, W, H, opts = {}) {
  const r = await page.locator("#view").boundingBox();
  const k = Math.min(r.width / W, r.height / H);
  await page.mouse.click(r.x + (r.width - W * k) / 2 + x * k, r.y + (r.height - H * k) / 2 + y * k, opts);
}

test("tap to cut out: points, exclude, undo, PNG", async ({ page }, info) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=edgetam");
  await page.setInputFiles("#media-file", FIXTURE);
  await page.click(".model-card.active");
  await waitForApp(page, () => window.mlmcLast?.kind === "mask", 150_000);
  await expect(page.locator("#results .sam-bar")).toBeVisible();
  await tapFrame(page, 245, 360, 1280, 720); // the worker in the orange vest
  await waitForApp(page, () => window.mlmcLast?.points.length === 1 && window.mlmcLast.area > 0);
  await tapFrame(page, 245, 430, 1280, 720);
  await waitForApp(page, () => window.mlmcLast?.points.length === 2);
  // exclude the cart: right-click on desktop, the − mode on touch screens
  if (info.project.name === "mobile") {
    await page.click("#results .sam-mode button[data-label='0']");
    await tapFrame(page, 150, 420, 1280, 720);
  } else {
    await tapFrame(page, 150, 420, 1280, 720, { button: "right" });
  }
  await waitForApp(page, () => window.mlmcLast?.points.length === 3);
  const r = await page.evaluate(() => ({ labels: window.mlmcLast.points.map((p) => p.label), area: window.mlmcLast.area, box: window.mlmcLast.box }));
  expect(r.labels).toEqual([1, 1, 0]);
  expect(r.area).toBeGreaterThan(0.003);
  expect(r.area).toBeLessThan(0.01);
  expect(r.box[0]).toBeGreaterThan(190); // the cart (x < 190) is not in the mask
  if (process.env.MLMC_SHOTS) await page.screenshot({ path: `${process.env.MLMC_SHOTS}/sam-${info.project.name}.png`, fullPage: true });
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#results .sam-bar button.primary")]);
  expect(download.suggestedFilename()).toMatch(/^mlmc-cutout-\d+\.png$/);
  await page.click("#results .sam-bar button:has-text('Undo'), #results .sam-bar button:has-text('元に戻す')");
  await waitForApp(page, () => window.mlmcLast?.points.length === 2);
  expect(errors).toEqual([]);
});

test("upscale, scene parsing and whole body", async ({ page }) => {
  const errors = watchErrors(page);
  const run = async (model, kind) => {
    await openApp(page, `?m=${model}#model=${model}`);
    await page.setInputFiles("#media-file", FIXTURE);
    await page.click(".model-card.active");
    await waitForApp(page, (k) => window.mlmcLast?.kind === k, 150_000, kind);
  };
  // super-resolution: 320x180 -> 1280x720, zoom by a tap and the buttons, save the PNG
  await run("safmn_x4", "sr");
  expect(await page.evaluate(() => [window.mlmcLast.w, window.mlmcLast.h])).toEqual([1280, 720]);
  await tapFrame(page, 640, 300, 1280, 720);
  await expect(page.locator("#results .sam-mode button[data-zoom='2']")).toHaveClass(/active/);
  await page.click("#results .sam-mode button[data-zoom='4']");
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#results .sam-bar button.primary")]);
  expect(download.suggestedFilename()).toMatch(/^mlmc-upscaled-\d+\.png$/);
  // semantic segmentation: legend, and a tap names the region
  await run("segformer_b0_ade", "semantic");
  await expect(page.locator("#results .tag.swatch").first()).toContainText("sidewalk");
  await tapFrame(page, 640, 650, 1280, 720);
  await expect(page.locator("#toast")).toContainText("sidewalk");
  // whole body: 133 keypoints per person (person boxes from D-FINE-N)
  await run("dwpose_s", "poses");
  const k = await page.evaluate(() => [window.mlmcLast.items.length, window.mlmcLast.items[0].keypoints.length]);
  expect(k[0]).toBeGreaterThan(3);
  expect(k[1]).toBe(133);
  expect(errors).toEqual([]);
});

test("depth in 3D: point cloud view and PLY", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=moge2_vits");
  await page.setInputFiles("#media-file", FIXTURE);
  await page.click(".model-card.active");
  await waitForApp(page, () => window.mlmcLast?.kind === "depth" && window.mlmcLast.points, 150_000);
  await page.click("#results .view3d-toggle");
  await waitForApp(page, () => window.mlmc3d);
  const s = await page.evaluate(() => window.mlmc3d.stats());
  expect(s.points).toBeGreaterThan(50_000);
  expect(s.zMed).toBeGreaterThan(5); // a street scene, metres
  expect(s.fovDeg).toBeGreaterThan(10);
  expect(s.fovDeg).toBeLessThan(90);
  // drag to orbit
  const r = await page.locator(".view3d canvas").boundingBox();
  await page.mouse.move(r.x + r.width / 2, r.y + r.height / 2);
  await page.mouse.down();
  await page.mouse.move(r.x + r.width / 2 + 120, r.y + r.height / 2 + 40, { steps: 5 });
  await page.mouse.up();
  expect(await page.evaluate(() => window.mlmc3d.view.yaw)).toBeLessThan(0);
  // PLY: header + 15 bytes per point
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#results .sam-bar button:not(.primary)")]);
  expect(download.suggestedFilename()).toMatch(/^mlmc-pointcloud-\d+\.ply$/);
  const buf = fs.readFileSync(await download.path());
  const end = buf.indexOf("end_header\n") + 11;
  expect(buf.subarray(0, end).toString()).toContain(`element vertex ${s.points}`);
  expect(buf.length - end).toBe(15 * s.points);
  // close: back to the 2D view
  await page.click(".view3d-close");
  await expect(page.locator(".view3d")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("pipelines: face blur and labelled 3D point cloud", async ({ page }) => {
  const errors = watchErrors(page);
  const run = async (name, kind) => {
    await openApp(page, `?r=${name}#model=${name}`);
    await page.setInputFiles("#media-file", FIXTURE);
    await page.click(".model-card.active");
    await waitForApp(page, (k) => window.mlmcLast?.kind === k, 240_000, kind);
  };
  // face blur: YuNet faces, one stage, the chain's license is YuNet's
  await run("recipe_face_blur", "anonymized");
  await expect(page.locator("#tasks button.active")).toContainText(/Pipelines|パイプライン/);
  const fb = await page.evaluate(() => ({ n: window.mlmcLast.items.length, stages: window.mlmcLast.stages.map((s) => s.name) }));
  expect(fb.n).toBeGreaterThan(0);
  expect(fb.stages).toEqual(["YuNet-n"]);
  await expect(page.locator("#results .stages .badge.permissive")).toContainText("BSD-3-Clause");
  // labelled 3D: MoGe-2 + SegFormer; non-commercial as a whole because of SegFormer
  await run("recipe_labeled_3d", "depth");
  const l3 = await page.evaluate(() => {
    const r = window.mlmcLast;
    return { stages: r.stages.map((s) => s.name), n: r.labels.length, wh: r.w * r.h, sem: r.semantic.stats[0].name };
  });
  expect(l3.stages.slice(0, 2)).toEqual(["MoGe-2-S", "SegFormer-B0 (ADE20K)"]);
  expect(l3.n).toBe(l3.wh);
  expect(l3.sem).toBe("sidewalk");
  await expect(page.locator("#results .stages .badge.restricted")).toBeVisible();
  await expect(page.locator(".model-card.active a[href$='segformer_b0_ade.txt']")).toBeVisible();
  // tap: class and metres together
  await tapFrame(page, 640, 650, 1280, 720);
  await expect(page.locator("#toast")).toContainText(/sidewalk · .* m/);
  // 3D in class colours, then photo colours; PLY with a label per point
  await page.click("#results .view3d-toggle");
  await waitForApp(page, () => window.mlmc3d);
  await page.click("#results .sam-mode button[data-color='photo']");
  await expect(page.locator("#results .sam-mode button[data-color='photo']")).toHaveClass(/active/);
  const points = await page.evaluate(() => window.mlmc3d.stats().points);
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#results .save-ply")]);
  const buf = fs.readFileSync(await download.path());
  const end = buf.indexOf("end_header\n") + 11;
  const head = buf.subarray(0, end).toString();
  expect(head).toContain("property uchar label");
  expect(head).toMatch(/comment label \d+ sidewalk/);
  expect(buf.length - end).toBe(16 * points);
  expect(errors).toEqual([]);
});

test("pipelines: people counting on the sample video", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=recipe_people_count");
  await page.click("#start"); // loads D-FINE-N, runs on the sample clip
  await waitForApp(page, () => window.mlmcLast?.kind === "tracks" && window.mlmcLast.counts.seen > 2, 150_000);
  const r = await page.evaluate(() => ({ stages: window.mlmcLast.stages.map((s) => s.name), line: window.mlmcLast.line }));
  expect(r.stages).toEqual(["D-FINE-N", "ByteTrack"]);
  expect(r.line).toEqual({ axis: "x", pos: 0.5 });
  await expect(page.locator("#results .stages .badge.permissive")).toContainText("Apache-2.0");
  // a horizontal line, moved by a tap; counts start again
  await page.click("#results .sam-mode button[data-axis='y']");
  await waitForApp(page, () => window.mlmcLast?.line.axis === "y");
  await tapFrame(page, 640, 540, 1280, 720);
  await waitForApp(page, () => Math.abs(window.mlmcLast?.line.pos - 0.75) < 0.02);
  await page.click("#results .count-reset");
  await waitForApp(page, () => window.mlmcLast?.counts.fwd === 0 && window.mlmcLast.counts.back === 0);
  // record the viewer (frame + boxes) to a video file
  await page.click("#record");
  await expect(page.locator("#rec-chip")).toBeVisible();
  await page.waitForTimeout(2500);
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click("#record")]);
  expect(dl.suggestedFilename()).toMatch(/^mlmc-recipe_people_count-\d+\.(webm|mp4)$/);
  expect(fs.statSync(await dl.path()).size).toBeGreaterThan(10_000);
  await expect(page.locator("#rec-chip")).toBeHidden();
  expect(errors).toEqual([]);
});

test("pipelines: compare ByteTrack and OC-SORT side by side", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=recipe_people_count");
  await page.click("#start");
  await waitForApp(page, () => window.mlmcLast?.kind === "tracks", 150_000);
  await page.click("#results .count-compare");
  await waitForApp(page, () => window.mlmcLast?.kind === "tracks" && window.mlmcLastB?.kind === "tracks", 150_000);
  const st = await page.evaluate(() => [window.mlmcLast.stages.at(-1).name, window.mlmcLastB.stages.at(-1).name]);
  expect(st).toEqual(["ByteTrack", "OC-SORT"]);
  // the same D-FINE-N on the same frame runs once: B reuses A's detections
  const sh = await page.evaluate(() => [window.mlmcLast.stages[0].shared, window.mlmcLastB.stages[0].shared, window.mlmcLastB.stages[0].ms === window.mlmcLast.stages[0].ms]);
  expect(sh).toEqual([false, true, true]);
  expect(await page.evaluate(() => location.hash)).toContain("vs=recipe_people_count_ocsort");
  // one tap moves the line of both
  await tapFrame(page, 320, 360, 640, 720); // left panel of the side-by-side view
  await waitForApp(page, () => window.mlmcLast?.line.pos < 0.6 && window.mlmcLastB?.line.pos === window.mlmcLast.line.pos);
  expect(errors).toEqual([]);
});

test("pipelines: workout rep counter", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=recipe_rep_count");
  await page.click("#start"); // DWPose-s and its person detector, on the sample clip
  await waitForApp(page, () => window.mlmcLast?.kind === "reps" && window.mlmcLast.subject, 150_000);
  const r = await page.evaluate(() => ({ stages: window.mlmcLast.stages.map((s) => s.name), ex: window.mlmcLast.exercise }));
  expect(r).toEqual({ stages: ["DWPose-s", "reps"], ex: "squat" });
  await expect(page.locator("#results .stages .badge.permissive")).toContainText("Apache-2.0");
  await page.click("#results .sam-mode button[data-ex='pushup']");
  await waitForApp(page, () => window.mlmcLast?.exercise === "pushup");
  await expect(page.locator("#results .sam-mode button.active[data-ex='pushup']")).toBeVisible();
  await page.click("#results .rep-reset");
  await waitForApp(page, () => window.mlmcLast?.reps === 0);
  expect(errors).toEqual([]);
});

test("inference runs off the page's thread: the page keeps drawing", async ({ page }) => {
  const errors = watchErrors(page);
  await openApp(page, "#model=dfine_n");
  await page.click("#start");
  await waitForApp(page, () => window.mlmcLast?.kind === "boxes", 150_000);
  // animation frames per second while D-FINE-N runs back to back (with inference on the
  // page's thread this was about 5 on the test machine; at 60 Hz the page now gets ~55)
  const fps = await page.evaluate(() => new Promise((done) => {
    let n = 0;
    const t0 = performance.now();
    const f = () => { n++; if (performance.now() - t0 < 2000) requestAnimationFrame(f); else done(n / 2); };
    requestAnimationFrame(f);
  }));
  expect(fps).toBeGreaterThan(20);
  expect(errors).toEqual([]);
});
