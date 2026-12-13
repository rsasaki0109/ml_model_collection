// Browser tests for web/: serve the repository root, open /web/ in Chromium.
//   cd tests/web && npm ci && npx playwright install chromium && npx playwright test
import { defineConfig, devices } from "@playwright/test";

const proxy = process.env.HTTPS_PROXY
  ? { server: process.env.HTTPS_PROXY, bypass: "127.0.0.1,localhost" } // sandboxed dev environments
  : undefined;
const PORT = Number(process.env.MLMC_PORT || 8765);

export default defineConfig({
  testDir: ".",
  testMatch: /.*\.spec\.mjs/,
  timeout: 180_000,
  expect: { timeout: 60_000 },
  fullyParallel: false,
  workers: 1, // the tests measure / load models; run them one at a time
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://127.0.0.1:${PORT}/web/`,
    launchOptions: { proxy },
    trace: "off",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1360, height: 900 } } },
    { name: "mobile", use: { ...devices["Pixel 7"] }, testMatch: /ui\.spec\.mjs/ },
  ],
  webServer: {
    command: `python3 -m http.server ${PORT} --bind 127.0.0.1`,
    cwd: "../..",
    url: `http://127.0.0.1:${PORT}/web/`,
    reuseExistingServer: !process.env.CI,
  },
});
