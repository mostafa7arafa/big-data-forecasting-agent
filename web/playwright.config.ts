import { defineConfig, devices } from "@playwright/test";

// e2e runs against a production build served by `nuxt preview` with the lab pages
// enabled, on :3100 so it never clashes with a dev server on :3000. A second preview
// of the same build on :3101 runs with the lab off, to test the gate.
const PORT = 3100;
export const LAB_OFF_URL = "http://localhost:3101";
const NUXT = "./node_modules/.bin/nuxt";

export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: false,
  workers: 1, // perf runs must not compete for the CPU
  retries: 0,
  timeout: 180_000,
  reporter: [["list"]],
  // Goldens are committed: tests/e2e/__screenshots__/<spec file>/<name>.png
  snapshotPathTemplate: "{testDir}/__screenshots__/{testFileName}/{arg}{ext}",
  expect: { toHaveScreenshot: { animations: "disabled", caret: "hide", scale: "css" } },
  use: {
    baseURL: `http://localhost:${PORT}`,
    ...devices["Desktop Chrome"],
    viewport: { width: 1280, height: 800 },
    deviceScaleFactor: 1,
  },
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  // Servers start in order, each awaited, so the second reuses the first's build.
  webServer: [
    {
      command: `${NUXT} build && ${NUXT} preview --port ${PORT}`,
      url: `http://localhost:${PORT}`,
      env: { NUXT_PUBLIC_LAB: "1", PORT: String(PORT) },
      reuseExistingServer: false,
      timeout: 240_000,
      stdout: "ignore",
      stderr: "pipe",
    },
    {
      command: `${NUXT} preview --port 3101`,
      url: LAB_OFF_URL,
      env: { NUXT_PUBLIC_LAB: "0", PORT: "3101" },
      reuseExistingServer: false,
      timeout: 60_000,
      stdout: "ignore",
      stderr: "pipe",
    },
  ],
});
