// Renderer budgets (Plan W2 Task 1) for uPlot, the renderer chosen in
// docs/superpowers/plans/2026-11-15-plan-w2-followups.md. Numbers are also written
// to test-results/perf/uplot*.json.
import { mkdirSync, writeFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { LAB_OFF_URL } from "../../playwright.config";

const POINTS = 1_000_000;
const RUNS = 5; // measured runs, after one warm-up
const FIRST_RENDER_BUDGET_MS = 200;
const PAN_ZOOM_BUDGET_FPS = 50;
const SEQUENCE_MS = 2_000;

interface FirstRender {
  renderMs: number;
  genMs: number;
}

async function firstRender(page: Page): Promise<FirstRender> {
  await page.goto(`/lab/perf?points=${POINTS}`);
  await page.waitForFunction(() => window.__perf?.ready === true, null, { timeout: 60_000 });
  return page.evaluate(() => {
    const p = window.__perf!;
    return { renderMs: p.renderMs!, genMs: p.genMs };
  });
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

// Scripted 2-second sequence from the full 1M-point extent, repeated: six wheel
// steps in, drag left, drag right, six wheel steps out (back to the full extent).
// Every cycle redraws at or near the full series. Redraws count only frames in
// which the x range changed; maxGapMs is the longest rAF-to-rAF gap.
interface PanZoomStats {
  fps: number;
  frames: number;
  redraws: number;
  ms: number;
  maxGapMs: number;
  moved: boolean;
}

async function panZoom(page: Page): Promise<PanZoomStats> {
  const box = (await page.getByTestId("chart-host").boundingBox())!;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  const before = await page.evaluate(() => window.__perf!.view());
  let moved = false;
  await page.mouse.move(cx, cy);
  await page.evaluate(() => window.__perf!.startFrames());
  const start = Date.now();
  while (Date.now() - start < SEQUENCE_MS) {
    for (let k = 0; k < 6; k++) {
      await page.mouse.move(cx + (k - 3) * 40, cy);
      await page.mouse.wheel(0, -120);
    }
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    await page.mouse.move(cx - 150, cy, { steps: 12 });
    await page.mouse.move(cx + 150, cy, { steps: 24 });
    await page.mouse.up();
    const mid = await page.evaluate(() => window.__perf!.view());
    moved ||= mid[0] !== before[0] || mid[1] !== before[1];
    for (let k = 0; k < 6; k++) {
      await page.mouse.move(cx + (k - 3) * 40, cy);
      await page.mouse.wheel(0, 120);
    }
  }
  const stats = await page.evaluate(() => window.__perf!.stopFrames());
  return { fps: stats.fps, frames: stats.frames, redraws: stats.redraws, ms: stats.ms, maxGapMs: stats.maxGapMs, moved };
}

function record(name: string, data: object): void {
  mkdirSync("test-results/perf", { recursive: true });
  writeFileSync(`test-results/perf/${name}.json`, JSON.stringify({ renderer: "uplot", points: POINTS, ...data }, null, 2));
}

test("lab pages render with NUXT_PUBLIC_LAB=1", async ({ page }) => {
  await page.goto("/lab/perf?points=1000");
  await expect(page.getByText("illustrative data")).toBeVisible();
  await expect(page.getByTestId("lab-disabled")).toHaveCount(0);
});

test("lab pages are disabled without NUXT_PUBLIC_LAB", async ({ page }) => {
  await page.goto(`${LAB_OFF_URL}/lab/perf?points=1000`);
  await expect(page.getByTestId("lab-disabled")).toContainText("Lab disabled");
  await expect(page.getByTestId("chart-host")).toHaveCount(0);
  expect(await page.evaluate(() => typeof window.__perf)).toBe("undefined");
});

test(`uplot: 1M-point line first render < ${FIRST_RENDER_BUDGET_MS} ms`, async ({ page }) => {
  await firstRender(page); // warm-up
  const runs: FirstRender[] = [];
  for (let r = 0; r < RUNS; r++) runs.push(await firstRender(page));
  const renderMs = runs.map((r) => r.renderMs);
  const result = {
    firstRenderMedianMs: median(renderMs),
    firstRenderRunsMs: renderMs,
    genMedianMs: median(runs.map((r) => r.genMs)),
  };
  console.log("[perf] uplot first render", JSON.stringify(result));
  record("uplot", { firstRender: result });
  expect(result.firstRenderMedianMs).toBeLessThan(FIRST_RENDER_BUDGET_MS);
});

test(`uplot: pan and zoom >= ${PAN_ZOOM_BUDGET_FPS} fps`, async ({ page }) => {
  await firstRender(page);
  const stats = await panZoom(page);
  console.log("[perf] uplot pan/zoom", JSON.stringify(stats));
  record("uplot-panzoom", stats);
  expect(stats.moved, "the sequence must change the x range").toBe(true);
  expect(stats.redraws, "the sequence must redraw the chart").toBeGreaterThan(20);
  expect(stats.fps).toBeGreaterThanOrEqual(PAN_ZOOM_BUDGET_FPS);
});
