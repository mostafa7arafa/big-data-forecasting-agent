// Renderer budgets (spec §8; Plan W2 Tasks 1 and 10) measured on the real Line and
// ForecastFan renderers in /lab/perf, from a 1M-point payload of the chart contract
// already in memory (ISO-string x). Numbers are also written to
// test-results/perf/<renderer>*.json.
import { mkdirSync, writeFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { LAB_OFF_URL } from "../../playwright.config";

const POINTS = 1_000_000;
const RUNS = 5; // measured runs, after one warm-up
const FIRST_RENDER_BUDGET_MS = 200;
const PAN_ZOOM_BUDGET_FPS = 50;
// fps sits near the 60 Hz vsync cap, so it barely moves on a loaded machine; the
// longest frame is the jank signal: under 40 ms is at most one missed vsync.
const MAX_GAP_BUDGET_MS = 40;
const SEQUENCE_MS = 2_000;
const RENDERERS = ["line", "fan"] as const;
type Renderer = (typeof RENDERERS)[number];

interface FirstRender {
  renderMs: number;
  genMs: number;
}

async function firstRender(page: Page, r: Renderer): Promise<FirstRender> {
  await page.goto(`/lab/perf?renderer=${r}&points=${POINTS}`);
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

// A scripted 2-second sequence through the renderer's own handlers, repeated: from the
// full extent, six ctrl+wheel steps in (to ~34% of the series), shift+wheel pans left
// and right, six ctrl+wheel steps out (back to the full extent). Every cycle redraws
// at or near the full series. fps is rAF frames per second over the sequence, redraws
// are the renderer's draws, maxGapMs the longest rAF-to-rAF gap.
interface PanZoomStats {
  fps: number;
  frames: number;
  redraws: number;
  ms: number;
  maxGapMs: number;
  fullExtentRedrawMs: number;
}

async function waitDraw(page: Page, before: number): Promise<void> {
  await page.waitForFunction((n) => window.__perf!.draws() > n, before);
}

async function panZoom(page: Page): Promise<PanZoomStats> {
  const plot = page.locator(".u-over");
  const box = (await plot.boundingBox())!;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  await page.mouse.move(cx, cy);
  // Start from the full extent (the fan opens on its recent window): a double-click,
  // timed, is the full-extent redraw.
  const d0 = await page.evaluate(() => window.__perf!.draws());
  const t0 = Date.now();
  await page.mouse.dblclick(cx, cy);
  await waitDraw(page, d0);
  const fullExtentRedrawMs = Date.now() - t0;

  await page.evaluate(() => window.__perf!.startFrames());
  const start = Date.now();
  while (Date.now() - start < SEQUENCE_MS) {
    await page.keyboard.down("Control");
    for (let k = 0; k < 6; k++) {
      await page.mouse.move(cx + (k - 3) * 40, cy);
      await page.mouse.wheel(0, -120);
    }
    await page.keyboard.up("Control");
    await page.keyboard.down("Shift");
    for (let k = 0; k < 6; k++) await page.mouse.wheel(0, -60);
    for (let k = 0; k < 6; k++) await page.mouse.wheel(0, 60);
    await page.keyboard.up("Shift");
    await page.keyboard.down("Control");
    for (let k = 0; k < 6; k++) {
      await page.mouse.move(cx + (k - 3) * 40, cy);
      await page.mouse.wheel(0, 120);
    }
    await page.keyboard.up("Control");
  }
  const stats = await page.evaluate(() => window.__perf!.stopFrames());
  return { ...stats, fullExtentRedrawMs };
}

function record(name: string, data: object): void {
  mkdirSync("test-results/perf", { recursive: true });
  writeFileSync(`test-results/perf/${name}.json`, JSON.stringify({ points: POINTS, ...data }, null, 2));
}

test("lab pages render with NUXT_PUBLIC_LAB=1", async ({ page }) => {
  await page.goto("/lab/perf?points=1000");
  await expect(page.getByText("illustrative data")).toBeVisible();
  await expect(page.getByTestId("lab-disabled")).toHaveCount(0);
});

test("a page without custom charts fetches no Vega chunk", async ({ page }) => {
  await page.goto("/lab/chat?case=formatted&theme=light");
  await expect(page.getByTestId("lab-chat-frame")).toBeVisible();
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const scripts = await page.evaluate(async () => {
    const urls = performance
      .getEntriesByType("resource")
      .map((e) => e.name)
      .filter((u) => /\.js(?:\?|$)/.test(u));
    const hits: string[] = [];
    for (const url of urls) {
      const text = await (await fetch(url)).text();
      // Vega's canvas renderer lives in the lazily imported Vega chunk only.
      if (text.includes("CanvasRenderer")) hits.push(url);
    }
    return { count: urls.length, hits };
  });
  expect(scripts.count).toBeGreaterThan(0);
  expect(scripts.hits).toEqual([]);
});

test("lab pages are disabled without NUXT_PUBLIC_LAB", async ({ page }) => {
  await page.goto(`${LAB_OFF_URL}/lab/perf?points=1000`);
  await expect(page.getByTestId("lab-disabled")).toContainText("Lab disabled");
  await expect(page.getByTestId("chart-host")).toHaveCount(0);
  expect(await page.evaluate(() => typeof window.__perf)).toBe("undefined");
});

for (const r of RENDERERS) {
  test(`${r}: 1M-point first render < ${FIRST_RENDER_BUDGET_MS} ms`, async ({ page }) => {
    await firstRender(page, r); // warm-up
    const runs: FirstRender[] = [];
    for (let k = 0; k < RUNS; k++) runs.push(await firstRender(page, r));
    const renderMs = runs.map((x) => x.renderMs);
    const result = {
      firstRenderMedianMs: median(renderMs),
      firstRenderRunsMs: renderMs,
      genMedianMs: median(runs.map((x) => x.genMs)),
    };
    console.log(`[perf] ${r} first render`, JSON.stringify(result));
    record(r, { renderer: r, firstRender: result });
    expect(result.firstRenderMedianMs).toBeLessThan(FIRST_RENDER_BUDGET_MS);
  });

  test(`${r}: pan and zoom >= ${PAN_ZOOM_BUDGET_FPS} fps, no frame over ${MAX_GAP_BUDGET_MS} ms`, async ({ page }) => {
    await firstRender(page, r);
    const stats = await panZoom(page);
    console.log(`[perf] ${r} pan/zoom`, JSON.stringify(stats));
    record(`${r}-panzoom`, { renderer: r, ...stats });
    expect(stats.redraws, "the sequence must redraw the chart").toBeGreaterThan(20);
    expect(stats.fps).toBeGreaterThanOrEqual(PAN_ZOOM_BUDGET_FPS);
    expect(stats.maxGapMs).toBeLessThan(MAX_GAP_BUDGET_MS);
  });
}

test("table: 50,000 rows scroll within the 33 ms frame budget with sticky header and stable column widths", async ({ page }) => {
  const ROWS = 50_000;
  const FRAME_BUDGET_MS = 33;
  const STEP_PX = 180;
  const WARMUP = 20;
  const STEPS = 120;

  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });

  await page.goto(`/lab/perf?renderer=table&rows=${ROWS}`);
  await page.waitForFunction(() => window.__perf?.ready === true, null, { timeout: 30_000 });

  const stats = await page.evaluate(
    ({ step, warmup, steps }) =>
      new Promise<{
        maxFrameMs: number;
        over: number[];
        bodyHeight: number;
        domRows: number;
        initialWidths: number[];
        midWidths: number[];
        endWidths: number[];
        stickyDelta: number;
        lastRowIndex: string | null;
        rowCountAttr: string | null;
      }>((resolve) => {
        const scroller = document.querySelector<HTMLElement>(".tbl__scroll")!;
        const table = scroller.querySelector<HTMLTableElement>("table")!;
        const widths = () =>
          [...table.querySelectorAll("thead th")].map((th) => Math.round(th.getBoundingClientRect().width));
        const initialWidths = widths();
        let midWidths: number[] = [];
        let last = 0;
        let n = 0;
        let maxFrameMs = 0;
        const over: number[] = [];
        const frame = (now: number) => {
          if (last) {
            const dt = now - last;
            if (n > warmup) {
              maxFrameMs = Math.max(maxFrameMs, dt);
              if (dt > 33) over.push(Math.round(dt));
            }
          }
          last = now;
          n++;
          if (n === warmup + Math.floor(steps / 2)) midWidths = widths();
          if (n >= warmup + steps) {
            // Jump to the very bottom of the 50,000 rows and verify sticky header & widths.
            scroller.scrollTop = scroller.scrollHeight;
            requestAnimationFrame(() => {
              const endWidths = widths();
              const scrollerTop = scroller.getBoundingClientRect().top;
              const thTop = table.querySelector("thead th")!.getBoundingClientRect().top;
              const rows = [...table.querySelectorAll("tbody tr.tbl__row")];
              resolve({
                maxFrameMs,
                over,
                bodyHeight: scroller.clientHeight,
                domRows: rows.length,
                initialWidths,
                midWidths,
                endWidths,
                stickyDelta: Math.abs(thTop - scrollerTop),
                lastRowIndex: rows.at(-1)?.getAttribute("aria-rowindex") ?? null,
                rowCountAttr: table.getAttribute("aria-rowcount"),
              });
            });
            return;
          }
          if (n > warmup) scroller.scrollTop += step;
          requestAnimationFrame(frame);
        };
        requestAnimationFrame(frame);
      }),
    { step: STEP_PX, warmup: WARMUP, steps: STEPS },
  );

  console.log("[perf] table 50k scroll", JSON.stringify(stats));
  record("table-50k-scroll", { rows: ROWS, ...stats });

  expect(stats.bodyHeight).toBeLessThanOrEqual(420);
  expect(stats.domRows).toBeGreaterThan(0);
  expect(stats.domRows).toBeLessThan(80);
  expect(stats.over, "frames over 33 ms").toEqual([]);
  expect(stats.maxFrameMs).toBeLessThanOrEqual(FRAME_BUDGET_MS);
  expect(stats.midWidths).toEqual(stats.initialWidths);
  expect(stats.endWidths).toEqual(stats.initialWidths);
  expect(stats.stickyDelta).toBeLessThanOrEqual(2);
  expect(stats.rowCountAttr).toBe("50001");
  expect(Number(stats.lastRowIndex)).toBe(50001);
  expect(errors).toEqual([]);
});
