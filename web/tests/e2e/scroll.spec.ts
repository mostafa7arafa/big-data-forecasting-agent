// A thread of 30 charts scrolls without dropped frames (spec §8; Plan W2 Task 10a).
// /lab/perf?thread=30 draws 30 ChartCards from the payload fixtures (mixed kinds).
// The thread scrolls in its own panel, as the workspace's chat column does, top to
// bottom at a fixed speed, one step per animation frame, and
// every frame records its duration and the canvases in the document. Off-screen cards
// are frozen to images (composables/useFreeze.ts), so:
//   - after warm-up, no frame takes longer than 33 ms (two frames at 60 Hz);
//   - at any time, at most visible + 2 canvases exist, where visible counts the
//     canvases that intersect the scrolling panel (the +2 are cards thawed ahead of the
//     scroll).
import { mkdirSync, writeFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

const CARDS = 30;
const FRAME_BUDGET_MS = 33;
const EXTRA_CANVASES = 2;
const STEP_PX = 12; // per frame: 720 px/s at 60 Hz
const WARMUP_FRAMES = 30;

interface ScrollStats {
  frames: number;
  maxFrameMs: number;
  over: number[];
  maxExtraCanvases: number;
  maxCanvases: number;
  maxVisibleCanvases: number;
  scrolledPx: number;
}

test.use({ viewport: { width: 1440, height: 900 } });

test(`thread of ${CARDS} charts: no frame over ${FRAME_BUDGET_MS} ms, at most visible + ${EXTRA_CANVASES} canvases`, async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  await page.goto(`/lab/perf?thread=${CARDS}`);
  await expect(page.getByText("illustrative data")).toBeVisible();
  const cards = page.locator(".chart-card");
  await expect(cards).toHaveCount(CARDS);
  for (let i = 0; i < CARDS; i++) await expect(cards.nth(i)).toHaveAttribute("data-drawn", "true", { timeout: 20_000 });
  // Out-of-reach cards have frozen: the buffers left are near the viewport.
  await page.waitForFunction(() => document.querySelectorAll(".chart-card[data-frozen]").length > 10);

  const stats: ScrollStats = await page.evaluate(
    ({ step, warmup }) =>
      new Promise<ScrollStats>((resolve) => {
        const panel = document.querySelector<HTMLElement>("[data-testid=thread-scroller]")!;
        panel.scrollTop = 0;
        const end = panel.scrollHeight - panel.clientHeight;
        const box = panel.getBoundingClientRect();
        let last = 0;
        let n = 0;
        let maxFrameMs = 0;
        const over: number[] = [];
        let maxExtra = 0;
        let maxAll = 0;
        let maxVisible = 0;
        const count = () => {
          const all = [...document.querySelectorAll(".chart-card canvas")];
          const visible = all.filter((c) => {
            const r = c.getBoundingClientRect();
            return r.bottom > box.top && r.top < box.bottom && r.height > 0;
          }).length;
          maxExtra = Math.max(maxExtra, all.length - visible);
          maxAll = Math.max(maxAll, all.length);
          maxVisible = Math.max(maxVisible, visible);
        };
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
          count();
          if (panel.scrollTop >= end - 1) {
            resolve({ frames: n, maxFrameMs, over, maxExtraCanvases: maxExtra, maxCanvases: maxAll, maxVisibleCanvases: maxVisible, scrolledPx: panel.scrollTop });
            return;
          }
          // Warm-up frames hold still; then a fixed step per frame.
          if (n > warmup) panel.scrollTop += step;
          requestAnimationFrame(frame);
        };
        requestAnimationFrame(frame);
      }),
    { step: STEP_PX, warmup: WARMUP_FRAMES },
  );

  console.log("[perf] thread scroll", JSON.stringify(stats));
  mkdirSync("test-results/perf", { recursive: true });
  writeFileSync("test-results/perf/thread-scroll.json", JSON.stringify({ cards: CARDS, stepPx: STEP_PX, ...stats }, null, 2));

  expect(stats.scrolledPx, "the thread must be taller than the viewport").toBeGreaterThan(5_000);
  expect(stats.over, "frames over the budget").toEqual([]);
  expect(stats.maxFrameMs).toBeLessThanOrEqual(FRAME_BUDGET_MS);
  expect(stats.maxExtraCanvases).toBeLessThanOrEqual(EXTRA_CANVASES);
  // The cards on screen at the end are live, not images.
  const live = await page.evaluate(() => {
    const box = document.querySelector("[data-testid=thread-scroller]")!.getBoundingClientRect();
    return [...document.querySelectorAll(".chart-card")].filter((c) => {
      const r = c.getBoundingClientRect();
      return r.top >= box.top && r.bottom <= box.bottom && c.querySelector("canvas");
    }).length;
  });
  await expect(page.locator(".chart-card[data-frozen]").filter({ has: page.locator("img") })).not.toHaveCount(0);
  expect(live, "a fully visible canvas card at the bottom is live").toBeGreaterThan(0);
  expect(errors).toEqual([]);
});
