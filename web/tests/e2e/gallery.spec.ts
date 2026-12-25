// Chart gallery (Plan W2 Task 5): /lab/charts draws every payload fixture through
// ChartCard in both themes. One golden per implemented kind per theme, committed
// under tests/e2e/__screenshots__/gallery.spec.ts/, and no console errors.
// Deterministic: fixed viewport, scale and time zone, Public Sans loaded before capture,
// reduced motion, animations and caret off.
import { expect, test, type Page } from "@playwright/test";

// A zone west of UTC: a chart that read payload stamps as local time would shift
// every tick a day back here, and the goldens would pin the mistake.
test.use({ timezoneId: "America/Los_Angeles" });

const IMPLEMENTED = [
  "line", "area", "forecast_fan", "small_multiples", "kpi", "kpi_trend",
  "bar", "heatmap", "map", "histogram", "box", "scatter",
] as const;
const STATES = ["state_loading", "state_error", "state_empty", "state_downsampled"] as const;
const THEMES = ["light", "night"] as const;

async function openGallery(page: Page, errors: string[]): Promise<void> {
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.emulateMedia({ reducedMotion: "reduce", colorScheme: "light" });
  await page.goto("/lab/charts");
  // fonts.ready can settle before a client-rendered page has asked for a face, so
  // load the faces the canvases use explicitly, then confirm.
  await page.evaluate(() =>
    Promise.all(['400 11px "Public Sans"', '600 10px "Public Sans"', '600 32px "Public Sans"'].map((f) => document.fonts.load(f))),
  );
  expect(await page.evaluate(() => document.fonts.check('400 11px "Public Sans"') && document.fonts.check('600 10px "Public Sans"'))).toBe(true);
  // Every implemented chart in both sheets has drawn.
  for (const t of THEMES)
    for (const k of IMPLEMENTED)
      await expect(page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=${k}] .chart-card`)).toHaveAttribute("data-drawn", "true");
  // Let the redraw after fonts.ready land.
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
}

test("gallery: every implemented kind in both themes matches its golden, with no console errors", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  await expect(page.getByText("illustrative data").first()).toBeVisible();
  for (const t of THEMES) {
    for (const k of [...IMPLEMENTED, ...STATES]) {
      const frame = page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=${k}]`);
      await frame.scrollIntoViewIfNeeded();
      // Off-screen cards are frozen to images (useFreeze): the capture is of the card
      // thawed and drawn afresh.
      const card = frame.locator(".chart-card");
      if ((await card.count()) && (await card.getAttribute("data-state")) === "ready") {
        await expect(card).not.toHaveAttribute("data-frozen");
        await expect(card).toHaveAttribute("data-drawn", "true");
        await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      }
      await expect(frame).toHaveScreenshot(`${k}-${t}.png`);
    }
  }
  expect(errors).toEqual([]);
});

test("gallery: the card states read as written", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  const sheet = page.locator("section[data-theme=light]");
  await expect(sheet.locator(".lab-charts__frame[data-kind=state_error] .chart-card")).toHaveAttribute("data-state", "error");
  await expect(sheet.locator(".lab-charts__frame[data-kind=state_error]")).toContainText("unsupported chart payload version 2");
  await expect(sheet.locator(".lab-charts__frame[data-kind=state_empty] .chart-card")).toHaveAttribute("data-state", "empty");
  await expect(sheet.locator(".lab-charts__frame[data-kind=state_downsampled]")).toContainText("downsampled from 1M points");
  await expect(sheet.locator(".lab-charts__frame[data-kind=bar] .chart-card")).toHaveAttribute("data-state", "ready");
});

test("gallery: the fan legend toggles the seasonal-naive baseline", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  const toggle = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=forecast_fan]").getByRole("button", { name: "seasonal naive" });
  await expect(toggle).toHaveAttribute("aria-pressed", "false");
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", "true");
  expect(errors).toEqual([]);
});

test("gallery: hovering a chart shows the date and the value in compact units", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  const fan = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=forecast_fan] .u-over");
  await fan.scrollIntoViewIfNeeded();
  const box = (await fan.boundingBox())!;
  await fan.hover({ position: { x: box.width - 4, y: box.height / 2 } });
  const tip = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=forecast_fan] .chart-tip");
  await expect(tip).toBeVisible();
  await expect(tip).toContainText("2024-03-01");
  await expect(tip).toContainText("forecast");
  await expect(tip).toContainText("32");
  expect(errors).toEqual([]);
});
