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
const CUSTOM = ["custom", "custom_facet", "custom_scatter"] as const;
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

async function showCustomFrame(page: Page, frame: ReturnType<Page["locator"]>): Promise<void> {
  const card = frame.locator(".chart-card");
  // A card that draws while only partly scrolled into view can grow past the
  // viewport and freeze; wait for the draw, scroll again, then wait for the thaw.
  await frame.scrollIntoViewIfNeeded();
  await expect(card).toHaveAttribute("data-drawn", "true", { timeout: 30_000 });
  await frame.scrollIntoViewIfNeeded();
  await expect(card).not.toHaveAttribute("data-frozen", "", { timeout: 10_000 });
  await expect(card).toHaveAttribute("data-drawn", "true", { timeout: 30_000 });
  await expect(frame.locator("canvas")).toBeVisible();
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

test("gallery: custom charts match their goldens in both themes, with no console errors", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  for (const t of THEMES) {
    for (const k of CUSTOM) {
      await expect(
        page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=${k}] .chart-card`),
        `${t} ${k}`,
      ).toHaveAttribute("data-drawn", "true", { timeout: 30_000 });
    }
  }
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  for (const t of THEMES) {
    for (const k of CUSTOM) {
      const frame = page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=${k}]`);
      await frame.scrollIntoViewIfNeeded();
      const card = frame.locator(".chart-card");
      await expect(card).not.toHaveAttribute("data-frozen");
      await expect(card).toHaveAttribute("data-drawn", "true");
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      await expect(frame).toHaveScreenshot(`${k}-${t}.png`);
    }
  }
  expect(errors).toEqual([]);
});

test("gallery: a custom chart draws its text at the width Vega measured", async ({ page }) => {
  // Vega measures on a canvas outside the page. A font setting inherited from the page
  // (equal-width digits) widens only the drawn text, and long numbers run into the axis title.
  await openGallery(page, []);
  const frame = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=custom]");
  await showCustomFrame(page, frame);
  const [drawn, measured] = await frame.locator("canvas").evaluate((el) =>
    [el as HTMLCanvasElement, document.createElement("canvas")].map((c) => {
      const ctx = c.getContext("2d")!;
      ctx.save();
      ctx.font = '11px "Public Sans"';
      const w = ctx.measureText("2,111,111").width;
      ctx.restore();
      return w;
    }),
  );
  expect(drawn).toBeCloseTo(measured!, 1);
});

test("gallery: custom charts draw under a CSP that forbids unsafe-eval", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  const csp = [
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
  ].join("; ");
  await page.route("**/*", async (route) => {
    if (route.request().resourceType() !== "document") return route.continue();
    const response = await route.fetch();
    await route.fulfill({ response, headers: { ...response.headers(), "content-security-policy": csp } });
  });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.emulateMedia({ reducedMotion: "reduce", colorScheme: "light" });
  await page.goto("/lab/charts");
  for (const t of THEMES) {
    for (const k of CUSTOM) {
      await expect(
        page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=${k}] .chart-card`),
        `${t} ${k}`,
      ).toHaveAttribute("data-drawn", "true", { timeout: 30_000 });
    }
  }
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  expect(errors).toEqual([]);
});

test("gallery: a narrow card scrolls its custom plot in its own box, reachable by keyboard", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.setViewportSize({ width: 520, height: 800 });
  await page.emulateMedia({ reducedMotion: "reduce", colorScheme: "light" });
  await page.goto("/lab/charts");
  const frame = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=custom]");
  const card = frame.locator(".chart-card");
  await showCustomFrame(page, frame);
  const box = card.locator(".custom__scroll");
  await expect(box).toHaveAttribute("tabindex", "0");
  await expect(box).toHaveAttribute("role", "group");
  expect(await box.getAttribute("aria-label")).toContain("Monthly units with 3-month rolling average");
  const metrics = await box.evaluate((el) => ({ scrollWidth: el.scrollWidth, clientWidth: el.clientWidth }));
  expect(metrics.scrollWidth).toBeGreaterThan(metrics.clientWidth);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  // Frozen images stay inside the custom plot box too, and never widen the page.
  await page.locator("section[data-theme=night] .lab-charts__frame[data-kind=custom_scatter]").scrollIntoViewIfNeeded();
  await expect(card).toHaveAttribute("data-frozen", "", { timeout: 5_000 });
  await expect(card.locator(".chart-card__shot")).not.toHaveCount(0);
  expect(await card.locator(".chart-card__plot").evaluate((el) => getComputedStyle(el).overflowX)).toBe("hidden");
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test("gallery: hovering a custom scatter point shows its values as text", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  const frame = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=custom_scatter]");
  await showCustomFrame(page, frame);
  const canvas = frame.locator("canvas");
  const target = await canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    const ctx = c.getContext("2d")!;
    const { width, height } = c;
    const data = ctx.getImageData(0, 0, width, height).data;
    const blue: [number, number][] = [];
    let bx = 0;
    let by = 0;
    let bn = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const r = data[i]!;
        const g = data[i + 1]!;
        const b = data[i + 2]!;
        if (r > b + 20 && r > g + 10) {
          bx += x;
          by += y;
          bn++;
        } else if (b > r + 30 && g > 100 && b > 150) {
          blue.push([x, y]);
        }
      }
    }
    if (!bn || !blue.length) return null;
    const brown = { x: bx / bn, y: by / bn };
    const buckets = new Map<string, [number, number][]>();
    for (const [x, y] of blue) {
      if (Math.hypot(x - brown.x, y - brown.y) < 25) continue;
      const key = `${Math.floor(x / 10)}:${Math.floor(y / 10)}`;
      const list = buckets.get(key) ?? [];
      list.push([x, y]);
      buckets.set(key, list);
    }
    let best: [number, number][] = [];
    for (const list of buckets.values()) if (list.length > best.length) best = list;
    if (!best.length) return null;
    return {
      x: best.reduce((a, p) => a + p[0], 0) / best.length,
      y: best.reduce((a, p) => a + p[1], 0) / best.length,
      width,
      height,
    };
  });
  expect(target).not.toBeNull();
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(
    box.x + (target!.x / target!.width) * box.width,
    box.y + (target!.y / target!.height) * box.height,
  );
  const tip = frame.locator(".custom-tip");
  await expect(tip).toBeVisible();
  await expect(tip).toContainText("Label");
  await expect(tip).toContainText("X");
  await expect(tip).toContainText("Y");
  await expect(tip.locator("img")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("gallery: custom tooltips stay inside the card and flip up at the bottom", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  const frame = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=custom_scatter]");
  await showCustomFrame(page, frame);
  const card = frame.locator(".chart-card");
  const canvas = frame.locator("canvas");
  const targets = await canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    const ctx = c.getContext("2d")!;
    const { width, height } = c;
    const data = ctx.getImageData(0, 0, width, height).data;
    const buckets = new Map<string, [number, number][]>();
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const r = data[i]!;
        const g = data[i + 1]!;
        const b = data[i + 2]!;
        const brown = r > b + 20 && r > g + 10;
        const blue = b > r + 30 && g > 100 && b > 150;
        if (!brown && !blue) continue;
        const key = `${Math.floor(x / 18)}:${Math.floor(y / 18)}`;
        const list = buckets.get(key) ?? [];
        list.push([x, y]);
        buckets.set(key, list);
      }
    }
    const clusters: { x: number; y: number }[] = [];
    for (const list of buckets.values()) {
      if (list.length < 12) continue;
      clusters.push({
        x: list.reduce((a, p) => a + p[0], 0) / list.length,
        y: list.reduce((a, p) => a + p[1], 0) / list.length,
      });
    }
    const lowest = clusters.reduce((a, b) => (b.y > a.y ? b : a));
    const rightmost = clusters.reduce((a, b) => (b.x > a.x ? b : a));
    return { lowest, rightmost, width, height };
  });
  const box = (await canvas.boundingBox())!;
  const checkTip = async (target: { x: number; y: number }, expectAbove: boolean) => {
    await page.mouse.move(
      box.x + (target.x / targets.width) * box.width,
      box.y + (target.y / targets.height) * box.height,
    );
    const tip = frame.locator(".custom-tip");
    await expect(tip).toBeVisible();
    const tb = (await tip.boundingBox())!;
    const cb = (await card.boundingBox())!;
    const vp = page.viewportSize()!;
    const pointY = box.y + (target.y / targets.height) * box.height;
    expect(tb.x).toBeGreaterThanOrEqual(cb.x - 1);
    expect(tb.x + tb.width).toBeLessThanOrEqual(cb.x + cb.width + 1);
    expect(tb.y).toBeGreaterThanOrEqual(0);
    expect(tb.y + tb.height).toBeLessThanOrEqual(vp.height);
    if (expectAbove) expect(tb.y + tb.height).toBeLessThan(pointY + 1);
  };
  await checkTip(targets.lowest, true);
  await page.mouse.move(1, 1);
  await checkTip(targets.rightmost, false);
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
