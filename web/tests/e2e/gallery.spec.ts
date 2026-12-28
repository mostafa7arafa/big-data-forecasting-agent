// Chart gallery (Plan W2 Task 5): /lab/charts draws every payload fixture through
// ChartCard in both themes. One golden per implemented kind per theme, committed
// under tests/e2e/__screenshots__/gallery.spec.ts/, and no console errors.
// Deterministic: fixed viewport, scale and time zone, Public Sans loaded before capture,
// reduced motion, animations and caret off.
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";

const FIXTURES = resolve(process.cwd(), "../tests/fixtures/charts");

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

test("gallery: table matches its goldens in both themes, with no console errors", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  for (const t of THEMES) {
    const frame = page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=table]`);
    await frame.scrollIntoViewIfNeeded();
    const card = frame.locator(".chart-card");
    await expect(card).toHaveAttribute("data-drawn", "true");
    await expect(card).not.toHaveAttribute("data-frozen");
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await expect(frame).toHaveScreenshot(`table-${t}.png`);
  }
  expect(errors).toEqual([]);
});

test("gallery: table scrolls sideways inside its card at 360 px with no page scroll, header moves with body, and long cells clip with title", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.setViewportSize({ width: 360, height: 800 });
  await page.emulateMedia({ reducedMotion: "reduce", colorScheme: "light" });
  await page.goto("/lab/charts");
  const frame = page.locator("section[data-theme=light] .lab-charts__frame[data-kind=table]");
  const card = frame.locator(".chart-card");
  await frame.scrollIntoViewIfNeeded();
  await expect(card).toHaveAttribute("data-drawn", "true");

  // Page never scrolls horizontally at 360 px.
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);

  const scroller = card.locator(".tbl__scroll");
  await expect(scroller).toHaveAttribute("tabindex", "0");
  const metrics = await scroller.evaluate((el) => {
    const th0 = el.querySelector("thead th")!.getBoundingClientRect();
    const td0 = el.querySelector("tbody tr.tbl__row td")!.getBoundingClientRect();
    const longCell = el.querySelectorAll("tbody tr.tbl__row td")[1] as HTMLElement;
    const style = getComputedStyle(longCell);
    const beforeTh = th0.left;
    const beforeTd = td0.left;
    el.scrollLeft = 80;
    const afterTh = el.querySelector("thead th")!.getBoundingClientRect().left;
    const afterTd = el.querySelector("tbody tr.tbl__row td")!.getBoundingClientRect().left;
    return {
      scrollWidth: el.scrollWidth,
      clientWidth: el.clientWidth,
      scrollLeft: el.scrollLeft,
      thShift: Math.round(beforeTh - afterTh),
      tdShift: Math.round(beforeTd - afterTd),
      longTitle: longCell.getAttribute("title"),
      longScrollWidth: longCell.scrollWidth,
      longClientWidth: longCell.clientWidth,
      whiteSpace: style.whiteSpace,
      textOverflow: style.textOverflow,
    };
  });
  expect(metrics.scrollWidth).toBeGreaterThan(metrics.clientWidth);
  expect(metrics.scrollLeft).toBeGreaterThan(0);
  expect(metrics.thShift).toBeGreaterThan(0);
  expect(metrics.thShift).toBe(metrics.tdShift);
  expect(metrics.longTitle).toBe("Northbound Regional Distribution Hub — Bay 14");
  expect(metrics.whiteSpace).toBe("nowrap");
  expect(metrics.textOverflow).toBe("ellipsis");
  expect(metrics.longScrollWidth).toBeGreaterThan(metrics.longClientWidth);
  expect(errors).toEqual([]);
});

test("table C1: no number cell is ever cut (row 61, page 2 row 1500, sort desc, 38-digit int, negative decimal)", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  const BIG_38 = "99999999999999999999999999999999999999";
  const allRows = Array.from({ length: 2000 }, (_, i) => [
    i === 1500 ? BIG_38 : i === 61 ? 2_500_000_000 : i,
    i === 1500 ? "-98765432109.1234567" : i === 61 ? -12_345_678.9012345 : 1.5,
    i < 1000 ? 2025 : 2_500_000,
    `Station corridor segment number ${i + 1} north terminal`,
  ]);
  const cols = [
    { name: "n", type: "integer", unit: null },
    { name: "dec", type: "number", unit: "USD" },
    { name: "yr", type: "integer", unit: null },
    { name: "note", type: "text", unit: null },
  ];

  await page.route("**/charts/demo/full/c_live*", async (route) => {
    const u = new URL(route.request().url());
    const p = Number(u.searchParams.get("page") ?? 0);
    const sort = u.searchParams.get("sort");
    const desc = u.searchParams.get("desc") === "true";
    let ordered = [...allRows];
    if (sort === "n") {
      ordered.sort((a, b) => {
        const av = BigInt(String(a[0]));
        const bv = BigInt(String(b[0]));
        return av === bv ? 0 : av < bv ? (desc ? 1 : -1) : desc ? -1 : 1;
      });
    }
    const slice = ordered.slice(p * 1000, (p + 1) * 1000);
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        version: 1,
        chart_id: "c_live",
        kind: "table",
        dataset: "demo",
        cutoff: null,
        title: "C1 width proof",
        notes: [],
        downsampled: null,
        spec: { kind: "table", title: "C1 width proof", handle: "r_c1", columns: null },
        data: { columns: cols, rows: slice, page: p, page_size: 1000, total: 2000, shown: 2000 },
      }),
    });
  });

  await page.setViewportSize({ width: 900, height: 800 });
  await page.goto("/lab/perf?renderer=table-live");
  await expect(page.locator(".chart-card")).toHaveAttribute("data-drawn", "true");
  await page.evaluate(() =>
    Promise.all(['400 14px "Public Sans"', '600 12.5px "Public Sans"'].map((f) => document.fonts.load(f))),
  );
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

  const clippedNumbers = () =>
    page.evaluate(() =>
      [...document.querySelectorAll("tbody tr.tbl__row td[data-type='integer'], tbody tr.tbl__row td[data-type='number']")]
        .filter((td) => td.scrollWidth > td.clientWidth)
        .map((td) => ({ text: td.textContent?.trim(), cw: td.clientWidth, sw: td.scrollWidth })),
    );

  // Initial page 0
  expect(await clippedNumbers()).toEqual([]);

  // Row 61: 2,500,000,000 and -12,345,678.901235 (title holds full -12345678.9012345)
  await page.evaluate(() => {
    document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop = 61 * 32;
  });
  await expect(page.locator("tbody")).toContainText("2,500,000,000");
  await expect(page.locator("tbody")).toContainText("-12,345,678.901235");
  expect(await clippedNumbers()).toEqual([]);
  const negTitle = await page.locator("tbody td", { hasText: "-12,345,678.901235" }).getAttribute("title");
  expect(negTitle).toBe("-12345678.9012345");

  // Scroll to bottom of page 0 -> loads page 1, then jump to row 1,500 (38-digit int + negative decimal + year flip)
  await page.evaluate(() => {
    const s = document.querySelector<HTMLElement>(".tbl__scroll")!;
    s.scrollTop = s.scrollHeight;
  });
  await page.waitForFunction(() => document.querySelector<HTMLElement>(".tbl__scroll")!.scrollHeight > 50_000);
  await page.evaluate(() => {
    document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop = 1500 * 32;
  });
  await expect(page.locator("tbody")).toContainText("99,999,999,999,999,999,999,999,999,999,999,999,999");
  await expect(page.locator("tbody")).toContainText("-98,765,432,109.123457");
  await expect(page.locator("tbody")).toContainText("2,500,000");
  expect(await clippedNumbers()).toEqual([]);

  // Sort descending on column `n` -> 38-digit int and 2,500,000,000 at top, zero clipping
  const btnN = page.locator("thead th button").first();
  await btnN.click();
  await expect(page.locator("thead th").first()).toHaveAttribute("aria-sort", "ascending");
  await btnN.click();
  await expect(page.locator("thead th").first()).toHaveAttribute("aria-sort", "descending");
  await expect(page.locator("tbody")).toContainText("99,999,999,999,999,999,999,999,999,999,999,999,999");
  await expect(page.locator("tbody")).toContainText("2,500,000,000");
  expect(await clippedNumbers()).toEqual([]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test("table I1 & I2: deep scroll restores after real browser eviction clamping, and cancelled page fetch resumes on return", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  let delayPage1 = 0;
  await page.route("**/charts/demo/full/c_live*", async (route) => {
    const u = new URL(route.request().url());
    const p = Number(u.searchParams.get("page") ?? 0);
    if (p === 1 && delayPage1 > 0) await new Promise((r) => setTimeout(r, delayPage1));
    const rows = Array.from({ length: 1000 }, (_, i) => [p * 1000 + i]);
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        version: 1,
        chart_id: "c_live",
        kind: "table",
        dataset: "demo",
        cutoff: null,
        title: "Deep scroll",
        notes: [],
        downsampled: null,
        spec: { kind: "table", title: "Deep scroll", handle: "r_i1", columns: null },
        data: { columns: [{ name: "n", type: "integer", unit: null }], rows, page: p, page_size: 1000, total: 5000, shown: 5000 },
      }),
    });
  });

  await page.setViewportSize({ width: 900, height: 800 });
  await page.goto("/lab/perf?renderer=table-live&tall=1");
  await expect(page.locator(".chart-card")).toHaveAttribute("data-drawn", "true");

  // Load pages 1, 2, 3 and scroll deep to row ~2,990 (scrollTop = 95,610).
  for (const targetH of [60_000, 90_000, 120_000]) {
    await page.evaluate(() => {
      const s = document.querySelector<HTMLElement>(".tbl__scroll")!;
      s.scrollTop = s.scrollHeight;
    });
    await page.waitForFunction((h) => document.querySelector<HTMLElement>(".tbl__scroll")!.scrollHeight > h, targetH);
  }
  await page.evaluate(() => {
    document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop = 95_610;
  });
  await page.waitForTimeout(150);

  // Scroll card far off screen -> evicts extra pages; real Chromium clamps scrollTop to ~31,600.
  await page.evaluate(() => window.scrollTo(0, 6000));
  await page.waitForFunction(() => document.querySelector<HTMLElement>(".tbl__scroll")!.scrollHeight < 40_000);
  const clampedTop = await page.evaluate(() => Math.round(document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop));
  expect(clampedTop).toBeLessThan(35_000);

  // Return to top -> pages 1..3 reload sequentially and scrollTop restores to 95,610 (row ~2,990)!
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForFunction(() => Math.round(document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop) >= 95_000, null, { timeout: 10_000 });
  const restored = await page.evaluate(() => ({
    scrollTop: Math.round(document.querySelector<HTMLElement>(".tbl__scroll")!.scrollTop),
    scrollHeight: document.querySelector<HTMLElement>(".tbl__scroll")!.scrollHeight,
  }));
  expect(restored.scrollTop).toBe(95_610);
  expect(restored.scrollHeight).toBeGreaterThan(120_000);

  // I2: cancel an in-flight page 1 fetch by evicting while user sits at end of page 0; return resumes automatically.
  delayPage1 = 500;
  await page.goto("/lab/perf?renderer=table-live&tall=1");
  await expect(page.locator(".chart-card")).toHaveAttribute("data-drawn", "true");
  await page.evaluate(() => {
    const s = document.querySelector<HTMLElement>(".tbl__scroll")!;
    s.scrollTop = s.scrollHeight;
  });
  await page.waitForTimeout(100);
  await page.evaluate(() => window.scrollTo(0, 6000));
  await page.waitForTimeout(700); // cancelled page 1 response arrives while off screen
  delayPage1 = 0;
  await page.evaluate(() => window.scrollTo(0, 0));
  // Without any new scroll inside .tbl__scroll, page 1 loads automatically!
  await page.waitForFunction(() => document.querySelector<HTMLElement>(".tbl__scroll")!.scrollHeight > 60_000, null, { timeout: 10_000 });
  expect(errors).toEqual([]);
});

test("gallery: card with controls matches its goldens in both themes, with no console errors", async ({ page }) => {
  const errors: string[] = [];
  await openGallery(page, errors);
  for (const t of THEMES) {
    const frame = page.locator(`section[data-theme=${t}] .lab-charts__frame[data-kind=controls]`);
    await frame.scrollIntoViewIfNeeded();
    const card = frame.locator(".chart-card");
    await expect(card).toHaveAttribute("data-drawn", "true");
    await expect(card).not.toHaveAttribute("data-frozen");
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await expect(frame).toHaveScreenshot(`controls-${t}.png`);
  }
  expect(errors).toEqual([]);
});

test("controls (Task 9): menus never clip in last card at 360 px, zero layout shift on load, type switch to table and back, and real PNG export (light, night, wide custom, frozen)", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  const lineFixture = JSON.parse(readFileSync(join(FIXTURES, "line.json"), "utf8"));
  const barFixture = JSON.parse(readFileSync(join(FIXTURES, "bar.json"), "utf8"));
  const tableFixture = JSON.parse(readFileSync(join(FIXTURES, "table.json"), "utf8"));
  const customFixture = JSON.parse(readFileSync(join(FIXTURES, "custom.json"), "utf8"));

  // Make a 720 px wide custom chart so it overflows a 360 px card and tests whole-chart PNG export.
  const wideCustomPayload = JSON.parse(JSON.stringify(customFixture));
  wideCustomPayload.chart_id = "c_9999999999";
  wideCustomPayload.title = "Wide custom export";
  wideCustomPayload.data.views.light.width = 720;
  wideCustomPayload.data.views.night.width = 720;

  const payloads: Record<string, unknown> = {
    c_1a2b3c4d5e: { ...lineFixture, chart_id: "c_1a2b3c4d5e", title: "Average fare by hour", switch: ["area", "bar", "table"] },
    c_2b3c4d5e6f: { ...barFixture, chart_id: "c_2b3c4d5e6f", title: "Average fare by hour (bars)", switch: ["line", "area", "hbar", "table"] },
    c_3c4d5e6f7a: { ...tableFixture, chart_id: "c_3c4d5e6f7a", title: "Average fare by hour (table)", switch: [] },
    c_9999999999: wideCustomPayload,
  };

  await page.route("**/charts/demo/full/**", async (route) => {
    const req = route.request();
    const u = new URL(req.url());
    if (req.method() === "POST" && u.pathname.endsWith("/switch")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ chart_id: "c_3c4d5e6f7a" }),
      });
      return;
    }
    const id = u.pathname.split("/").pop()!;
    const body = payloads[id];
    if (!body) {
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ error: "not found", hint: "" }) });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });

  // 1. At 360 px with delayed Store read: zero layout shift when versions arrive, menus stay inside viewport in last card, no sideways scroll.
  await page.setViewportSize({ width: 360, height: 640 });
  await page.goto("/lab/perf?renderer=controls-live&storeDelay=300");
  const lastCard = page.locator(".chart-card").last();
  await expect(lastCard).toHaveAttribute("data-drawn", "true");
  const topBeforeVersions = await lastCard.locator(".chart-card__plot").evaluate((el) => Math.round(el.getBoundingClientRect().top));
  await expect(lastCard.locator('[data-part="version-trigger"]')).toBeVisible({ timeout: 5000 });
  const topAfterVersions = await lastCard.locator(".chart-card__plot").evaluate((el) => Math.round(el.getBoundingClientRect().top));
  expect(topAfterVersions).toBe(topBeforeVersions);

  // Earlier answer keeps v1 static tag without mutating buttons.
  const firstCard = page.locator(".chart-card").first();
  await expect(firstCard.locator('[data-part="version-tag"]')).toHaveText("v1");
  await expect(firstCard.locator('[data-part="version-trigger"]')).toHaveCount(0);

  // Scroll last card to bottom edge of viewport and open both menus; check viewport containment & Escape focus return.
  await lastCard.scrollIntoViewIfNeeded();
  for (const triggerSel of ['[data-part="version-trigger"]', '[data-part="type-trigger"]']) {
    const btn = lastCard.locator(triggerSel);
    await btn.click();
    const menu = page.locator('[role="menu"]');
    await expect(menu).toBeVisible();
    const box = await menu.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(0);
    expect(box!.y).toBeGreaterThanOrEqual(0);
    expect(box!.x + box!.width).toBeLessThanOrEqual(360);
    expect(box!.y + box!.height).toBeLessThanOrEqual(640);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("Escape");
    await expect(menu).toHaveCount(0);
    const focused = await btn.evaluate((el) => document.activeElement === el);
    expect(focused).toBe(true);
  }

  // 2. Real PNG download on built-in chart (light): check filename, 2x dimensions, paper color, non-blank bands.
  const inspectDownload = async (trigger: () => Promise<void>) => {
    const [dl] = await Promise.all([page.waitForEvent("download"), trigger()]);
    const filename = dl.suggestedFilename();
    const filePath = await dl.path();
    const buf = readFileSync(filePath!);
    const b64 = buf.toString("base64");
    const info = await page.evaluate(async (data) => {
      const img = new Image();
      await new Promise<void>((res, rej) => {
        img.onload = () => res();
        img.onerror = () => rej(new Error("img decode failed"));
        img.src = `data:image/png;base64,${data}`;
      });
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const px = (x: number, y: number) => [...ctx.getImageData(x, y, 1, 1).data];
      const hasInkInBand = (y0: number, y1: number) => {
        const bg = px(2, 2);
        const d = ctx.getImageData(0, y0, c.width, Math.max(1, y1 - y0)).data;
        let diff = 0;
        for (let i = 0; i < d.length; i += 4) {
          if (Math.abs(d[i]! - bg[0]!) + Math.abs(d[i + 1]! - bg[1]!) + Math.abs(d[i + 2]! - bg[2]!) > 20) diff++;
        }
        return diff;
      };
      return {
        width: img.naturalWidth,
        height: img.naturalHeight,
        bg: px(2, 2),
        titleInk: hasInkInBand(0, Math.min(90, c.height)),
        plotInk: hasInkInBand(Math.min(90, c.height), Math.max(91, c.height - 40)),
      };
    }, b64);
    return { filename, ...info };
  };

  await page.setViewportSize({ width: 900, height: 800 });
  const lightPng = await inspectDownload(() => lastCard.locator('[data-part="download-png"]').click());
  expect(lightPng.filename).toBe("Average-fare-by-hour-bars.png");
  expect(lightPng.width).toBeGreaterThanOrEqual(800);
  expect(lightPng.width).toBeLessThanOrEqual(8000);
  expect(lightPng.width * lightPng.height).toBeLessThanOrEqual(32_000_000);
  // Survey paper #f7f6f1 = (247, 246, 241)
  expect(lightPng.bg.slice(0, 3)).toEqual([247, 246, 241]);
  expect(lightPng.titleInk).toBeGreaterThan(50);
  expect(lightPng.plotInk).toBeGreaterThan(200);

  // 3. Switch to Table and back via Undo; verify CSV link carries sort and is NOT shown twice.
  await lastCard.locator('[data-part="type-trigger"]').click();
  await page.locator('[role="menuitem"]', { hasText: "Table" }).click();
  await expect(lastCard).toHaveAttribute("data-kind", "table");
  await expect(lastCard.locator('[data-part="download-png"]')).toHaveCount(0);
  await expect(lastCard.locator('a[download]')).toHaveCount(1);
  await lastCard.locator("thead th button").first().click();
  await expect(lastCard.locator('[data-part="download-csv"]')).toHaveAttribute("href", /\?sort=year&desc=false/);
  await lastCard.locator('[data-part="undo"]').click();
  await expect(lastCard).toHaveAttribute("data-kind", "bar");

  // 4. Night theme + wider-than-card Custom chart (720 px plot in 360 px viewport) exports whole at 2x (>= 1440 px) in night colors.
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/lab/perf?renderer=controls-live&theme=night&wideCustom=1");
  const wideCard = page.locator(".chart-card").last();
  await expect(wideCard).toHaveAttribute("data-drawn", "true");
  const widePng = await inspectDownload(() => wideCard.locator('[data-part="download-png"]').click());
  expect(widePng.filename).toBe("Wide-custom-export.png");
  expect(widePng.width).toBeGreaterThanOrEqual(1440);
  expect(widePng.bg.slice(0, 3)).toEqual([16, 21, 28]); // #10151c night ground
  expect(widePng.titleInk).toBeGreaterThan(50);
  expect(widePng.plotInk).toBeGreaterThan(200);

  // 5. Frozen card thaws, draws, exports PNG, and freezes again.
  await page.setViewportSize({ width: 900, height: 800 });
  await page.goto("/lab/perf?renderer=controls-live&tall=1");
  const topCard = page.locator(".chart-card").first();
  await expect(topCard).toHaveAttribute("data-drawn", "true");
  await page.evaluate(() => window.scrollTo(0, 5000));
  await expect(topCard).toHaveAttribute("data-frozen", "");
  const frozenPng = await inspectDownload(() =>
    topCard.locator('[data-part="download-png"]').evaluate((el) => (el as HTMLButtonElement).click()),
  );
  expect(frozenPng.filename).toBe("Average-fare-by-hour.png");
  expect(frozenPng.bg.slice(0, 3)).toEqual([247, 246, 241]);
  expect(frozenPng.plotInk).toBeGreaterThan(200);
  await expect(topCard).toHaveAttribute("data-frozen", "");

  expect(errors).toEqual([]);
});

test("controls (Task 9 Fix 1): keyboard focus on Tab/Shift+Tab, Undo->v1, type switch error & Table switch, plus failed Store read retry (Chromium 360 and 1280)", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().includes("status of 400")) errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));

  const lineFixture = JSON.parse(readFileSync(join(FIXTURES, "line.json"), "utf8"));
  const barFixture = JSON.parse(readFileSync(join(FIXTURES, "bar.json"), "utf8"));
  const tableFixture = JSON.parse(readFileSync(join(FIXTURES, "table.json"), "utf8"));

  let failSwitch = true;
  await page.route("**/charts/demo/full/**", async (route) => {
    const req = route.request();
    const u = new URL(req.url());
    if (req.method() === "POST" && u.pathname.endsWith("/switch")) {
      if (failSwitch) {
        await route.fulfill({
          status: 400,
          contentType: "application/json",
          body: JSON.stringify({ error: "cannot switch", hint: "available: line, table" }),
        });
      } else {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ chart_id: "c_3c4d5e6f7a" }),
        });
      }
      return;
    }
    const id = u.pathname.split("/").pop()!;
    const body =
      id === "c_1a2b3c4d5e"
        ? { ...lineFixture, chart_id: id, title: "Line v1", switch: ["bar", "table"] }
        : id === "c_3c4d5e6f7a"
          ? { ...tableFixture, chart_id: id, title: "Table v3", switch: [] }
          : { ...barFixture, chart_id: id, title: "Bar v2", switch: ["line", "table"] };
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });

  const activePart = () =>
    page.evaluate(() => {
      const a = document.activeElement as HTMLElement | null;
      if (!a || a === document.body) return "BODY";
      return a.dataset.part || a.className || a.tagName;
    });

  for (const vw of [360, 1280]) {
    failSwitch = true;
    await page.setViewportSize({ width: vw, height: 640 });
    await page.goto("/lab/perf?renderer=controls-live");
    const card = page.locator(".chart-card").last();
    await expect(card.locator('[data-part="version-trigger"]')).toBeVisible();

    // Case 1a: Tab from open version menu moves naturally to Undo (NOT "trace").
    const verBtn = card.locator('[data-part="version-trigger"]');
    await verBtn.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator('[role="menu"]')).toBeVisible();
    await page.keyboard.press("Tab");
    await expect(page.locator('[role="menu"]')).toHaveCount(0);
    expect(await activePart()).toBe("undo");

    // Case 1b: Shift+Tab from open version menu moves backwards from trigger (NOT "Wrong" at end of page).
    await verBtn.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator('[role="menu"]')).toBeVisible();
    await page.keyboard.press("Shift+Tab");
    await expect(page.locator('[role="menu"]')).toHaveCount(0);
    const prevText = await page.evaluate(() => document.activeElement?.textContent?.trim() ?? "");
    expect(prevText).not.toBe("Wrong");
    expect(await activePart()).not.toBe("BODY");

    // Case 2: Undo reaching v1 disables Undo and hands focus to version-trigger (NEVER BODY).
    await card.locator('[data-part="undo"]').focus();
    await page.keyboard.press("Enter");
    await expect(verBtn).toContainText("v1");
    await expect(card.locator('[data-part="undo"]')).toBeDisabled();
    expect(await activePart()).toBe("version-trigger");
    await expect(card).toHaveAttribute("data-kind", "line");

    // Case 3a: Type switch error returns focus to type-trigger (NEVER BODY).
    const typeBtn = card.locator('[data-part="type-trigger"]');
    await typeBtn.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator('[role="menu"]')).toBeVisible();
    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    await expect(card.locator('[data-part="actions-error"]')).toContainText("available: line, table");
    expect(await activePart()).toBe("type-trigger");

    // Case 3b: Type switch success to Table (which removes type-trigger) moves focus to version-trigger (NEVER BODY).
    failSwitch = false;
    await typeBtn.focus();
    await page.keyboard.press("Enter");
    await expect(page.locator('[role="menu"]')).toBeVisible();
    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    await expect(card).toHaveAttribute("data-kind", "table");
    expect(await activePart()).toBe("version-trigger");
  }

  // C4: failed initial Store read shows "Couldn't load the versions" + Try again, disables Type, keeps PNG, and retry recovers.
  await page.setViewportSize({ width: 900, height: 640 });
  await page.goto("/lab/perf?renderer=controls-live&storeFailOnce=1");
  const lastCard = page.locator(".chart-card").last();
  await expect(lastCard.locator('[data-part="versions-load-error"]')).toContainText("Couldn't load the versions");
  await expect(lastCard.locator('[data-part="type-trigger"]')).toBeDisabled();
  await expect(lastCard.locator('[data-part="download-png"]')).toBeEnabled();
  await lastCard.locator('[data-part="retry-versions"]').focus();
  await page.keyboard.press("Enter");
  await expect(lastCard.locator('[data-part="version-trigger"]')).toBeVisible();
  await expect(lastCard.locator('[data-part="versions-load-error"]')).toHaveCount(0);
  await expect(lastCard.locator('[data-part="type-trigger"]')).toBeEnabled();
  // The retry button is gone: the keyboard user lands on a control, not on BODY.
  await expect(lastCard.locator('[data-part="type-trigger"]')).toBeFocused();

  expect(errors).toEqual([]);
});
