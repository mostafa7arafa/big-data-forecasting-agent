// @vitest-environment happy-dom
// chartPng (V1 Task 9): PNG filename slug, scale/pixel-cap clamping, font wait,
// composed picture (title, legend, plot, notes, cutoff, source handle, theme, scale),
// custom charts via toPng, wider-than-card charts, and zero external requests.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  MAX_PNG_PIXELS,
  MAX_PNG_SIDE,
  clampExportScale,
  composePng,
  pngFilename,
} from "../../app/lib/chartPng";

type DrawCall = { fn: string; args: unknown[] };

function mockCanvas2d() {
  const calls: DrawCall[] = [];
  const created: HTMLCanvasElement[] = [];
  const origCreate = document.createElement.bind(document);
  vi.spyOn(document, "createElement").mockImplementation(((tag: string, opts?: ElementCreationOptions) => {
    const el = origCreate(tag, opts);
    if (tag.toLowerCase() === "canvas") {
      const c = el as HTMLCanvasElement;
      created.push(c);
      const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        font: "",
        textAlign: "left",
        textBaseline: "alphabetic",
        globalAlpha: 1,
        save: vi.fn(() => calls.push({ fn: "save", args: [] })),
        restore: vi.fn(() => calls.push({ fn: "restore", args: [] })),
        scale: vi.fn((x: number, y: number) => calls.push({ fn: "scale", args: [x, y] })),
        fillRect: vi.fn((...a: unknown[]) => calls.push({ fn: "fillRect", args: [ctx.fillStyle, ...a] })),
        strokeRect: vi.fn((...a: unknown[]) => calls.push({ fn: "strokeRect", args: a })),
        beginPath: vi.fn(),
        moveTo: vi.fn((...a: unknown[]) => calls.push({ fn: "moveTo", args: a })),
        lineTo: vi.fn((...a: unknown[]) => calls.push({ fn: "lineTo", args: a })),
        arc: vi.fn((...a: unknown[]) => calls.push({ fn: "arc", args: a })),
        fill: vi.fn(),
        stroke: vi.fn(() => calls.push({ fn: "stroke", args: [ctx.strokeStyle] })),
        setLineDash: vi.fn((d: number[]) => calls.push({ fn: "setLineDash", args: [d] })),
        fillText: vi.fn((text: string, x: number, y: number) =>
          calls.push({ fn: "fillText", args: [text, x, y, ctx.fillStyle, ctx.font] }),
        ),
        measureText: vi.fn((text: string) => ({ width: text.length * 7 })),
        drawImage: vi.fn((...a: unknown[]) => calls.push({ fn: "drawImage", args: a })),
        createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
      };
      (c as unknown as Record<string, unknown>).getContext = vi.fn(() => ctx);
      c.toBlob = vi.fn((cb: BlobCallback, type?: string) => {
        cb(new Blob(["PNGDATA"], { type: type ?? "image/png" }));
      });
    }
    return el;
  }) as typeof document.createElement);
  return { calls, created };
}

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.reject(new Error("composePng must never make network requests"))),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

describe("pngFilename", () => {
  it("turns title into letters, digits and dashes, max 80 chars, and 'chart' when empty", () => {
    expect(pngFilename("Average fare by hour (2025)!")).toBe("Average-fare-by-hour-2025.png");
    expect(pngFilename("   !!! ///   ")).toBe("chart.png");
    expect(pngFilename("")).toBe("chart.png");
    expect(pngFilename(null)).toBe("chart.png");
    const long = "a".repeat(120);
    const out = pngFilename(long);
    expect(out.endsWith(".png")).toBe(true);
    expect(out.slice(0, -4).length).toBeLessThanOrEqual(80);
    expect(out.slice(0, -4)).toMatch(/^[A-Za-z0-9-]+$/);
  });
});

describe("clampExportScale", () => {
  it("never exceeds 8,000 px on a side or 32,000,000 total pixels by lowering scale", () => {
    expect(clampExportScale(600, 320, 2)).toBe(2);

    const wideScale = clampExportScale(5000, 400, 2);
    expect(wideScale).toBeLessThan(2);
    expect(5000 * wideScale).toBeLessThanOrEqual(MAX_PNG_SIDE + 1e-6);

    const tallScale = clampExportScale(400, 6000, 2);
    expect(tallScale).toBeLessThan(2);
    expect(6000 * tallScale).toBeLessThanOrEqual(MAX_PNG_SIDE + 1e-6);

    const hugeScale = clampExportScale(4000, 4000, 2);
    expect(hugeScale).toBeLessThan(2);
    expect(4000 * hugeScale).toBeLessThanOrEqual(MAX_PNG_SIDE + 1e-6);
    expect(4000 * hugeScale * 4000 * hugeScale).toBeLessThanOrEqual(MAX_PNG_PIXELS + 1);
  });
});

describe("composePng", () => {
  it("waits for Public Sans, composes title, legend, plot canvas, notes/cutoff and source handle at 2x in the active theme", async () => {
    const { calls, created } = mockCanvas2d();
    const loadFont = vi.fn(async () => []);
    Object.defineProperty(document, "fonts", {
      configurable: true,
      value: { load: loadFont, ready: Promise.resolve() },
    });

    const card = document.createElement("div");
    card.dataset.theme = "night";
    card.innerHTML = `
      <div class="chart-card__plot">
        <div class="renderer" data-renderer="line">
          <div class="renderer__plot"><canvas width="1120" height="400"></canvas></div>
          <div class="renderer__legend">
            <span class="legend-key"><svg><line stroke="#74a9de" stroke-width="1.5" /></svg><span>Series A</span></span>
          </div>
        </div>
      </div>
      <footer class="chart-frame__foot">
        <p>downsampled from 1M points</p>
      </footer>
    `;
    document.body.appendChild(card);

    const plotBox = card.querySelector<HTMLElement>(".chart-card__plot")!;
    vi.spyOn(plotBox, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 560, bottom: 220, width: 560, height: 220, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    const plotCanvas = card.querySelector<HTMLCanvasElement>("canvas")!;
    vi.spyOn(plotCanvas, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 560, bottom: 200, width: 560, height: 200, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    const blob = await composePng(card, {
      title: "Trips by day",
      legend: [{ label: "Series A", color: "#74a9de", form: "line" }],
      source: "r_abc1234567",
      notes: ["downsampled from 1M points", "data through 2026-06-30"],
      theme: "night",
      scale: 2,
    });

    expect(blob.type).toBe("image/png");
    expect(loadFont).toHaveBeenCalled();
    expect(loadFont.mock.calls.some((c) => String(c[0]).includes("Public Sans"))).toBe(true);

    // Canvas is rendered at 2x scale on night background (#10151c).
    const outCanvas = created[created.length - 1]!;
    expect(outCanvas.width).toBeGreaterThanOrEqual(1120);
    expect(outCanvas.width).toBeLessThanOrEqual(MAX_PNG_SIDE);
    expect(calls.some((c) => c.fn === "fillRect" && c.args[0] === "#10151c")).toBe(true);
    expect(calls.some((c) => c.fn === "drawImage" && c.args[0] === plotCanvas)).toBe(true);

    const texts = calls.filter((c) => c.fn === "fillText").map((c) => String(c.args[0]));
    expect(texts.some((t) => t.includes("Trips by day"))).toBe(true);
    expect(texts.some((t) => t.includes("r_abc1234567"))).toBe(true);
    expect(texts.some((t) => t.includes("Series A"))).toBe(true);
    expect(texts.some((t) => t.includes("downsampled from 1M points"))).toBe(true);
    expect(texts.some((t) => t.includes("data through 2026-06-30"))).toBe(true);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("uses customPng (toPng) for custom charts and exports wider-than-card plots whole without clipping", async () => {
    const { calls, created } = mockCanvas2d();
    const customPng = vi.fn(async (_s: number) => new Blob(["VEGA"], { type: "image/png" }));
    const fakeBitmap = { width: 2400, height: 800, close: vi.fn() };
    vi.stubGlobal("createImageBitmap", vi.fn(async () => fakeBitmap));

    const card = document.createElement("div");
    card.innerHTML = `<div class="chart-card__plot"><div class="custom" data-renderer="custom"></div></div>`;
    document.body.appendChild(card);

    const blob = await composePng(card, {
      title: "Wide custom chart",
      legend: [],
      source: "r_wide123456",
      theme: "light",
      scale: 2,
      customPng,
    });

    expect(blob.type).toBe("image/png");
    expect(customPng).toHaveBeenCalledWith(2);
    // 1200 logical width (2400 / 2) + padding -> canvas >= 2400 px wide (not clipped to card width).
    const outCanvas = created[created.length - 1]!;
    expect(outCanvas.width).toBeGreaterThanOrEqual(2400);
    expect(calls.some((c) => c.fn === "drawImage" && c.args[0] === fakeBitmap)).toBe(true);
  });

  it("caps output dimensions at 8,000 px per side and 32,000,000 pixels by lowering scale", async () => {
    const { created } = mockCanvas2d();
    const card = document.createElement("div");
    card.innerHTML = `<div class="chart-card__plot"><canvas width="4500" height="4500"></canvas></div>`;
    document.body.appendChild(card);
    const plotBox = card.querySelector<HTMLElement>(".chart-card__plot")!;
    Object.defineProperty(plotBox, "scrollWidth", { value: 4500 });
    vi.spyOn(plotBox, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 4500, bottom: 4500, width: 4500, height: 4500, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    const plotCanvas = card.querySelector<HTMLCanvasElement>("canvas")!;
    vi.spyOn(plotCanvas, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 4500, bottom: 4500, width: 4500, height: 4500, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    await composePng(card, {
      title: "Huge plot",
      legend: [],
      source: "r_huge123456",
      theme: "light",
      scale: 2,
    });

    const outCanvas = created[created.length - 1]!;
    expect(outCanvas.width).toBeLessThanOrEqual(MAX_PNG_SIDE);
    expect(outCanvas.height).toBeLessThanOrEqual(MAX_PNG_SIDE);
    expect(outCanvas.width * outCanvas.height).toBeLessThanOrEqual(MAX_PNG_PIXELS);
  });

  it("Fix 5 & m5, m6: adds 'data through' cutoff note, measures wider-than-card canvas, wraps long facet names & KPI labels breaking long words, grows PNG height, and draws KPI percentage bold", async () => {
    const { calls, created } = mockCanvas2d();

    // Case 1 (m5 + m6): cutoff note without opts.notes + canvas wider than plotBox.clientWidth.
    const wideCard = document.createElement("div");
    wideCard.innerHTML = `<div class="chart-card__plot"><canvas width="1800" height="400"></canvas></div>`;
    document.body.appendChild(wideCard);
    const pBox = wideCard.querySelector<HTMLElement>(".chart-card__plot")!;
    Object.defineProperty(pBox, "clientWidth", { value: 360 });
    Object.defineProperty(pBox, "scrollWidth", { value: 360 });
    vi.spyOn(pBox, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 360, bottom: 200, width: 360, height: 200, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    const wideCanvas = wideCard.querySelector<HTMLCanvasElement>("canvas")!;
    vi.spyOn(wideCanvas, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 900, bottom: 200, width: 900, height: 200, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);

    await composePng(wideCard, {
      title: "Cutoff chart",
      source: "r_cut1234567",
      cutoff: "2026-06-30",
      theme: "light",
      scale: 2,
    });
    const wideOut = created[created.length - 1]!;
    expect(wideOut.width).toBeGreaterThanOrEqual(1800);
    const cutTexts = calls.filter((c) => c.fn === "fillText").map((c) => String(c.args[0]));
    expect(cutTexts.some((t) => t.includes("data through 2026-06-30"))).toBe(true);

    // Case 2 (Important 5 + Minor): KPI with long label + one unbroken very long word + bold pct.
    calls.length = 0;
    const kpiCard = document.createElement("div");
    kpiCard.innerHTML = `
      <div class="chart-card__plot">
        <div class="kpi" data-renderer="kpi">
          <div class="kpi__figure">
            <span class="kpi__value">3.93M</span>
            <span class="kpi__label">SuperLongUnbrokenIdentifierSegmentForRevenueMetric and extra words that wrap onto multiple lines</span>
          </div>
          <p class="kpi__change"><span class="kpi__pct">+12.4%</span><span> vs 3.50M</span></p>
        </div>
      </div>
    `;
    document.body.appendChild(kpiCard);
    const kBox = kpiCard.querySelector<HTMLElement>(".chart-card__plot")!;
    vi.spyOn(kBox, "getBoundingClientRect").mockReturnValue({
      left: 0, top: 0, right: 240, bottom: 90, width: 240, height: 90, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    const kVal = kpiCard.querySelector<HTMLElement>(".kpi__value")!;
    const kLab = kpiCard.querySelector<HTMLElement>(".kpi__label")!;
    const kChg = kpiCard.querySelector<HTMLElement>(".kpi__change")!;
    vi.spyOn(kVal, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, right: 120, bottom: 36, width: 120, height: 36, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(kLab, "getBoundingClientRect").mockReturnValue({ left: 0, top: 38, right: 200, bottom: 56, width: 200, height: 18, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(kChg, "getBoundingClientRect").mockReturnValue({ left: 0, top: 62, right: 160, bottom: 80, width: 160, height: 18, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);

    await composePng(kpiCard, {
      title: "KPI wrap",
      source: "r_kpi1234567",
      theme: "light",
      scale: 2,
    });
    const kpiOut = created[created.length - 1]!;
    const kpiTexts = calls.filter((c) => c.fn === "fillText");
    // Unbroken long word was split across multiple lines (each line <= 200/7 ≈ 28 chars).
    const labelLines = kpiTexts.filter((c) => String(c.args[0]).includes("SuperLong") || String(c.args[0]).includes("extra words"));
    expect(labelLines.length).toBeGreaterThanOrEqual(2);
    for (const l of labelLines) {
      expect(String(l.args[0]).length * 7).toBeLessThanOrEqual(200);
    }
    // Picture grew taller than the unexpanded 90 px plot + chrome (~180 px logical -> 360 px at 2x),
    // and kpi__change shifted down below the wrapped label lines (no overlap!).
    expect(kpiOut.height).toBeGreaterThan(360);
    const pctCall = kpiTexts.find((c) => String(c.args[0]) === "+12.4%");
    expect(pctCall).toBeDefined();
    const lastLabelY = Math.max(...labelLines.map((l) => Number(l.args[2])));
    expect(Number(pctCall!.args[2])).toBeGreaterThan(lastLabelY);
    expect(String(pctCall!.args[4])).toMatch(/^600\b/);
    expect(pctCall!.args[3]).toBe("#1d1d1b");
    const vsCall = kpiTexts.find((c) => String(c.args[0]).includes("vs 3.50M"));
    expect(vsCall).toBeDefined();
    expect(String(vsCall!.args[4])).toMatch(/^400\b/);
    expect(vsCall!.args[3]).toBe("#55544f");

    // Case 3 (Important 5): SmallMultiples long facet name wraps within facet width and never overprints next facet.
    calls.length = 0;
    const smCard = document.createElement("div");
    smCard.innerHTML = `
      <div class="chart-card__plot">
        <div class="multiples" data-renderer="small_multiples">
          <div class="multiples__grid">
            <section class="multiples__facet">
              <h4 class="multiples__name">Northern Corridor Express Terminal VeryLongUnbrokenFacetHeaderName</h4>
              <canvas width="400" height="240"></canvas>
            </section>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(smCard);
    const smBox = smCard.querySelector<HTMLElement>(".chart-card__plot")!;
    vi.spyOn(smBox, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, right: 420, bottom: 160, width: 420, height: 160, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    const facetEl = smCard.querySelector<HTMLElement>(".multiples__facet")!;
    vi.spyOn(facetEl, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, right: 180, bottom: 150, width: 180, height: 150, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    const nameEl = smCard.querySelector<HTMLElement>(".multiples__name")!;
    vi.spyOn(nameEl, "getBoundingClientRect").mockReturnValue({ left: 0, top: 6, right: 180, bottom: 24, width: 180, height: 18, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    const facetCanvas = smCard.querySelector<HTMLCanvasElement>("canvas")!;
    vi.spyOn(facetCanvas, "getBoundingClientRect").mockReturnValue({ left: 0, top: 26, right: 180, bottom: 146, width: 180, height: 120, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);

    await composePng(smCard, { title: "Facets", source: "r_sm1234567", theme: "light", scale: 2 });
    const facetTextCalls = calls.filter(
      (c) => c.fn === "fillText" && String(c.args[0]) !== "Facets" && String(c.args[0]) !== "r_sm1234567",
    );
    expect(facetTextCalls.length).toBeGreaterThanOrEqual(3);
    expect(facetTextCalls.map((c) => String(c.args[0])).join("")).toContain("VeryLongUnbrokenFacetHeaderName");
    for (const c of facetTextCalls) {
      expect(String(c.args[0]).length * 7).toBeLessThanOrEqual(180);
    }
  });
});
