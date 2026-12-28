// @vitest-environment happy-dom
// ChartCard (Plan W2 Task 5): its own loading, empty, error and downsampled states,
// so one failing chart never takes the rest of an answer with it (Review Focus 1),
// and renderers redraw with the new tokens when the theme changes (Review Focus 5).
import { readFileSync } from "node:fs";
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h } from "vue";
import { WEB, fixture } from "./helpers/fixtures";
import { FakeUPlot, instances } from "./helpers/fakeUplot";

vi.mock("uplot", () => ({ default: FakeUPlot }));

import ChartCard from "../../app/components/charts/ChartCard.vue";
// The instance ChartCard subscribes to (a test below resets modules for its own copy).
import { useTheme as cardTheme } from "../../app/composables/useTheme";
import Line from "../../app/components/charts/renderers/Line.vue";
import { widthBucket, MAX_WIDTH, MIN_WIDTH, DEFAULT_WIDTH } from "../../app/lib/chartWidth";

class MemoryStorage {
  #m = new Map<string, string>();
  getItem(k: string) { return this.#m.get(k) ?? null; }
  setItem(k: string, v: string) { this.#m.set(k, String(v)); }
  removeItem(k: string) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

beforeEach(() => {
  instances.length = 0;
  vi.stubGlobal("localStorage", new MemoryStorage());
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false, media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.head.innerHTML = "";
});

const jsonResponse = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("ChartCard states", () => {
  it("a 404 from the server shows the error state with the error and the hint", async () => {
    const fetch = vi.fn(async () => jsonResponse(404, { error: "unknown segment 2031-01-01", hint: "use one of: full, 2026-06-30" }));
    vi.stubGlobal("fetch", fetch);
    const w = mount(ChartCard, {
      props: { dataset: "demo", segment: "2031-01-01", chartId: "c_0123456789", apiUrl: "http://api.test" },
    });
    await flushPromises();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(String((fetch.mock.calls[0] as unknown[])[0])).toMatch(/\/charts\/demo\/2031-01-01\/c_0123456789\?width=\d+/);
    expect(w.attributes("data-state")).toBe("error");
    expect(w.text()).toContain("unknown segment 2031-01-01");
    expect(w.text()).toContain("use one of: full, 2026-06-30");
  });

  it("a version 2 payload shows the error state while its sibling still renders", async () => {
    const p = fixture("line");
    p.version = 2;
    const Answer = defineComponent({
      setup: () => () =>
        h("article", [h("p", { class: "narrative" }, "Expect about 3.93M trips."), h(ChartCard, { payload: p }), h("p", { class: "after" }, "Scorecard follows.")]),
    });
    const w = mount(Answer);
    await flushPromises();
    const card = w.find("[data-state]");
    expect(card.attributes("data-state")).toBe("error");
    expect(card.text()).toMatch(/version 2/);
    expect(w.find(".narrative").text()).toBe("Expect about 3.93M trips.");
    expect(w.find(".after").exists()).toBe(true);
  });

  it("a line payload with empty series shows the empty state", async () => {
    const p = fixture("line");
    p.data.series = [];
    const w = mount(ChartCard, { props: { payload: p } });
    await flushPromises();
    expect(w.attributes("data-state")).toBe("empty");
    expect(instances).toHaveLength(0);
  });

  it("a downsampled payload says how many points it came from", async () => {
    const p = fixture("line");
    p.downsampled = { from: 1_000_000, to: 1280 };
    const w = mount(ChartCard, { props: { payload: p } });
    await flushPromises();
    expect(w.attributes("data-state")).toBe("ready");
    expect(w.text()).toContain("downsampled from 1M points");
  });

  it("emits loaded(payload) once the payload is ready", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("forecast_fan") } });
    await flushPromises();
    const ev = w.emitted("loaded");
    expect(ev).toHaveLength(1);
    expect((ev![0]![0] as { kind: string }).kind).toBe("forecast_fan");
  });

  it("shows a skeleton while the fetch is pending", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    const w = mount(ChartCard, { props: { dataset: "demo", segment: "full", chartId: "c_1", kind: "forecast_fan", apiUrl: "http://api.test" } });
    await flushPromises();
    expect(w.attributes("data-state")).toBe("loading");
    expect(w.find("[data-part=skeleton]").attributes("data-kind")).toBe("forecast_fan");
  });
});

describe("zoom and pan", () => {
  it("asks for the from/to window at the same width, once per 150ms burst", async () => {
    vi.useFakeTimers();
    try {
      const fetch = vi.fn(async () => jsonResponse(200, fixture("line")));
      vi.stubGlobal("fetch", fetch);
      const w = mount(ChartCard, { props: { dataset: "demo", segment: "full", chartId: "c_1", apiUrl: "http://api.test" } });
      await flushPromises();
      expect(fetch).toHaveBeenCalledTimes(1);
      const first = new URL(String((fetch.mock.calls[0] as unknown[])[0]));
      const line = w.findComponent(Line);
      const day = 86_400;
      const t0 = Date.UTC(2024, 0, 2) / 1000;
      line.vm.$emit("range", { from: t0, to: t0 + day });
      line.vm.$emit("range", { from: t0, to: t0 + 2 * day });
      await vi.advanceTimersByTimeAsync(149);
      expect(fetch).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(1);
      await flushPromises();
      expect(fetch).toHaveBeenCalledTimes(2);
      const next = new URL(String((fetch.mock.calls[1] as unknown[])[0]));
      expect(next.searchParams.get("width")).toBe(first.searchParams.get("width"));
      expect(next.searchParams.get("from")).toBe("2024-01-02T00:00:00");
      expect(next.searchParams.get("to")).toBe("2024-01-04T00:00:00");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("widthBucket", () => {
  it("rounds up to 40px and clamps to the server's bounds", () => {
    expect(widthBucket(641)).toBe(680);
    expect(widthBucket(640)).toBe(640);
    expect(widthBucket(12)).toBe(MIN_WIDTH);
    expect(widthBucket(99_999)).toBe(MAX_WIDTH);
    expect(widthBucket(0)).toBe(DEFAULT_WIDTH);
  });
});

describe("theme redraw", () => {
  it("a mounted Line redraws with the night tokens when the theme toggles", async () => {
    // The real token sheet, so the night values come from tokens.css itself.
    const css = readFileSync(`${WEB}/app/assets/tokens.css`, "utf8");
    const style = document.createElement("style");
    style.textContent = css;
    document.head.appendChild(style);
    document.documentElement.dataset.theme = "light";

    vi.resetModules();
    const { useTheme } = await import("../../app/composables/useTheme");
    const LineFresh = (await import("../../app/components/charts/renderers/Line.vue")).default as typeof Line;
    const p = fixture("line");
    const w = mount(LineFresh, { props: { data: p.data }, attachTo: document.body });
    await flushPromises();
    const redraw = vi.spyOn(w.vm as unknown as { redraw: (t: Record<string, string>) => void }, "redraw");
    const before = instances.length;
    expect(before).toBeGreaterThan(0);
    expect(instances.at(-1)!.opts.series[1].stroke).toBe("#2f6fa8"); // light --cat-1

    useTheme().toggle();
    await flushPromises();

    expect(redraw).toHaveBeenCalledTimes(1);
    const tok = redraw.mock.calls[0]![0];
    expect(tok["--ink"]).toBe("#ece5d6");
    expect(tok["--paper"]).toBe("#10151c");
    // The chart on screen now carries night colours, and the light one is gone.
    const now = instances.at(-1)!;
    expect(now.opts.series[1].stroke).toBe("#74a9de"); // night --cat-1
    expect(instances[before - 1]!.destroyed).toBe(true);
    w.unmount();
    useTheme().toggle();
    expect(instances.length).toBe(instances.indexOf(now) + 1); // unsubscribed: no redraw after unmount
  });
});

describe("ChartCard reveal (Task 8)", () => {
  const revealBody = (x: string[]) => ({
    series: [{ series_id: "a", x, actual: [3_880_000, null], yhat: [3_930_000, 3_950_000], inside_80: [true, null], inside_95: [true, null] }],
  });

  function mountFan(revealable: boolean, reveal: unknown, status = 200) {
    const p = fixture("forecast_fan");
    const x = p.data.forecast.x.slice(0, 2);
    const fetch = vi.fn(async (url: string) =>
      String(url).includes("/reveal") ? jsonResponse(status, reveal ?? revealBody(x)) : jsonResponse(200, p),
    );
    vi.stubGlobal("fetch", fetch);
    const w = mount(ChartCard, {
      props: { dataset: "demo", segment: "2026-06-30", chartId: "c_fan", apiUrl: "http://api.test", revealable },
    });
    return { w, fetch };
  }

  it("offers 'Reveal what happened' only when revealable", async () => {
    const off = mountFan(false, null);
    await flushPromises();
    expect(off.w.find("[data-part=reveal]").exists()).toBe(false);
    const on = mountFan(true, null);
    await flushPromises();
    expect(on.w.find("[data-part=reveal] button").text()).toBe("Reveal what happened");
    expect(on.fetch.mock.calls.some((c) => String(c[0]).includes("/reveal"))).toBe(false);
  });

  it("revealing fetches the actuals, draws them as ink points and states the error under the chart", async () => {
    const { w, fetch } = mountFan(true, null);
    await flushPromises();
    await w.find("[data-part=reveal] button").trigger("click");
    await flushPromises();
    const calls = fetch.mock.calls.map((c) => c as unknown[]);
    const get = calls.find((c) => String(c[0]).includes("/reveal"))!;
    expect(String(get[0])).toBe("http://api.test/charts/demo/2026-06-30/c_fan/reveal");
    expect((get[1] as RequestInit | undefined)?.method ?? "GET").toBe("GET");
    // Nothing is ever posted back.
    expect(calls.every((c) => ((c[1] as RequestInit | undefined)?.method ?? "GET") === "GET")).toBe(true);
    expect(w.find("[data-part=reveal-statement]").text()).toBe(
      "actual 3.88M, forecast 3.93M, inside the 80% range; 1 of 1 month inside the 80% range, 1 not complete yet",
    );
    expect(w.text()).toContain("actual (revealed)");
  });

  it("small multiples of fans: one statement per facet, matched by series_id", async () => {
    const p = fixture("small_multiples");
    const facets = p.data.facets as { name: string; data: { series_id: string; forecast: { x: string[] } } }[];
    // Served in the reverse order, so a positional match would pair them wrongly.
    const series = [...facets].reverse().map((f, i) => ({
      series_id: f.data.series_id, x: f.data.forecast.x.slice(0, 1), actual: [1_000 * (i + 1)], yhat: [900],
      inside_80: [false], inside_95: [i === 0],
    }));
    vi.stubGlobal("fetch", vi.fn(async (url: string) =>
      String(url).includes("/reveal") ? jsonResponse(200, { series }) : jsonResponse(200, p),
    ));
    const w = mount(ChartCard, {
      props: { dataset: "demo", segment: "2026-06-30", chartId: "c_sm", apiUrl: "http://api.test", revealable: true },
    });
    await flushPromises();
    await w.find("[data-part=reveal] button").trigger("click");
    await flushPromises();
    const items = w.findAll("[data-part=reveal-statement] li").map((li) => li.text());
    expect(items).toHaveLength(facets.length);
    const last = series.length - 1;
    // facets[0] is series[last] (reversed): its actual is 1000 * series.length.
    expect(items[0]).toBe(`${facets[0]!.name} actual ${1_000 * series.length / 1000}K, forecast 900, ${last === 0 ? "inside the 95% range" : "outside the 95% range"}`);
    expect(items[facets.length - 1]).toBe(`${facets[facets.length - 1]!.name} actual 1K, forecast 900, inside the 95% range`);
  });

  it("a failed reveal shows its reason and leaves the chart drawn", async () => {
    const { w } = mountFan(true, { error: "this forecast predates reveal support", hint: "" }, 404);
    await flushPromises();
    await w.find("[data-part=reveal] button").trigger("click");
    await flushPromises();
    expect(w.find("[data-part=reveal]").text()).toContain("this forecast predates reveal support");
    expect(w.attributes("data-state")).toBe("ready");
  });
});

describe("forecast fan window (Task 10a)", () => {
  it("opens on the recent history plus the horizon; a double-click shows the full history", async () => {
    const p = fixture("forecast_fan");
    const w = mount(ChartCard, { props: { payload: p }, attachTo: document.body });
    await flushPromises();
    const u = instances.at(-1)!;
    const xs: number[] = u.data[0];
    const range = u.opts.scales.x.range as (u: unknown, a: number, b: number) => [number, number];
    const [lo, hi] = range(u, xs[0]!, xs.at(-1)!);
    // The window starts inside the history and ends at the last forecast point.
    expect(lo).toBeGreaterThan(xs[0]!);
    expect(hi).toBe(xs.at(-1)!);
    const origin = Date.parse(`${p.data.origin}Z`) / 1000;
    expect((hi - origin) / (hi - lo)).toBeGreaterThanOrEqual(0.19);

    const set = vi.spyOn(u, "setScale");
    w.find("[data-renderer=forecast_fan] .renderer__plot").element.dispatchEvent(new MouseEvent("dblclick"));
    await new Promise((r) => requestAnimationFrame(() => r(null)));
    expect(set).toHaveBeenCalledWith("x", { min: xs[0], max: xs.at(-1) });
    // And a rebuild (theme, data) keeps the full view the user asked for.
    expect(range(u, xs[0]!, xs.at(-1)!)).toEqual([xs[0], xs.at(-1)]);
    w.unmount();
  });
});

describe("freeze and thaw off screen (Task 10a)", () => {
  type Cb = (entries: { isIntersecting: boolean; target?: Element }[]) => void;
  let observers: { cb: Cb; margin: string | undefined; targets: Element[]; root: Element | null }[] = [];
  beforeEach(() => {
    observers = [];
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        o: { cb: Cb; margin: string | undefined; targets: Element[]; root: Element | null };
        constructor(cb: Cb, opts?: { rootMargin?: string; root?: Element | null }) {
          this.o = { cb, margin: opts?.rootMargin, targets: [], root: opts?.root ?? null };
          observers.push(this.o);
        }
        observe(t: Element) {
          this.o.targets.push(t);
        }
        unobserve(t: Element) {
          this.o.targets = this.o.targets.filter((x) => x !== t);
        }
        disconnect() {}
      },
    );
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue("data:image/png;base64,AAAA");
    // happy-dom lays nothing out: give canvases a size so there is something to capture.
    vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockReturnValue(
      { left: 0, top: 0, right: 600, bottom: 200, width: 600, height: 200, x: 0, y: 0, toJSON: () => ({}) } as DOMRect,
    );
  });
  const near = (on: boolean) => observers.find((o) => o.margin)!.cb([{ isIntersecting: on }]);
  /** The canvas observer: the one watching canvases. */
  const canvasesSeen = (on: boolean) => {
    const o = observers.find((x) => x.targets.some((t) => t.tagName === "CANVAS"))!;
    o.cb(o.targets.map((target) => ({ isIntersecting: on, target })));
  };

  it("out of reach, a drawn canvas chart becomes an image and its uPlot instance is destroyed; near again, it redraws", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("line") }, attachTo: document.body });
    await flushPromises();
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u); // the renderer reports its first draw
    await flushPromises();
    expect(w.attributes("data-drawn")).toBe("true");
    near(false);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();
    expect(u.destroyed).toBe(true);
    expect(w.findAll("canvas")).toHaveLength(0);
    expect(w.find("img.chart-card__shot").attributes("src")).toBe("data:image/png;base64,AAAA");
    // Still reads as drawn while frozen (the image is the drawing).
    expect(w.attributes("data-drawn")).toBe("true");

    const before = instances.length;
    near(true);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    expect(w.find("img.chart-card__shot").exists()).toBe(false);
    expect(instances.length).toBe(before + 1);
    expect(w.findAll("canvas")).toHaveLength(1);
    w.unmount();
  });

  it("freezes when its last canvas leaves the viewport, and only after it has drawn", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("line") }, attachTo: document.body });
    await flushPromises();
    near(false); // out of reach before its first draw: nothing to capture yet
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    near(true);
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    canvasesSeen(true);
    canvasesSeen(false);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();
    w.unmount();
  });

  it("a canvas replaced by a redraw (theme) never freezes a card that is on screen", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("line") }, attachTo: document.body });
    await flushPromises();
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u);
    await flushPromises();
    const o = observers.find((x) => x.targets.some((t) => t.tagName === "CANVAS"))!;
    const old = o.targets[0]!;
    o.cb([{ isIntersecting: true, target: old }]);
    // The theme rebuilds the plot: the old canvas leaves the document, a new one comes,
    // and (as SmallMultiples does) no new "drawn" follows.
    cardTheme().toggle();
    await flushPromises();
    expect(old.isConnected).toBe(false);
    o.cb([{ isIntersecting: false, target: old }]); // a removed target reports "not intersecting"
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    w.unmount();
  });

  it("observes against the nearest scrolling ancestor, so the thaw margin works in the chat's scroller", async () => {
    const scroller = document.createElement("div");
    scroller.style.overflowY = "auto";
    document.body.appendChild(scroller);
    const w = mount(ChartCard, { props: { payload: fixture("line") }, attachTo: scroller });
    await flushPromises();
    const n = observers.find((x) => x.margin)!;
    expect(n.root).toBe(scroller);
    w.unmount();
    scroller.remove();
  });

  /** Draw the newest plot, freeze the card, thaw it: the renderer remounts afresh. */
  const roundTrip = async () => {
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u);
    near(false);
    await flushPromises();
    expect(u.destroyed).toBe(true);
    near(true);
    await flushPromises();
    return instances.at(-1)!;
  };

  it("keeps the fan's seasonal-naive toggle through freeze and thaw", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("forecast_fan") }, attachTo: document.body });
    await flushPromises();
    await w.get("button[aria-pressed]").trigger("click");
    expect(w.get("button[aria-pressed]").attributes("aria-pressed")).toBe("true");
    await roundTrip();
    expect(w.get("button[aria-pressed]").attributes("aria-pressed")).toBe("true");
    w.unmount();
  });

  it("keeps a local zoom through freeze and thaw", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("forecast_fan") }, attachTo: document.body });
    await flushPromises();
    const u = instances.at(-1)!;
    const xs: number[] = u.data[0];
    // Drag-select a window: uPlot reports the selection, the chart zooms to it.
    u.select = { left: 10, width: 40, top: 0, height: 0 };
    u.posToVal = (px: number) => xs[0]! + px * 1000;
    u.opts.hooks.setSelect[0](u);
    const zoomed = [xs[0]! + 10_000, xs[0]! + 50_000];
    const after = await roundTrip();
    const range = after.opts.scales.x.range as (u: unknown, a: number, b: number) => [number, number];
    expect(range(after, xs[0]!, xs.at(-1)!)).toEqual(zoomed);
    w.unmount();
  });

  it("a reveal arriving while frozen drops the image (it would lack the revealed points)", async () => {
    const reveal = {
      series: [{ series_id: fixture("forecast_fan").data.series_id, x: ["2024-01-01T00:00:00"], actual: [30], yhat: [30], inside_80: [true], inside_95: [true] }],
    };
    let land: () => void = () => {};
    const landed = new Promise<void>((r) => (land = r));
    const fetch = vi.fn(async (url: string) => {
      if (!String(url).includes("/reveal")) return jsonResponse(200, fixture("forecast_fan"));
      await landed; // the reveal is slow: it lands after the card has frozen
      return jsonResponse(200, reveal);
    });
    vi.stubGlobal("fetch", fetch);
    const w = mount(ChartCard, {
      props: { dataset: "demo", segment: "2023-12-31", chartId: "c_0123456789", apiUrl: "http://api.test", revealable: true },
      attachTo: document.body,
    });
    await flushPromises();
    await w.get("button.reveal__button").trigger("click"); // asked for, then scrolled away before it landed
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u);
    near(false);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();
    expect(w.find("img.chart-card__shot").exists()).toBe(true);
    land();
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();
    expect(w.find("img.chart-card__shot").exists()).toBe(false);
    w.unmount();
  });

  it("never freezes a chart without a canvas (SVG)", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("bar") }, attachTo: document.body });
    await flushPromises();
    near(false);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    w.unmount();
  });

  it("a theme change drops a frozen image rather than show stale colours", async () => {
    const w = mount(ChartCard, { props: { payload: fixture("line") }, attachTo: document.body });
    await flushPromises();
    const u = instances.at(-1)!;
    u.opts.hooks.draw[0](u);
    near(false);
    await flushPromises();
    expect(w.find("img.chart-card__shot").exists()).toBe(true);
    cardTheme().toggle();
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();
    expect(w.find("img.chart-card__shot").exists()).toBe(false);
    w.unmount();
  });

  it("V1 Task 9: exporting PNG on a frozen card thaws it, waits for draw, exports PNG, and freezes it again", async () => {
    const w = mount(ChartCard, {
      props: { payload: fixture("line"), controls: "live" },
      attachTo: document.body,
    });
    await flushPromises();
    const u1 = instances.at(-1)!;
    u1.opts.hooks.draw[0](u1);
    await flushPromises();
    near(false);
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeDefined();

    // Stub canvas 2d + toBlob + objectURL so composePng succeeds in happy-dom.
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left", textBaseline: "alphabetic", globalAlpha: 1,
      save: vi.fn(), restore: vi.fn(), scale: vi.fn(), fillRect: vi.fn(), strokeRect: vi.fn(),
      beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), arc: vi.fn(), fill: vi.fn(), stroke: vi.fn(),
      setLineDash: vi.fn(), fillText: vi.fn(), measureText: vi.fn(() => ({ width: 40 })), drawImage: vi.fn(),
      createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((cb) => cb(new Blob(["PNG"], { type: "image/png" })));
    const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:fake");
    const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

    const vm = w.vm as unknown as { exportPng: () => Promise<Blob> };
    const exportPromise = vm.exportPng();
    await flushPromises();
    // Card thawed to redraw live canvas!
    expect(w.attributes("data-frozen")).toBeUndefined();
    const u2 = instances.at(-1)!;
    expect(u2).not.toBe(u1);
    u2.opts.hooks.draw[0](u2);
    await flushPromises();

    const blob = await exportPromise;
    expect(blob.type).toBe("image/png");
    // And after exporting, the previously frozen card freezes again!
    expect(w.attributes("data-frozen")).toBeDefined();
    createUrl.mockRestore();
    revokeUrl.mockRestore();
    w.unmount();
  });

  it("Fix 6 (sharpness): redraws useCanvas heatmap at 2x DPR on a 1x screen during PNG export and restores 1x afterwards", async () => {
    const origDpr = window.devicePixelRatio;
    Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: 1 });
    const seenWidths: number[] = [];
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left", textBaseline: "alphabetic", globalAlpha: 1,
      setTransform: vi.fn(), clearRect: vi.fn(), save: vi.fn(), restore: vi.fn(), scale: vi.fn(),
      fillRect: vi.fn(), strokeRect: vi.fn(), beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(),
      arc: vi.fn(), fill: vi.fn(), stroke: vi.fn(), setLineDash: vi.fn(), fillText: vi.fn(),
      measureText: vi.fn(() => ({ width: 40 })),
      drawImage: vi.fn((src: unknown) => {
        if (src instanceof HTMLCanvasElement) seenWidths.push(src.width);
      }),
      createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((cb) => cb(new Blob(["PNG"], { type: "image/png" })));

    try {
      const w = mount(ChartCard, {
        props: { payload: fixture("heatmap"), controls: "live" },
        attachTo: document.body,
      });
      await flushPromises();
      const canvas = w.get("canvas").element as HTMLCanvasElement;
      const beforeW = canvas.width;
      expect(beforeW).toBeGreaterThan(0);

      const vm = w.vm as unknown as { exportPng: (o?: { triggerDownload?: boolean }) => Promise<Blob> };
      await vm.exportPng({ triggerDownload: false });
      // During drawImage the heatmap canvas was redrawn at 2x backing width, then restored to 1x!
      expect(seenWidths.some((sw) => sw >= beforeW * 2)).toBe(true);
      expect(canvas.width).toBe(beforeW);
      w.unmount();
    } finally {
      Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: origDpr });
    }
  });
});
