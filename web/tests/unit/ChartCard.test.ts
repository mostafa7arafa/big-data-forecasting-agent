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
