// @vitest-environment happy-dom
// Custom chart renderer (V1 Task 7): Vega loads only when a custom chart mounts, compiles
// the server's view for the active theme plus the datasets, parses with ASTs and the
// expression interpreter under a refusing loader, and shows hover values as text.
import { readFileSync } from "node:fs";
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h as render, nextTick, provide } from "vue";
import { WEB, fixture } from "./helpers/fixtures";

const h = vi.hoisted(() => {
  type Gate = { promise: Promise<void>; resolve: () => void; reject: (e: unknown) => void };
  const state = {
    compileCalls: [] as { spec: any; opts: any }[],
    parseCalls: [] as unknown[][],
    views: [] as FakeView[],
    interpreter: { name: "expressionInterpreter" },
    compileError: null as unknown,
    parseError: null as unknown,
    runError: null as unknown,
    runGate: null as Gate | null,
    loggerErrorDuringRun: false,
    parseBindings: [] as unknown[],
    compileErrorTheme: null as string | null,
    compileErrorThemeMessage: "bad vega spec",
    gate: null as Gate | null,
    importFactories: [] as string[],
  };
  function makeGate(): Gate {
    let resolve!: () => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<void>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    return { promise, resolve, reject };
  }
  class FakeView {
    runtime: any;
    options: any;
    finalizeCalls = 0;
    canvas: HTMLCanvasElement;
    constructor(runtime: any, options: any) {
      this.runtime = runtime;
      this.options = options;
      const container = options.container as HTMLElement | null;
      this.canvas = document.createElement("canvas");
      container?.appendChild(this.canvas);
      state.views.push(this);
    }
    async runAsync() {
      if (state.runGate) {
        const gate = state.runGate;
        state.runGate = null;
        await gate.promise;
      }
      if (state.loggerErrorDuringRun) this.options.logger.error("logger error during run");
      if (state.runError) throw state.runError;
      return this;
    }
    finalize() {
      this.finalizeCalls++;
    }
    async toCanvas(scale: number) {
      const bg = String(this.runtime?.runtime?.background ?? this.runtime?.background ?? "png-bytes");
      return {
        scale,
        toBlob(cb: (b: Blob | null) => void, type?: string) {
          cb(new Blob([bg], { type: type ?? "image/png" }));
        },
      };
    }
  }
  return { state, makeGate, FakeView };
});

vi.mock("vega", async () => {
  h.state.importFactories.push("vega");
  if (h.state.gate) await h.state.gate.promise;
  return {
    View: h.FakeView,
    parse: (...args: unknown[]) => {
      h.state.parseCalls.push(args);
      if (h.state.parseError) throw h.state.parseError;
      return { runtime: args[0], bindings: [...h.state.parseBindings] };
    },
  };
});
vi.mock("vega-lite", async () => {
  h.state.importFactories.push("vega-lite");
  if (h.state.gate) await h.state.gate.promise;
  return {
    compile: (spec: any, opts: any) => {
      h.state.compileCalls.push({ spec, opts });
      if (h.state.compileError) throw h.state.compileError;
      const bg = spec?.config?.background;
      const themeKey = bg === "#10151c" ? "night" : "light";
      if (h.state.compileErrorTheme === themeKey) throw new Error(h.state.compileErrorThemeMessage);
      return { spec: { $schema: "https://vega.github.io/schema/vega/v6.json", background: bg } };
    },
  };
});
vi.mock("vega-interpreter", async () => {
  h.state.importFactories.push("vega-interpreter");
  if (h.state.gate) await h.state.gate.promise;
  return { expressionInterpreter: h.state.interpreter };
});

class MemoryStorage {
  #m = new Map<string, string>();
  getItem(k: string) { return this.#m.get(k) ?? null; }
  setItem(k: string, v: string) { this.#m.set(k, String(v)); }
  removeItem(k: string) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

function stubMatch(reducedMotion = false) {
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: reducedMotion && q.includes("reduced-motion"),
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
}

async function freshCustom(): Promise<any> {
  vi.resetModules();
  return (await import("../../app/components/charts/renderers/Custom.vue")).default;
}

async function freshChartCard(): Promise<any> {
  vi.resetModules();
  return (await import("../../app/components/charts/ChartCard.vue")).default;
}

async function settle(): Promise<void> {
  await flushPromises();
  await flushPromises();
  await nextTick();
  await flushPromises();
}

beforeEach(() => {
  h.state.compileCalls.length = 0;
  h.state.parseCalls.length = 0;
  h.state.views.length = 0;
  h.state.compileError = null;
  h.state.parseError = null;
  h.state.runError = null;
  h.state.runGate = null;
  h.state.loggerErrorDuringRun = false;
  h.state.parseBindings.length = 0;
  h.state.compileErrorTheme = null;
  h.state.compileErrorThemeMessage = "bad vega spec";
  h.state.gate = null;
  h.state.importFactories.length = 0;
  vi.stubGlobal("localStorage", new MemoryStorage());
  stubMatch(false);
  document.documentElement.dataset.theme = "light";
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

describe("Custom renderer", () => {
  it("loading ChartCard does not load Vega until a custom chart draws", async () => {
    await freshChartCard();
    expect(h.state.importFactories).toEqual([]);
  });

  it("a draw that finishes after unmount leaves nothing behind (delayed import)", async () => {
    const gate = h.makeGate();
    h.state.gate = gate;
    const Custom = await freshCustom();
    const data = fixture("custom").data;
    const w = mount(Custom, { props: { data, title: "Monthly units" } });
    // Still waiting for the dynamic import: nothing compiled or mounted.
    expect(h.state.compileCalls).toHaveLength(0);
    expect(h.state.views).toHaveLength(0);
    w.unmount();
    gate.resolve();
    await settle();
    expect(h.state.compileCalls).toHaveLength(0);
    expect(h.state.views).toHaveLength(0);
    expect(w.emitted("drawn")).toBeUndefined();
  });

  it("builds the view with the AST interpreter and a loader whose every method rejects", async () => {
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();

    expect(h.state.compileCalls).toHaveLength(1);
    const { spec: compiledInput } = h.state.compileCalls[0]!;
    expect(compiledInput).toMatchObject(payload.data.views.light);
    expect(compiledInput.datasets).toEqual(payload.data.datasets);

    expect(h.state.parseCalls).toHaveLength(1);
    const parseArgs = h.state.parseCalls[0]!;
    expect(parseArgs[2]).toEqual({ ast: true });

    expect(h.state.views).toHaveLength(1);
    const view = h.state.views[0]!;
    expect(view.options.expr).toBe(h.state.interpreter);
    expect(view.options.renderer).toBe("canvas");
    expect(view.options.container).toBeTruthy();
    const loader = view.options.loader;
    for (const method of ["load", "sanitize", "http", "file"]) {
      expect(typeof loader[method], method).toBe("function");
      await expect(loader[method]("https://example.test/a.json"), method).rejects.toThrow();
    }
    expect(loader.options).toEqual({});
    expect(loader.fileAccess).toBe(false);

    // The canvas carries the chart's title as its accessible name.
    const canvas = w.get("canvas");
    expect(canvas.attributes("aria-label")).toBe(payload.title);
    expect(canvas.attributes("role")).toBe("img");
    expect(w.emitted("drawn")).toHaveLength(1);
    w.unmount();
  });

  it("shows hostile HTML as text in the tooltip and caps rows and value length", async () => {
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: "Monthly units" }, attachTo: document.body });
    await settle();
    const tooltip = h.state.views[0]!.options.tooltip as (...args: unknown[]) => void;
    expect(typeof tooltip).toBe("function");

    tooltip(
      { element: () => document.body },
      { clientX: 20, clientY: 15 },
      {},
      { Label: '<img src=x onerror="window.__hit=1">', X: "1" },
    );
    await nextTick();
    const tip = w.get(".custom-tip");
    expect(tip.text()).toContain('<img src=x onerror="window.__hit=1">');
    expect(tip.find("img").exists()).toBe(false);
    expect((window as any).__hit).toBeUndefined();

    const many: Record<string, string> = {};
    for (let i = 0; i < 20; i++) many[`row_${i}`] = `${i}:` + "x".repeat(400);
    tooltip({ element: () => document.body }, { clientX: 20, clientY: 15 }, {}, many);
    await nextTick();
    const rows = w.findAll(".custom-tip__row");
    expect(rows).toHaveLength(12);
    const values = rows.map((row) => row.get(".custom-tip__value").text());
    expect(values.every((v) => v.length <= 200)).toBe(true);
    expect(Math.max(...values.map((v) => v.length))).toBe(200);

    // Null value hides it (also what Vega passes on finalize).
    tooltip({ element: () => document.body }, null, null, null);
    await nextTick();
    expect(w.find(".custom-tip").exists()).toBe(false);
    w.unmount();
  });

  it("unmounting finalises the view and a second draw finalises the old one", async () => {
    const Custom = await freshCustom();
    const { useTheme } = await import("../../app/composables/useTheme");
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(1);
    const first = h.state.views[0]!;
    expect(first.finalizeCalls).toBe(0);
    w.unmount();
    expect(first.finalizeCalls).toBe(1);

    const second = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(2);
    const before = h.state.views[1]!;
    expect(before.finalizeCalls).toBe(0);
    h.state.compileCalls.length = 0;
    useTheme().toggle();
    await settle();
    expect(before.finalizeCalls).toBe(1);
    expect(h.state.views).toHaveLength(3);
    expect(h.state.compileCalls).toHaveLength(1);
    // Theme change draws the night view from the payload, with no refetch.
    const night = h.state.compileCalls[0]!.spec;
    expect(night).toMatchObject(payload.data.views.night);
    expect(night.config.background).toBe("#10151c");
    second.unmount();
  });

  it("reduced motion is marked on the root and disables transitions", async () => {
    stubMatch(true);
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(w.attributes("data-reduced-motion")).toBe("true");
    expect(window.matchMedia).toHaveBeenCalledWith("(prefers-reduced-motion: reduce)");
    const source = readFileSync(`${WEB}/app/components/charts/renderers/Custom.vue`, "utf8");
    expect(source).toMatch(/prefers-reduced-motion:\s*reduce/);
    w.unmount();

    stubMatch(false);
    const Custom2 = await freshCustom();
    const w2 = mount(Custom2, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(w2.attributes("data-reduced-motion")).toBeUndefined();
    w2.unmount();
  });

  it("a Vega error shows the card's error state and leaves the rest of the answer intact", async () => {
    h.state.compileError = new Error("bad vega spec");
    const ChartCard = await freshChartCard();
    const payload = fixture("custom");
    const Answer = defineComponent({
      setup: () => () =>
        render("article", [
          render("p", { class: "narrative" }, "Before the chart."),
          render(ChartCard, { payload }),
          render("p", { class: "after" }, "After the chart."),
        ]),
    });
    const w = mount(Answer, { attachTo: document.body });
    await settle();
    const card = w.find(".chart-card");
    expect(card.attributes("data-state")).toBe("error");
    expect(card.text()).toContain("bad vega spec");
    expect(w.find(".narrative").text()).toBe("Before the chart.");
    expect(w.find(".after").text()).toBe("After the chart.");
    expect(h.state.views).toHaveLength(0);
    w.unmount();
  });

  it("waits for Public Sans including 700 before the first draw", async () => {
    const gate = h.makeGate();
    const loads: string[] = [];
    const hadFonts = Object.getOwnPropertyDescriptor(document, "fonts");
    Object.defineProperty(document, "fonts", {
      configurable: true,
      value: { load: vi.fn((font: string) => { loads.push(font); return gate.promise; }) },
    });
    try {
      const Custom = await freshCustom();
      const payload = fixture("custom");
      const w = mount(Custom, { props: { data: payload.data, title: payload.title } });
      await flushPromises();
      await flushPromises();
      expect(h.state.compileCalls).toHaveLength(0);
      expect(h.state.views).toHaveLength(0);
      expect(loads).toContain('700 12px "Public Sans"');
      gate.resolve();
      await settle();
      expect(h.state.compileCalls).toHaveLength(1);
      expect(h.state.views).toHaveLength(1);
      w.unmount();
    } finally {
      if (hadFonts) Object.defineProperty(document, "fonts", hadFonts);
      else delete (document as unknown as { fonts?: unknown }).fonts;
    }
  });

  it("clears Vega runtime bindings after parse", async () => {
    h.state.parseBindings = [{ signal: "p", input: "range", element: "#outside" }];
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(1);
    expect((h.state.views[0]!.runtime as any).bindings).toEqual([]);
    w.unmount();
  });

  it("a view whose runAsync finishes after unmount emits nothing and stays finalized", async () => {
    const runGate = h.makeGate();
    h.state.runGate = runGate;
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await vi.waitFor(() => expect(h.state.views).toHaveLength(1));
    const view = h.state.views[0]!;
    w.unmount();
    expect(view.finalizeCalls).toBe(1);
    runGate.resolve();
    await settle();
    expect(w.emitted("drawn")).toBeUndefined();
    expect(w.emitted("error")).toBeUndefined();
    expect(view.finalizeCalls).toBe(1);
  });

  it("a stale draw that finishes after a newer draw emits nothing", async () => {
    const runGate = h.makeGate();
    h.state.runGate = runGate;
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await vi.waitFor(() => expect(h.state.views).toHaveLength(1));
    const staleView = h.state.views[0]!;
    await w.setProps({ data: { ...payload.data } });
    await vi.waitFor(() => expect(h.state.views).toHaveLength(2));
    await settle();
    expect(staleView.finalizeCalls).toBe(1);
    expect(w.emitted("drawn")).toHaveLength(1);
    runGate.resolve();
    await settle();
    // The first view's late runAsync completion is stale: no second drawn event.
    expect(w.emitted("drawn")).toHaveLength(1);
    w.unmount();
  });

  it("a failed first draw finalizes its view and shows the error", async () => {
    h.state.runError = new Error("draw failed");
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(1);
    expect(h.state.views[0]!.finalizeCalls).toBe(1);
    expect(w.emitted("drawn")).toBeUndefined();
    expect((w.emitted("error")![0]![0] as { message: string }).message).toContain("draw failed");
    w.unmount();
  });

  it("logger errors during the first draw reject the draw and finalize the view", async () => {
    h.state.loggerErrorDuringRun = true;
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(1);
    expect(h.state.views[0]!.finalizeCalls).toBe(1);
    expect(w.emitted("drawn")).toBeUndefined();
    expect((w.emitted("error")![0]![0] as { message: string }).message).toContain("logger error during run");
    w.unmount();
  });

  it("the scroller is not a tab stop while the plot fits", async () => {
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    const box = w.get(".custom__scroll");
    expect(box.attributes("tabindex")).toBeUndefined();
    expect(box.attributes("role")).toBeUndefined();
    expect(box.attributes("aria-label")).toBeUndefined();
    w.unmount();
  });

  it("new data draws again and finalizes the previous view", async () => {
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    expect(h.state.views).toHaveLength(1);
    const first = h.state.views[0]!;
    await w.setProps({ data: { ...payload.data } });
    await settle();
    expect(h.state.compileCalls).toHaveLength(2);
    expect(h.state.views).toHaveLength(2);
    expect(first.finalizeCalls).toBe(1);
    expect(w.emitted("drawn")).toHaveLength(2);
    w.unmount();
  });

  it("an error after the first draw shows the card error once, finalizes the view and keeps siblings", async () => {
    const ChartCard = await freshChartCard();
    const payload = fixture("custom");
    const Answer = defineComponent({
      setup: () => () =>
        render("article", [
          render("p", { class: "narrative" }, "Before the chart."),
          render(ChartCard, { payload }),
          render("p", { class: "after" }, "After the chart."),
        ]),
    });
    const w = mount(Answer, { attachTo: document.body });
    await settle();
    expect(w.find(".chart-card").attributes("data-state")).toBe("ready");
    expect(h.state.views).toHaveLength(1);
    const view = h.state.views[0]!;
    expect(() => (view.options.logger as any).error("late boom")).not.toThrow();
    expect(() => (view.options.logger as any).error("late boom again")).not.toThrow();
    await settle();
    const card = w.find(".chart-card");
    expect(card.attributes("data-state")).toBe("error");
    expect(card.text()).toContain("late boom");
    expect(card.text()).not.toContain("late boom again");
    expect(w.find(".narrative").text()).toBe("Before the chart.");
    expect(w.find(".after").text()).toBe("After the chart.");
    expect(view.finalizeCalls).toBe(1);
    w.unmount();
  });

  it("a custom error retries on a theme change and succeeds in the other theme", async () => {
    h.state.compileErrorTheme = "light";
    h.state.compileErrorThemeMessage = "light compile failed";
    const ChartCard = await freshChartCard();
    const { useTheme } = await import("../../app/composables/useTheme");
    const payload = fixture("custom");
    const w = mount(ChartCard, { props: { payload }, attachTo: document.body });
    await settle();
    expect(w.attributes("data-state")).toBe("error");
    expect(h.state.compileCalls).toHaveLength(1);
    useTheme().toggle();
    await settle();
    expect(w.attributes("data-state")).toBe("ready");
    expect(w.attributes("data-drawn")).toBe("true");
    expect(h.state.compileCalls).toHaveLength(2);
    expect(h.state.compileCalls[1]!.spec).toMatchObject(payload.data.views.night);
    w.unmount();
  });

  it("an error that stays does not loop after a theme change", async () => {
    h.state.compileError = new Error("always bad");
    const ChartCard = await freshChartCard();
    const { useTheme } = await import("../../app/composables/useTheme");
    const payload = fixture("custom");
    const w = mount(ChartCard, { props: { payload }, attachTo: document.body });
    await settle();
    expect(w.attributes("data-state")).toBe("error");
    expect(h.state.compileCalls).toHaveLength(1);
    useTheme().toggle();
    await settle();
    await settle();
    expect(w.attributes("data-state")).toBe("error");
    expect(h.state.compileCalls).toHaveLength(2);
    w.unmount();
  });

  it("keeps its sideways scroll position in CHART_MEMORY across unmount and remount", async () => {
    const Custom = await freshCustom();
    const { CHART_MEMORY } = await import("../../app/composables/useUplot");
    const memory = new Map<string, unknown>();
    const payload = fixture("custom");
    const Host = defineComponent({
      setup() {
        provide(CHART_MEMORY, memory);
        return () => render(Custom, { data: payload.data, title: payload.title });
      },
    });
    const w = mount(Host, { attachTo: document.body });
    await settle();
    const box = w.get(".custom__scroll").element as HTMLElement;
    box.scrollLeft = 88;
    box.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(memory.get("custom:scroll")).toBe(88);
    w.unmount();
    const w2 = mount(Host, { attachTo: document.body });
    await settle();
    expect((w2.get(".custom__scroll").element as HTMLElement).scrollLeft).toBe(88);
    w2.unmount();
  });

  it("toPng during a theme change waits for the new theme and rejects if that draw fails", async () => {
    const Custom = await freshCustom();
    const { useTheme } = await import("../../app/composables/useTheme");
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    const lightBlob = await (w.vm as any).toPng(1);
    expect(await lightBlob.text()).toBe("#f7f6f1");
    useTheme().toggle();
    const nightBlob = await (w.vm as any).toPng(1);
    expect(await nightBlob.text()).toBe("#10151c");
    h.state.compileErrorTheme = "light";
    h.state.compileErrorThemeMessage = "light broke";
    useTheme().toggle();
    await expect((w.vm as any).toPng(1)).rejects.toThrow("light broke");
    w.unmount();
  });

  it("toPng renders from the running view at the given scale with the background", async () => {
    const Custom = await freshCustom();
    const payload = fixture("custom");
    const w = mount(Custom, { props: { data: payload.data, title: payload.title }, attachTo: document.body });
    await settle();
    const view = h.state.views[0]!;
    const toCanvas = vi.fn(async (scale: number) => ({
      scale,
      toBlob(cb: (b: Blob | null) => void, type?: string) {
        cb(new Blob(["png"], { type: type ?? "image/png" }));
      },
    }));
    (view as any).toCanvas = toCanvas;
    const blob = await (w.vm as any).toPng(2);
    expect(toCanvas).toHaveBeenCalledWith(2);
    expect(blob).toBeInstanceOf(Blob);
    expect(blob.type).toBe("image/png");
    await expect((w.vm as any).toPng(0)).rejects.toThrow();
    await expect((w.vm as any).toPng(4)).rejects.toThrow();
    w.unmount();
  });
});
