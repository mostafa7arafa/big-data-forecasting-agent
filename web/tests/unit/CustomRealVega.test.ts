// @vitest-environment happy-dom
// Real Vega/Vega-Lite (no mocks): a view that still names a bind or an element is refused
// before any View is made, and a page element outside the card is left untouched.
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fixture } from "./helpers/fixtures";
import ChartCard from "../../app/components/charts/ChartCard.vue";

class MemoryStorage {
  #m = new Map<string, string>();
  getItem(k: string) { return this.#m.get(k) ?? null; }
  setItem(k: string, v: string) { this.#m.set(k, String(v)); }
  removeItem(k: string) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

function hostilePayload(params: unknown[]): any {
  const p = fixture("custom");
  const lightConfig = p.data.views.light.config;
  const nightConfig = p.data.views.night.config;
  const vl = {
    $schema: "https://vega.github.io/schema/vega-lite/v6.json",
    width: 300,
    height: 200,
    params,
    data: { name: "t" },
    mark: "point",
    encoding: {
      x: { field: "x", type: "quantitative" },
      y: { field: "y", type: "quantitative" },
    },
  };
  p.data.views = {
    light: { ...vl, config: lightConfig },
    night: { ...vl, config: nightConfig },
  };
  p.data.datasets = { t: [{ x: 1, y: 2 }, { x: 2, y: 3 }] };
  return p;
}

beforeEach(() => {
  vi.stubGlobal("localStorage", new MemoryStorage());
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false, media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  document.documentElement.dataset.theme = "light";
  document.body.innerHTML = "";
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

describe("Custom renderer with real Vega", () => {
  it("refuses params that name an element and leaves that page element untouched", async () => {
    const victim = document.createElement("div");
    victim.id = "victim";
    victim.textContent = "ANSWER";
    document.body.appendChild(victim);
    const payload = hostilePayload([{ name: "p", value: 1, bind: { element: "#victim", input: "range" } }]);
    const w = mount(ChartCard, { props: { payload }, attachTo: document.body });
    await vi.waitFor(() => expect(w.attributes("data-state")).toBe("error"), { timeout: 5000 });
    expect(w.text()).toMatch(/bind/i);
    expect(victim.textContent).toBe("ANSWER");
    expect(victim.querySelectorAll("input")).toHaveLength(0);
    expect(document.querySelectorAll("input")).toHaveLength(0);
    expect(w.find("canvas").exists()).toBe(false);
    w.unmount();
  });

  it("refuses a plain bind too and puts no input in the card", async () => {
    const payload = hostilePayload([
      { name: "p", value: "a", bind: { input: "text", name: "Password" } },
    ]);
    const w = mount(ChartCard, { props: { payload }, attachTo: document.body });
    await vi.waitFor(() => expect(w.attributes("data-state")).toBe("error"), { timeout: 5000 });
    expect(w.text()).toMatch(/bind/i);
    expect(document.querySelectorAll("input")).toHaveLength(0);
    expect(document.querySelectorAll("form")).toHaveLength(0);
    w.unmount();
  });
});
