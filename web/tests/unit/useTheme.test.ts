// @vitest-environment happy-dom
// useTheme (Plan W2 Task 4): the theme lives on <html data-theme>, persists in
// localStorage under analyst.theme, defaults to prefers-color-scheme, and notifies
// subscribers so mounted charts can redraw (Review Focus 5).
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const KEY = "analyst.theme";

function prefersDark(dark: boolean) {
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: dark && q.includes("dark"),
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
}

// Node 26's own (unconfigured) localStorage global shadows happy-dom's, so each
// test installs a small in-memory Storage.
class MemoryStorage {
  #m = new Map<string, string>();
  getItem(k: string) { return this.#m.get(k) ?? null; }
  setItem(k: string, v: string) { this.#m.set(k, String(v)); }
  removeItem(k: string) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

async function fresh() {
  vi.resetModules();
  return (await import("../../app/composables/useTheme")).useTheme();
}

beforeEach(() => {
  vi.stubGlobal("localStorage", new MemoryStorage());
  document.documentElement.removeAttribute("data-theme");
  prefersDark(false);
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("useTheme", () => {
  it("defaults to the system preference when nothing is stored", async () => {
    prefersDark(true);
    const t = await fresh();
    expect(t.theme.value).toBe("night");
    expect(document.documentElement.dataset.theme).toBe("night");
  });

  it("prefers the stored choice over the system preference", async () => {
    prefersDark(true);
    window.localStorage.setItem(KEY, "light");
    expect((await fresh()).theme.value).toBe("light");
  });

  it("toggle() flips data-theme on <html> and stores the choice", async () => {
    const t = await fresh();
    expect(document.documentElement.dataset.theme).toBe("light");
    t.toggle();
    expect(document.documentElement.dataset.theme).toBe("night");
    expect(t.theme.value).toBe("night");
    expect(window.localStorage.getItem(KEY)).toBe("night");
    t.toggle();
    expect(document.documentElement.dataset.theme).toBe("light");
  });

  it("calls every subscriber once per toggle, and not after it unsubscribes", async () => {
    const t = await fresh();
    const a = vi.fn();
    const b = vi.fn();
    const offA = t.onChange(a);
    t.onChange(b);
    t.toggle();
    expect(a).toHaveBeenCalledTimes(1);
    expect(a).toHaveBeenCalledWith("night");
    expect(b).toHaveBeenCalledTimes(1);
    offA();
    t.toggle();
    expect(a).toHaveBeenCalledTimes(1);
    expect(b).toHaveBeenCalledTimes(2);
  });

  it("shares one theme across callers", async () => {
    const mod = await import("../../app/composables/useTheme");
    const one = mod.useTheme();
    const two = mod.useTheme();
    const seen = vi.fn();
    two.onChange(seen);
    one.toggle();
    expect(two.theme.value).toBe(one.theme.value);
    expect(seen).toHaveBeenCalledTimes(1);
  });

  it("keeps working when storage throws", async () => {
    const blocked = () => {
      throw new Error("blocked");
    };
    vi.stubGlobal("localStorage", { getItem: blocked, setItem: blocked });
    const t = await fresh();
    expect(t.theme.value).toBe("light");
    expect(() => t.toggle()).not.toThrow();
    expect(document.documentElement.dataset.theme).toBe("night");
  });

  it("tokens() returns the resolved custom properties of the current theme", async () => {
    const t = await fresh();
    document.documentElement.style.setProperty("--paper", "#f7f6f1");
    expect(t.tokens()["--paper"]).toBe("#f7f6f1");
    expect(Object.keys(t.tokens())).toEqual(expect.arrayContaining(["--ink", "--red", "--cat-6", "--seq-8"]));
  });
});

describe("the theme boot snippet", () => {
  it("reads the same storage key as useTheme (it runs before the app, so it repeats the key)", async () => {
    const { readFileSync } = await import("node:fs");
    const { THEME_KEY } = await import("../../app/composables/useTheme");
    // vitest runs from web/ (happy-dom gives import.meta.url a non-file scheme).
    const config = readFileSync(`${process.cwd()}/nuxt.config.ts`, "utf8");
    expect(config).toContain(`localStorage.getItem("${THEME_KEY}")`);
  });
});
