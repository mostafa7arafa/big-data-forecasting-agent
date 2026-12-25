// Survey Sheet tokens (Plan W2 Task 4): both themes define the same names, text
// tokens reach WCAG AA on paper, and graphical tokens reach 3:1 (WCAG 1.4.11).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { contrast, cssBlocks } from "./helpers/color";

const CSS = readFileSync(new URL("../../app/assets/tokens.css", import.meta.url), "utf8");
const blocks = cssBlocks(CSS);
const pick = (pred: (sel: string) => boolean) => [...blocks].find(([sel]) => pred(sel))?.[1];

const THEMES = {
  light: pick((s) => s.split(",").map((x) => x.trim()).includes(":root")),
  night: pick((s) => s.includes(':root[data-theme="night"]')),
};

const NAMES = [
  "--paper", "--ink", "--ink-2", "--contour", "--water", "--water-tint", "--wood", "--red", "--rule",
  ...Array.from({ length: 6 }, (_, i) => `--cat-${i + 1}`),
  ...Array.from({ length: 9 }, (_, i) => `--seq-${i}`),
];

describe("tokens.css", () => {
  it("has a light block on :root and a night block on :root[data-theme=night]", () => {
    expect(THEMES.light).toBeDefined();
    expect(THEMES.night).toBeDefined();
  });

  it("defines the same names in both themes, all of the contract", () => {
    const light = Object.keys(THEMES.light!).sort();
    const night = Object.keys(THEMES.night!).sort();
    expect(night).toEqual(light);
    for (const n of NAMES) expect(light, n).toContain(n);
  });

  it("keeps the light values of the assigned mock", () => {
    expect(THEMES.light).toMatchObject({
      "--paper": "#f7f6f1", "--ink": "#1d1d1b", "--ink-2": "#55544f", "--contour": "#9a5b2a",
      "--water": "#2f6fa8", "--water-tint": "#d6e5f1", "--wood": "#dce8cc", "--red": "#c8322b",
      "--rule": "#cfccc2",
    });
  });

  for (const theme of ["light", "night"] as const) {
    describe(theme, () => {
      const t = () => THEMES[theme]!;
      it.each(["--ink", "--ink-2"])("%s on --paper reaches 4.5:1", (name) => {
        expect(contrast(t()[name]!, t()["--paper"]!)).toBeGreaterThanOrEqual(4.5);
      });
      it.each(["--red", "--water", "--contour"])("%s on --paper reaches 3:1", (name) => {
        expect(contrast(t()[name]!, t()["--paper"]!)).toBeGreaterThanOrEqual(3);
      });
      it("every value is a #rrggbb colour", () => {
        for (const n of NAMES) expect(t()[n], n).toMatch(/^#[0-9a-f]{6}$/);
      });
    });
  }
});
