// Categorical and sequential palettes (Ruling R-W1: palette.ts is the single source;
// tokens.css carries the same values). Distances are OKLab, CVD by Machado 2009.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CATEGORICAL, SEQUENTIAL, sequential } from "../../app/lib/palette";
import { contrast, cssBlocks, distance, oklab, simulate, type Vision } from "./helpers/color";

const blocks = cssBlocks(readFileSync(new URL("../../app/assets/tokens.css", import.meta.url), "utf8"));
const block = (pred: (s: string) => boolean) => [...blocks].find(([s]) => pred(s))![1];
const TOKENS = {
  light: block((s) => s.split(",").map((x) => x.trim()).includes(":root")),
  night: block((s) => s.includes(':root[data-theme="night"]')),
};
const VISIONS: Vision[] = ["normal", "deuteranopia", "protanopia"];

describe("palette", () => {
  for (const theme of ["light", "night"] as const) {
    describe(theme, () => {
      const cats = CATEGORICAL[theme];
      const red = TOKENS[theme]["--red"]!;

      it("has six categorical colours", () => {
        expect(cats).toHaveLength(6);
      });

      it.each(VISIONS)("categorical colours stay >= 0.08 apart in OKLab (%s)", (vision) => {
        const close: string[] = [];
        for (let i = 0; i < cats.length; i++)
          for (let j = i + 1; j < cats.length; j++) {
            const d = distance(cats[i]!, cats[j]!, vision);
            if (d < 0.08) close.push(`${cats[i]} ${cats[j]} ${d.toFixed(3)}`);
          }
        expect(close).toEqual([]);
      });

      it.each(VISIONS)("keeps survey red reserved: no categorical colour within 0.06 of --red (%s)", (vision) => {
        for (const c of cats) expect(distance(c, red, vision), c).toBeGreaterThanOrEqual(0.06);
      });

      it("categorical colours read as graphics on paper (3:1)", () => {
        for (const c of cats) expect(contrast(c, TOKENS[theme]["--paper"]!), c).toBeGreaterThanOrEqual(3);
      });

      it("sequential stops change lightness monotonically, for every vision", () => {
        const stops = SEQUENTIAL[theme];
        expect(stops).toHaveLength(9);
        for (const v of VISIONS) {
          const L = stops.map((s) => oklab(simulate(s, v))[0]);
          const steps = L.slice(1).map((l, i) => l - L[i]!);
          const sign = Math.sign(steps[0]!);
          for (const s of steps) expect(Math.sign(s), `${v} ${L.map((l) => l.toFixed(2))}`).toBe(sign);
        }
      });

      it("tokens.css carries the same values as palette.ts", () => {
        cats.forEach((c, i) => expect(TOKENS[theme][`--cat-${i + 1}`], `--cat-${i + 1}`).toBe(c));
        SEQUENTIAL[theme].forEach((c, i) => expect(TOKENS[theme][`--seq-${i}`], `--seq-${i}`).toBe(c));
      });

      it("sequential(t) hits the end stops", () => {
        expect(sequential(0, theme)).toBe(SEQUENTIAL[theme][0]);
        expect(sequential(1, theme)).toBe(SEQUENTIAL[theme][8]);
      });
    });
  }

  it("sequential returns a colour and clamps", () => {
    expect(sequential(0.37, "light")).toMatch(/^#[0-9a-f]{6}$/);
    expect(sequential(-1, "light")).toBe(sequential(0, "light"));
    expect(sequential(2, "night")).toBe(sequential(1, "night"));
    expect(sequential(Number.NaN, "night")).toBe(sequential(0, "night"));
  });
});
