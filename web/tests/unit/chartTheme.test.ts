// Single source check: src/analyst/charts/theme.json matches tokens.css and palette.ts.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CATEGORICAL, SEQUENTIAL } from "../../app/lib/palette";
import { cssBlocks } from "./helpers/color";

const themeJson = JSON.parse(
  readFileSync(new URL("../../../src/analyst/charts/theme.json", import.meta.url), "utf8"),
);
const blocks = cssBlocks(
  readFileSync(new URL("../../app/assets/tokens.css", import.meta.url), "utf8"),
);
const block = (pred: (s: string) => boolean) => [...blocks].find(([s]) => pred(s))![1];
const TOKENS = {
  light: block((s) => s.split(",").map((x) => x.trim()).includes(":root")),
  night: block((s) => s.includes(':root[data-theme="night"]')),
};

describe("chart theme.json", () => {
  it("uses Public Sans", () => {
    expect(themeJson.font).toBe("Public Sans");
  });

  for (const theme of ["light", "night"] as const) {
    describe(theme, () => {
      const t = themeJson[theme];
      const css = TOKENS[theme];

      it("matches tokens.css surface colours", () => {
        expect(t.surface.paper).toBe(css["--paper"]);
        expect(t.surface.ink).toBe(css["--ink"]);
        expect(t.surface.ink_2).toBe(css["--ink-2"]);
        expect(t.surface.contour).toBe(css["--contour"]);
        expect(t.surface.water).toBe(css["--water"]);
        expect(t.surface.water_tint).toBe(css["--water-tint"]);
        expect(t.surface.wood).toBe(css["--wood"]);
        expect(t.surface.red).toBe(css["--red"]);
        expect(t.surface.rule).toBe(css["--rule"]);
      });

      it("matches palette.ts category and sequential colours", () => {
        expect(t.category).toEqual(CATEGORICAL[theme]);
        expect(t.sequential).toEqual(SEQUENTIAL[theme]);
        expect(t.category).not.toContain(css["--red"]);
      });

      it("maps every role colour accurately", () => {
        expect(t.roles.measured).toBe(css["--water"]);
        expect(t.roles.predicted).toBe(css["--red"]);
        expect(t.roles.comparison).toBe(css["--contour"]);
        expect(t.roles.range).toBe(css["--water-tint"]);
        for (let i = 1; i <= 6; i++) {
          expect(t.roles[`cat-${i}`]).toBe(css[`--cat-${i}`]);
        }
        expect(t.roles.sequential).toEqual(SEQUENTIAL[theme]);
      });
    });
  }
});
