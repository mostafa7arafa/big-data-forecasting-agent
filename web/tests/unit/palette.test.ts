import { describe, expect, it } from "vitest";
import { CATEGORICAL, sequential } from "../../app/lib/palette";

describe("palette", () => {
  it("has six categorical colours per theme, none the survey red", () => {
    for (const t of ["light", "night"] as const) {
      expect(CATEGORICAL[t]).toHaveLength(6);
      expect(CATEGORICAL[t]).not.toContain("#c8322b");
    }
  });
  it("sequential returns a colour and clamps", () => {
    expect(sequential(0, "light")).toMatch(/^#[0-9a-f]{6}$/);
    expect(sequential(-1, "light")).toBe(sequential(0, "light"));
    expect(sequential(2, "night")).toBe(sequential(1, "night"));
  });
});
