// @vitest-environment happy-dom
// Narrative (Plan W2 Task 7): the answer text, with the values the agent predicted
// marked in survey red (the only use of red in prose) and everything else in ink.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { mount } from "@vue/test-utils";
import { WEB } from "./helpers/fixtures";
import { describe, expect, it } from "vitest";
import Narrative from "../../app/components/chat/Narrative.vue";
import type { Claim } from "../../app/lib/turns";

const forecast = (values: number[]): Claim => ({ text: "", type: "forecast", values, handles: [], fact_ids: [] });
const descriptive = (values: number[]): Claim => ({ text: "", type: "descriptive", values, handles: [], fact_ids: [] });

describe("Narrative", () => {
  it("marks predicted values red and leaves descriptive ones in ink", () => {
    const w = mount(Narrative, {
      props: {
        narrative: "Expect about 3.93M trips in October 2026, up from 3.84M last October.",
        claims: [forecast([3_930_000]), descriptive([3_840_000])],
      },
    });
    const marked = w.findAll("[data-predicted]");
    expect(marked.map((m) => m.text())).toEqual(["3.93M"]);
    expect(marked[0]!.classes()).toContain("predicted");
    expect(w.text()).toContain("up from 3.84M last October.");
    expect(w.find("[data-predicted]").element.tagName).toBe("EM");
  });

  it("styles the predicted mark with the --red token (happy-dom applies no scoped CSS, so read the rule)", () => {
    const src = readFileSync(join(WEB, "app/components/chat/Markdown.vue"), "utf8");
    const rule = src.match(/\.predicted\s*\{([^}]*)\}/);
    expect(rule, "a .predicted rule").not.toBeNull();
    expect(rule![1]).toMatch(/color:\s*var\(--red\)/);
  });

  it("splits paragraphs on blank lines and keeps a narrative without claims plain", () => {
    const w = mount(Narrative, { props: { narrative: "First paragraph.\n\nSecond, with 1,234 trips.", claims: [] } });
    const ps = w.findAll("p");
    expect(ps.map((p) => p.text())).toEqual(["First paragraph.", "Second, with 1,234 trips."]);
    expect(w.findAll("[data-predicted]")).toHaveLength(0);
  });

  it("marks the range ends of a forecast", () => {
    const w = mount(Narrative, {
      props: {
        narrative: "Likely between 3.78M and 4.08M (80%).",
        claims: [forecast([3_930_000, 3_780_000, 4_080_000])],
      },
    });
    expect(w.findAll("[data-predicted]").map((m) => m.text())).toEqual(["3.78M", "4.08M"]);
    expect(w.text()).toBe("Likely between 3.78M and 4.08M (80%).");
  });

  it("formats the answer's markdown, a predicted value still marked", () => {
    const w = mount(Narrative, {
      props: { narrative: "## Outlook\n\nExpect **3.93M** trips:\n\n- slow start", claims: [forecast([3_930_000])] },
    });
    expect(w.get("h4").text()).toBe("Outlook");
    expect(w.get("strong [data-predicted]").text()).toBe("3.93M");
    expect(w.get("li").text()).toBe("slow start");
    expect(w.text()).not.toMatch(/\*\*|##/);
  });
});
