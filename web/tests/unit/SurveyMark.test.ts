// @vitest-environment happy-dom
// SurveyMark (Plan W2 Task 4): verification states are printed survey marks — a
// benchmark triangle filled, hollow or broken — never pills.
import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import SurveyMark from "../../app/components/survey/SurveyMark.vue";
import type { Verification } from "../../app/lib/turns";

const v = (label: Verification["label"], reason = "every figure cites a governed result"): Verification => ({
  label, reason, off_model_tools: label === "verified_off_model" ? ["run_sql"] : [], problems: [],
});

const triangle = (w: ReturnType<typeof mount>) => w.find("[data-part=triangle]");

function noPills(w: ReturnType<typeof mount>) {
  for (const el of [w.element, ...w.element.querySelectorAll("*")] as HTMLElement[]) {
    const r = el.style?.borderRadius ?? "";
    const px = parseFloat(r);
    expect(Number.isFinite(px) && px >= 999, `pill on <${el.tagName}>`).toBe(false);
    expect(el.getAttribute?.("class") ?? "").not.toMatch(/pill|badge|chip/);
  }
}

describe("SurveyMark", () => {
  it("verified: a filled benchmark triangle whose accessible name is the reason", () => {
    const w = mount(SurveyMark, { props: { verification: v("verified") } });
    const img = w.find("[role=img]");
    expect(img.attributes("aria-label")).toBe("every figure cites a governed result");
    expect(triangle(w).attributes("fill")).toBe("currentColor");
    expect(triangle(w).attributes("stroke-dasharray")).toBeUndefined();
    expect(w.text()).toContain("Verified");
    expect(w.text()).not.toContain("off-model");
    noPills(w);
  });

  it("verified_off_model: a hollow triangle and the text off-model", () => {
    const w = mount(SurveyMark, { props: { verification: v("verified_off_model", "ran run_sql") } });
    expect(w.find("[role=img]").attributes("aria-label")).toBe("ran run_sql");
    expect(triangle(w).attributes("fill")).toBe("none");
    expect(triangle(w).attributes("stroke-dasharray")).toBeUndefined();
    expect(w.text()).toContain("off-model");
    noPills(w);
  });

  it("not_verified: a broken (dashed) triangle", () => {
    const w = mount(SurveyMark, { props: { verification: v("not_verified", "a figure has no source") } });
    expect(w.find("[role=img]").attributes("aria-label")).toBe("a figure has no source");
    expect(triangle(w).attributes("fill")).toBe("none");
    expect(triangle(w).attributes("stroke-dasharray")).toBeTruthy();
    expect(w.text()).toContain("Not verified");
    noPills(w);
  });

  it("states the label in its text, so colour is never the only signal", () => {
    const labels = (["verified", "verified_off_model", "not_verified"] as const).map(
      (l) => mount(SurveyMark, { props: { verification: v(l) } }).text(),
    );
    expect(new Set(labels).size).toBe(3);
  });

  it("no claims (decline or acknowledgement): neutral label, not Not verified and no warning mark", () => {
    const w = mount(SurveyMark, {
      // As verify/claims.py sends it: the reason is also the one problem.
      props: { verification: { ...v("not_verified", "no claims (decline or acknowledgement)"), problems: ["no claims (decline or acknowledgement)"] } },
    });
    expect(w.text()).toContain("Nothing to check");
    expect(w.text()).not.toContain("Not verified");
    expect(triangle(w).exists()).toBe(false);
    expect(w.attributes("data-label")).not.toBe("not_verified");
    noPills(w);
  });
});
