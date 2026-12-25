// @vitest-environment happy-dom
// ThreadRail (Plan W2 Task 7, polished in Task 10): a thread's title is clamped to two
// lines on screen (CSS, not testable here), so the whole title is its button's
// tooltip. These tests cover the tooltip, aria-current and selection, not the clamp.
import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import ThreadRail from "../../app/components/shell/ThreadRail.vue";

const long = "How many trips should we expect next month, and how sure are you?";

describe("ThreadRail", () => {
  it("gives each thread button its full title, marks the active one and emits select", async () => {
    const w = mount(ThreadRail, {
      props: { threads: [{ id: "a", title: long, cutoff: null, model: "M" }, { id: "b", title: "Other", cutoff: "2025-06-30", model: "M" }], activeId: "a" },
    });
    const items = w.findAll(".thread-rail__item");
    expect(items[0]!.attributes("title")).toBe(long);
    expect(items[0]!.attributes("aria-current")).toBe("page");
    expect(items[1]!.text()).toContain("through 2025-06-30");
    await items[1]!.trigger("click");
    expect(w.emitted("select")).toEqual([["b"]]);
  });

  it("shows waiting for you on a thread that is waiting for an answer", () => {
    const w = mount(ThreadRail, {
      props: {
        threads: [
          { id: "a", title: "Open question", cutoff: null, model: "M", waiting: true },
          { id: "b", title: "Idle thread", cutoff: null, model: "M", waiting: false },
        ],
      },
    });
    const items = w.findAll(".thread-rail__item");
    expect(items[0]!.text()).toContain("waiting for you");
    expect(items[1]!.text()).not.toContain("waiting for you");
  });
});
