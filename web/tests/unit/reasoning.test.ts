// @vitest-environment happy-dom
// Reasoning summaries arrive as markdown; the trace panel shows them as text nodes only.
import { describe, expect, it } from "vitest";
import { mount } from "@vue/test-utils";
import { reasoningParts, stripInline } from "../../app/lib/reasoning";
import Reasoning from "../../app/components/trace/Reasoning.vue";

describe("reasoningParts", () => {
  it("turns a bold line into a title, even with text on the next line", () => {
    expect(reasoningParts("**Considering data limitations**\nI should check the cutoff.")).toEqual([
      { title: true, text: "Considering data limitations" },
      { title: false, text: "I should check the cutoff." },
    ]);
  });
  it("keeps paragraphs and a title paragraph", () => {
    expect(reasoningParts("**Plan**\n\nFirst query.\n\nThen forecast.")).toEqual([
      { title: true, text: "Plan" },
      { title: false, text: "First query." },
      { title: false, text: "Then forecast." },
    ]);
  });
  it("joins wrapped lines of one paragraph", () => {
    expect(reasoningParts("one\ntwo")).toEqual([{ title: false, text: "one\ntwo" }]);
  });
  it("strips inline markdown and keeps the words", () => {
    expect(stripInline("a **bold** and *it* and _it_ and `code` and [link](https://x.y) and ~~old~~")).toBe(
      "a bold and it and it and code and link and old",
    );
    expect(stripInline("2 * 3 * 4 and snake_case_name")).toBe("2 * 3 * 4 and snake_case_name");
    expect(stripInline("[x](javascript:alert(1))")).toBe("x");
    expect(stripInline("## Heading")).toBe("Heading");
  });
});

describe("Reasoning", () => {
  const step = (reasoning: string) => ({
    id: "s1", kind: "model", name: "m", ended_at: 1, reasoning,
  });
  it("renders a bold line as a heading-weight line, with no literal asterisks", () => {
    const w = mount(Reasoning, { props: { steps: [step("**Considering data limitations**\nThe data ends in September.")] as never } });
    expect(w.text()).not.toContain("**");
    expect(w.get(".reasoning__title").text()).toBe("Considering data limitations");
    expect(w.get(".reasoning__text").text()).toBe("The data ends in September.");
  });
  it("never injects HTML from a summary", () => {
    const w = mount(Reasoning, { props: { steps: [step('**<img src=x onerror="alert(1)">**\n<b>bold</b> [x](javascript:alert(1))')] as never } });
    expect(w.find("img").exists()).toBe(false);
    expect(w.find("b").exists()).toBe(false);
    expect(w.find("a").exists()).toBe(false);
    expect(w.get(".reasoning__title").text()).toBe('<img src=x onerror="alert(1)">');
  });
});
