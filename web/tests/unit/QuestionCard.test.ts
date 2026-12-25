// @vitest-environment happy-dom
// QuestionCard (Plan W3a Task 3): choice buttons, multi checkboxes, text input,
// "Other" focus management, lone-choice instant send, validation tied to fields,
// locked/settled/skipped/unparseable states, plain text only.
import { mount } from "@vue/test-utils";
import { nextTick } from "vue";
import { describe, expect, it } from "vitest";
import QuestionCard from "../../app/components/chat/QuestionCard.vue";
import type { Question } from "../../app/lib/questions";

const CHOICE: Question = {
  id: "q1",
  text: "Which measure?",
  type: "choice",
  options: ["Trips", "Revenue", "Other"],
  required: true,
};
const MULTI: Question = {
  id: "q2",
  text: "Which segments?",
  type: "multi",
  options: ["North", "South", "Other"],
  required: true,
};
const TEXT: Question = {
  id: "q3",
  text: "Any timeframe?",
  type: "text",
  options: [],
  required: true,
};

describe("QuestionCard", () => {
  it("renders choice as buttons, multi as checkboxes, and text as input inside fieldsets with legends", () => {
    const w = mount(QuestionCard, { props: { questions: [CHOICE, MULTI, TEXT] } });
    const fieldsets = w.findAll("fieldset");
    expect(fieldsets).toHaveLength(3);
    expect(fieldsets.map((f) => f.get("legend").text())).toEqual([
      "Which measure?",
      "Which segments?",
      "Any timeframe?",
    ]);
    expect(fieldsets[0]!.findAll("button").map((b) => b.text())).toEqual(["Trips", "Revenue", "Other"]);
    expect(fieldsets[1]!.findAll('input[type="checkbox"]')).toHaveLength(3);
    expect(fieldsets[2]!.find('input[type="text"]').exists()).toBe(true);
    expect(w.findAll("button").some((b) => b.text() === "Send answers")).toBe(true);
  });

  it("sends a lone choice question immediately on click of a predefined option", async () => {
    const w = mount(QuestionCard, { props: { questions: [CHOICE] } });
    expect(w.findAll("button").some((b) => b.text() === "Send answers")).toBe(false);
    await w.findAll("button").find((b) => b.text() === "Revenue")!.trigger("click");
    expect(w.emitted("respond")).toEqual([[{ q1: "Revenue" }]]);
  });

  it("Other opens a text field and moves focus to it, then sends the typed text", async () => {
    const w = mount(QuestionCard, { props: { questions: [CHOICE] }, attachTo: document.body });
    try {
      await w.findAll("button").find((b) => b.text() === "Other")!.trigger("click");
      await nextTick();
      const input = w.get('input[type="text"]');
      expect(document.activeElement).toBe(input.element);
      await input.setValue("Median amount");
      await w.get("form").trigger("submit");
      expect(w.emitted("respond")).toEqual([[{ q1: "Median amount" }]]);
    } finally {
      w.unmount();
    }
  });

  it("multi Other checkbox opens a text field, moves focus, and puts custom text last", async () => {
    const w = mount(QuestionCard, { props: { questions: [MULTI] }, attachTo: document.body });
    try {
      const boxes = w.findAll('input[type="checkbox"]');
      await boxes[0]!.setValue(true); // North
      await boxes[2]!.setValue(true); // Other
      await nextTick();
      const input = w.get('input[type="text"]');
      expect(document.activeElement).toBe(input.element);
      await input.setValue("East");
      await w.get("form").trigger("submit");
      expect(w.emitted("respond")).toEqual([[{ q2: ["North", "East"] }]]);
    } finally {
      w.unmount();
    }
  });

  it("Send answers names missing fields, ties errors via aria-describedby, and does not emit", async () => {
    const w = mount(QuestionCard, { props: { questions: [CHOICE, TEXT] } });
    await w.get("form").trigger("submit");
    expect(w.emitted("respond")).toBeUndefined();
    const textInput = w.get('input[type="text"]');
    expect(textInput.attributes("aria-invalid")).toBe("true");
    const describedBy = textInput.attributes("aria-describedby");
    expect(describedBy).toBeTruthy();
    expect(w.find(`#${describedBy}`).text()).toMatch(/answer/i);
    expect(w.text()).toContain("Which measure?");
    expect(w.text()).toContain("Any timeframe?");
  });

  it("locks at once when locked, shows chosen answers, and cannot be sent twice", async () => {
    const w = mount(QuestionCard, {
      props: { questions: [CHOICE, MULTI], locked: true, submittedAnswers: { q1: "Trips", q2: ["North", "East"] } },
    });
    expect(w.text()).toContain("Trips");
    expect(w.text()).toContain("North, East");
    expect(w.findAll("button")).toHaveLength(0);
    expect(w.findAll("input")).toHaveLength(0);
  });

  it("renders settled answered and skipped cards as plain text (never HTML)", () => {
    const answered = mount(QuestionCard, {
      props: {
        questions: [{ ...TEXT, text: "<script>window.x=1</script>?" }],
        answers: { q3: "<img src=x onerror=1>" },
      },
    });
    expect(answered.find("script").exists()).toBe(false);
    expect(answered.find("img").exists()).toBe(false);
    expect(answered.text()).toContain("<script>window.x=1</script>?");
    expect(answered.text()).toContain("<img src=x onerror=1>");

    const skipped = mount(QuestionCard, { props: { questions: [CHOICE], answers: null } });
    expect(skipped.text()).toContain("Skipped");
    expect(skipped.findAll("button")).toHaveLength(0);
  });

  it("renders a plain message with a Skip button when the interrupt value cannot be parsed", async () => {
    const w = mount(QuestionCard, { props: { questions: null } });
    expect(w.text()).toContain("The agent asked something this page can't show");
    const skip = w.findAll("button").find((b) => b.text() === "Skip");
    expect(skip).toBeDefined();
    await skip!.trigger("click");
    expect(w.emitted("skip")).toHaveLength(1);
  });

  it("a failed answer unlocks the same card: choices kept, error shown, focus back", async () => {
    const w = mount(QuestionCard, { props: { questions: [CHOICE, TEXT] }, attachTo: document.body });
    try {
      await w.findAll("button").find((b) => b.text() === "Trips")!.trigger("click");
      await w.get('input[type="text"]').setValue("last year");
      await w.setProps({ locked: true, submittedAnswers: { q1: "Trips", q3: "last year" } });
      expect(w.findAll("input")).toHaveLength(0);
      await w.setProps({ locked: false, error: "the server is down" });
      await nextTick();
      const trips = w.findAll("button").find((b) => b.text() === "Trips")!;
      expect(trips.attributes("aria-pressed")).toBe("true");
      expect((w.get('input[type="text"]').element as HTMLInputElement).value).toBe("last year");
      expect(w.get('[role="alert"]').text()).toBe("the server is down");
      expect(document.activeElement).toBe(trips.element);
    } finally {
      w.unmount();
    }
  });

  it("does not take the focus from the composer when it unlocks", async () => {
    const composer = document.body.appendChild(document.createElement("textarea"));
    const w = mount(QuestionCard, { props: { questions: [CHOICE], locked: true }, attachTo: document.body });
    composer.focus();
    await w.setProps({ locked: false, error: "down" });
    await nextTick();
    expect(document.activeElement).toBe(composer);
    w.unmount();
    composer.remove();
  });

  it("shows why a skip failed on a question the page can't show", () => {
    const w = mount(QuestionCard, { props: { questions: null, error: "the server is down" } });
    expect(w.get('[role="alert"]').text()).toBe("the server is down");
  });
});
