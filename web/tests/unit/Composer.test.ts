// @vitest-environment happy-dom
// Composer (Plan W2 Task 7): Enter sends a new question while idle. While a run
// streams it offers Steer (Enter does the same: the agent reads the message between
// steps), Queue (answer after) and Stop (cancel). Shift+Enter is a newline.
import { mount } from "@vue/test-utils";
import { describe, expect, it } from "vitest";
import Composer from "../../app/components/chat/Composer.vue";

const button = (w: ReturnType<typeof mount>, name: string) => {
  const b = w.findAll("button").find((x) => x.text() === name);
  if (!b) throw new Error(`no button ${name}`);
  return b;
};
const names = (w: ReturnType<typeof mount>) => w.findAll("button").map((b) => b.text());

describe("Composer", () => {
  it("while idle, Enter sends the text with mode new and clears the input", async () => {
    const w = mount(Composer, { props: { busy: false } });
    const input = w.find("textarea");
    await input.setValue("How many trips in March?");
    await input.trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toEqual([["How many trips in March?", "new"]]);
    expect((input.element as HTMLTextAreaElement).value).toBe("");
    expect(names(w)).toEqual(["Send"]);
  });

  it("Shift+Enter inserts a newline and sends nothing", async () => {
    const w = mount(Composer, { props: { busy: false } });
    const input = w.find("textarea");
    await input.setValue("line one");
    const ev = new KeyboardEvent("keydown", { key: "Enter", shiftKey: true, cancelable: true });
    input.element.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(false);
    expect(w.emitted("submit")).toBeUndefined();
  });

  it("an empty or blank draft sends nothing and Send is disabled", async () => {
    const w = mount(Composer, { props: { busy: false } });
    const input = w.find("textarea");
    await input.setValue("   ");
    await input.trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toBeUndefined();
    expect(button(w, "Send").attributes("disabled")).toBeDefined();
  });

  it("while a run streams it shows Steer, Queue and Stop", async () => {
    const w = mount(Composer, { props: { busy: true } });
    expect(names(w)).toEqual(["Steer", "Queue", "Stop"]);
    await w.find("textarea").setValue("Only for Manhattan");
    await button(w, "Steer").trigger("click");
    expect(w.emitted("submit")).toEqual([["Only for Manhattan", "steer"]]);

    await w.find("textarea").setValue("Then compare with last year");
    await button(w, "Queue").trigger("click");
    expect(w.emitted("submit")![1]).toEqual(["Then compare with last year", "queue"]);

    await button(w, "Stop").trigger("click");
    expect(w.emitted("stop")).toHaveLength(1);
  });

  it("while a run streams, Enter steers the running answer", async () => {
    const w = mount(Composer, { props: { busy: true } });
    await w.find("textarea").setValue("Next one");
    await w.find("textarea").trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toEqual([["Next one", "steer"]]);
  });

  it("says what Enter and Queue do, only while a run is going", async () => {
    const hint = "Enter: tell the agent now · Queue: ask after this answer";
    const w = mount(Composer, { props: { busy: true } });
    expect(w.text()).toContain(hint);
    expect(w.find("textarea").attributes("aria-describedby")).toBe("composer-hint");
    await w.setProps({ busy: false });
    expect(w.text()).not.toContain(hint);
    expect(w.find("textarea").attributes("aria-describedby")).toBeUndefined();
    await w.setProps({ waiting: true });
    expect(w.text()).not.toContain(hint);
    await w.setProps({ waiting: false, busy: true, disabledReason: "No models." });
    expect(w.text()).not.toContain(hint);
    expect(w.find("textarea").attributes("aria-describedby")).toBe("composer-why");
  });

  it("Stop works with an empty draft; Steer and Queue need text", async () => {
    const w = mount(Composer, { props: { busy: true } });
    expect(button(w, "Stop").attributes("disabled")).toBeUndefined();
    expect(button(w, "Steer").attributes("disabled")).toBeDefined();
    expect(button(w, "Queue").attributes("disabled")).toBeDefined();
  });

  it("busy before its run streams (final review M2): Enter steers and Stop waits for the run", async () => {
    const w = mount(Composer, { props: { busy: true, canStop: false } });
    expect(button(w, "Stop").attributes("disabled")).toBeDefined();
    await w.find("textarea").setValue("Next one");
    await w.find("textarea").trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toEqual([["Next one", "steer"]]);
  });

  it("disabled (no run context yet) says why and sends nothing", async () => {
    const w = mount(Composer, { props: { busy: false, disabledReason: "Waiting for the server's datasets and models." } });
    await w.find("textarea").setValue("Hello");
    await w.find("textarea").trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toBeUndefined();
    expect(w.text()).toContain("Waiting for the server's datasets and models.");
  });

  it("supports controlled modelValue so restored steer text appears in the input and clears on send", async () => {
    const w = mount(Composer, { props: { busy: false, modelValue: "only region C" } });
    const input = w.find("textarea");
    expect((input.element as HTMLTextAreaElement).value).toBe("only region C");
    await input.trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toEqual([["only region C", "new"]]);
    expect(w.emitted("update:modelValue")).toEqual([[""]]);
  });

  it("while waiting on an agent question, shows the waiting placeholder and Send, Queue and Stop", async () => {
    const w = mount(Composer, { props: { busy: false, waiting: true, canStop: true } });
    const input = w.find("textarea");
    expect(input.attributes("placeholder")).toBe("Answer above, or tell the agent something else…");
    expect(names(w)).toEqual(["Send", "Queue", "Stop"]);
    await input.setValue("Actually use revenue");
    await input.trigger("keydown", { key: "Enter" });
    expect(w.emitted("submit")).toEqual([["Actually use revenue", "new"]]);
    await button(w, "Stop").trigger("click");
    expect(w.emitted("stop")).toHaveLength(1);
  });
});
