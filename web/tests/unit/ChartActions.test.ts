// @vitest-environment happy-dom
// ChartActions (V1 Task 9): version menu, undo, type switch menu, download (PNG/CSV),
// static tag on older answers, disabled state while busy, hostile titles as text only,
// keyboard navigation (aria-expanded, arrows, Escape, focus return), and DESIGN rules.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { mount } from "@vue/test-utils";
import { afterEach, describe, expect, it } from "vitest";
import ChartActions from "../../app/components/charts/ChartActions.vue";
import type { ChartLineage } from "../../app/composables/useChartVersions";
import { WEB } from "./helpers/fixtures";

const LINEAGE: ChartLineage = {
  root: "c_1a2b3c4d5e",
  selected: "c_3c4d5e6f7a",
  versions: [
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_1a2b3c4d5e",
      kind: "line",
      title: "Average fare by hour",
      segment: "full",
      created_at: "2026-12-27T01:02:03.456Z",
      by: "agent",
    },
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_2b3c4d5e6f",
      kind: "area",
      title: "<img src=x onerror=alert(1)>",
      segment: "full",
      created_at: "2026-12-27T01:02:04.457Z",
      by: "agent",
    },
    {
      root: "c_1a2b3c4d5e",
      chart_id: "c_3c4d5e6f7a",
      kind: "bar",
      title: "Fare by hour",
      segment: "full",
      created_at: "2026-12-27T01:02:05.458Z",
      by: "user",
    },
  ],
};

afterEach(() => {
  document.body.innerHTML = "";
});

describe("ChartActions", () => {
  it("lists versions with title as text only and author (agent or you); undo selects previous and disables at v1", async () => {
    const w = mount(ChartActions, {
      props: {
        live: true,
        lineage: LINEAGE,
        kind: "bar",
        switchOptions: ["line", "area", "hbar", "table"],
        ready: true,
      },
      attachTo: document.body,
    });

    const verBtn = w.get('[data-part="version-trigger"]');
    expect(verBtn.text()).toContain("v3");
    expect(verBtn.attributes("aria-expanded")).toBe("false");

    await verBtn.trigger("click");
    expect(verBtn.attributes("aria-expanded")).toBe("true");
    const items = document.body.querySelectorAll<HTMLElement>('[role="menuitemradio"]');
    expect(items).toHaveLength(3);
    expect(items[0]!.textContent).toContain("v1");
    expect(items[0]!.textContent).toContain("Average fare by hour");
    expect(items[0]!.textContent).toContain("agent");
    // Hostile title is rendered strictly as text, never HTML.
    expect(document.body.querySelector("img")).toBeNull();
    expect(items[1]!.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(items[2]!.textContent).toContain("Fare by hour");
    expect(items[2]!.textContent).toContain("you");
    expect(items[2]!.getAttribute("aria-checked")).toBe("true");

    // Clicking version 1 emits select with its chart_id.
    items[0]!.click();
    await w.vm.$nextTick();
    expect(w.emitted("select")).toEqual([["c_1a2b3c4d5e"]]);

    // Undo button emits undo when on v3, and is disabled at v1.
    const undoBtn = w.get('[data-part="undo"]');
    expect(undoBtn.attributes("disabled")).toBeUndefined();
    await undoBtn.trigger("click");
    expect(w.emitted("undo")).toHaveLength(1);

    await w.setProps({ lineage: { ...LINEAGE, selected: "c_1a2b3c4d5e" } });
    expect(w.get('[data-part="undo"]').attributes("disabled")).toBeDefined();
    w.unmount();
  });

  it("shows type menu in words only for payload.switch and hides it when empty", async () => {
    const w = mount(ChartActions, {
      props: {
        live: true,
        lineage: null,
        kind: "bar",
        switchOptions: ["line", "area", "bar", "hbar", "table"],
        ready: true,
      },
      attachTo: document.body,
    });

    // No Store record -> no version control or undo, but Type and PNG still appear.
    expect(w.find('[data-part="version-trigger"]').exists()).toBe(false);
    expect(w.find('[data-part="undo"]').exists()).toBe(false);
    expect(w.find('[data-part="download-png"]').exists()).toBe(true);

    const typeBtn = w.get('[data-part="type-trigger"]');
    await typeBtn.trigger("click");
    const items = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    expect(items.map((el) => el.textContent?.trim())).toEqual([
      "Line",
      "Area",
      "Bar",
      "Horizontal bar",
      "Table",
    ]);
    items[3]!.click();
    await w.vm.$nextTick();
    expect(w.emitted("switch")).toEqual([["hbar"]]);

    await w.setProps({ switchOptions: [] });
    expect(w.find('[data-part="type-trigger"]').exists()).toBe(false);
    w.unmount();
  });

  it("older answer shows plain vN tag with no version menu, undo, or type switch; table shows CSV link only", () => {
    const w = mount(ChartActions, {
      props: {
        live: false,
        lineage: LINEAGE,
        versionTag: 1,
        kind: "table",
        switchOptions: ["bar"],
        ready: true,
        csvHref: "/charts/demo/full/c_1a2b3c4d5e/csv?sort=n&desc=true",
      },
    });
    expect(w.get('[data-part="version-tag"]').text()).toBe("v1");
    expect(w.find('[data-part="version-trigger"]').exists()).toBe(false);
    expect(w.find('[data-part="undo"]').exists()).toBe(false);
    expect(w.find('[data-part="type-trigger"]').exists()).toBe(false);
    expect(w.find('[data-part="download-png"]').exists()).toBe(false);
    const csv = w.get('[data-part="download-csv"]');
    expect(csv.attributes("href")).toBe("/charts/demo/full/c_1a2b3c4d5e/csv?sort=n&desc=true");
  });

  it("disables version, undo and type with a title reason while busy, while download stays enabled", () => {
    const w = mount(ChartActions, {
      props: {
        live: true,
        lineage: LINEAGE,
        kind: "line",
        switchOptions: ["area", "table"],
        ready: true,
        busy: true,
      },
    });
    for (const sel of ['[data-part="version-trigger"]', '[data-part="undo"]', '[data-part="type-trigger"]']) {
      const btn = w.get(sel);
      expect(btn.attributes("disabled")).toBeDefined();
      expect(btn.attributes("title")).toMatch(/run/i);
    }
    expect(w.get('[data-part="download-png"]').attributes("disabled")).toBeUndefined();
  });

  it("supports arrow keys, Escape, and returns focus to the trigger button", async () => {
    const w = mount(ChartActions, {
      props: {
        live: true,
        lineage: LINEAGE,
        kind: "line",
        switchOptions: ["area", "bar", "table"],
        ready: true,
      },
      attachTo: document.body,
    });

    const typeBtn = w.get('[data-part="type-trigger"]');
    (typeBtn.element as HTMLElement).focus();
    await typeBtn.trigger("keydown", { key: "ArrowDown" });
    await w.vm.$nextTick();
    expect(typeBtn.attributes("aria-expanded")).toBe("true");
    const items = [...document.body.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    expect(document.activeElement).toBe(items[0]);

    const menu = document.body.querySelector<HTMLElement>('[role="menu"]')!;
    menu.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
    await w.vm.$nextTick();
    expect(document.activeElement).toBe(items[1]);

    menu.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }));
    await w.vm.$nextTick();
    expect(document.activeElement).toBe(items[0]);

    menu.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await w.vm.$nextTick();
    expect(typeBtn.attributes("aria-expanded")).toBe("false");
    expect(document.activeElement).toBe(typeBtn.element);
    w.unmount();
  });

  it("never uses survey red in ChartActions styles", () => {
    const src = readFileSync(join(WEB, "app/components/charts/ChartActions.vue"), "utf8");
    expect(src).not.toMatch(/var\(--red\)/);
  });

  it("Fix 2, 4 & m7: closes open menu when busy starts, shows loadError with Try again keeping Type disabled and Download enabled, and preserves keyboard focus on Tab, Undo->v1, and after switch", async () => {
    const w = mount(ChartActions, {
      props: {
        live: true,
        lineage: { ...LINEAGE, selected: "c_2b3c4d5e6f" },
        kind: "bar",
        switchOptions: ["line", "table"],
        ready: true,
        busy: false,
        switching: false,
        versionsReady: true,
      },
      attachTo: document.body,
    });

    // m7: open menu closes when busy becomes true.
    await w.get('[data-part="type-trigger"]').trigger("click");
    expect(document.body.querySelector('[role="menu"]')).not.toBeNull();
    await w.setProps({ busy: true });
    expect(document.body.querySelector('[role="menu"]')).toBeNull();
    await w.setProps({ busy: false });

    // Focus Case 1 (Tab): focuses trigger synchronously before closing menu without preventDefault.
    const verBtn = w.get('[data-part="version-trigger"]');
    await verBtn.trigger("click");
    const menu = document.body.querySelector<HTMLElement>('[role="menu"]')!;
    const tabEv = new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true });
    menu.dispatchEvent(tabEv);
    expect(tabEv.defaultPrevented).toBe(false);
    expect(document.activeElement).toBe(verBtn.element);
    await w.vm.$nextTick();
    expect(document.body.querySelector('[role="menu"]')).toBeNull();

    // Focus Case 2 (Undo reaching v1): focus moves to version button, never BODY.
    const undoBtn = w.get('[data-part="undo"]');
    (undoBtn.element as HTMLElement).focus();
    await undoBtn.trigger("click");
    await w.setProps({ lineage: { ...LINEAGE, selected: "c_1a2b3c4d5e" } });
    await w.vm.$nextTick();
    expect(document.activeElement).toBe(verBtn.element);

    // Focus Case 3 (after type switch ends on error or success): focus returns to Type button (or version button if Type removed).
    const typeBtn = w.get('[data-part="type-trigger"]');
    await typeBtn.trigger("click");
    document.body.querySelector<HTMLElement>('[role="menuitem"]')!.click();
    await w.setProps({ switching: true });
    await w.vm.$nextTick();
    await w.setProps({ switching: false, error: "available: line" });
    await w.vm.$nextTick();
    expect(document.activeElement).toBe(typeBtn.element);

    // Switch to table removes Type button -> focus moves to version button.
    await w.setProps({ switchOptions: [], kind: "table", csvHref: "/csv" });
    await w.vm.$nextTick();
    expect(document.activeElement).toBe(verBtn.element);

    // Fix 2 (C4): versionsReady=false disables Type/version/undo; loadError shows "Couldn't load the versions" + Try again; Download stays enabled.
    await w.setProps({
      kind: "line",
      switchOptions: ["bar"],
      versionsReady: false,
      loadError: "Couldn't load the versions",
      error: null,
    });
    expect(w.get('[data-part="type-trigger"]').attributes("disabled")).toBeDefined();
    expect(w.get('[data-part="download-png"]').attributes("disabled")).toBeUndefined();
    expect(w.text()).toContain("Couldn't load the versions");
    await w.get('[data-part="retry-versions"]').trigger("click");
    expect(w.emitted("retryVersions")).toHaveLength(1);

    w.unmount();
  });
});
