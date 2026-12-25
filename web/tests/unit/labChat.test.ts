// @vitest-environment happy-dom
// Lab chat fixture page (Plan W3a Task 6, step 1): every case in both themes mounts
// cleanly through the real turnsFrom() and real chat/trace components with zero Vue
// warnings, zero console errors, and zero API calls; disabled when NUXT_PUBLIC_LAB is off.
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import LabChat from "../../app/pages/lab/chat.vue";

const CASES = ["formatted", "question", "running", "partial", "continued"] as const;
const THEMES = ["light", "night"] as const;

let routeQuery: Record<string, string> = {};
let labEnabled = true;

beforeEach(() => {
  routeQuery = {};
  labEnabled = true;
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: q.includes("reduced-motion"),
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  vi.stubGlobal("useRuntimeConfig", () => ({ public: { apiUrl: "http://lab.invalid", lab: labEnabled } }));
  vi.stubGlobal("useRoute", () => ({ query: routeQuery }));
  // Fixture page must make zero API calls.
  vi.stubGlobal(
    "fetch",
    vi.fn(() => {
      throw new Error("unexpected fetch in lab/chat");
    }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("lab/chat fixture page", () => {
  for (const caseName of CASES) {
    for (const theme of THEMES) {
      it(`renders ${caseName} (${theme}) without Vue warnings or API calls`, async () => {
        routeQuery = { case: caseName, theme };
        const vueWarnings: string[] = [];
        const consoleWarns = vi.spyOn(console, "warn").mockImplementation((...args) => {
          vueWarnings.push(args.map(String).join(" "));
        });
        const consoleErrors = vi.spyOn(console, "error").mockImplementation((...args) => {
          vueWarnings.push(args.map(String).join(" "));
        });

        const w = mount(LabChat, {
          global: {
            config: {
              warnHandler(msg) {
                vueWarnings.push(msg);
              },
            },
          },
        });
        await flushPromises();

        expect(vueWarnings).toEqual([]);
        expect(consoleWarns).not.toHaveBeenCalled();
        expect(consoleErrors).not.toHaveBeenCalled();
        expect(globalThis.fetch).not.toHaveBeenCalled();

        const frame = w.get('[data-testid="lab-chat-frame"]');
        expect(frame.attributes("data-case")).toBe(caseName);
        expect(frame.attributes("data-theme")).toBe(theme);
        expect(frame.text()).toContain("illustrative data");

        if (caseName === "formatted") {
          expect(frame.find("strong").exists()).toBe(true);
          expect(frame.find("ul li").exists()).toBe(true);
          expect(frame.find("table tbody tr").exists()).toBe(true);
          expect(frame.findAll("[data-predicted]").map((el) => el.text())).toEqual([
            "3.61M",
            "3.48M",
            "3.74M",
            "1.54M",
            "1.02M",
            "1.05M",
          ]);
        } else if (caseName === "question") {
          expect(frame.findAll(".qcard__choice").length).toBeGreaterThanOrEqual(3);
          expect(frame.findAll('.qcard__checks input[type="checkbox"]').length).toBeGreaterThanOrEqual(4);
          expect(frame.findAll('input[type="text"]').length).toBe(1);
          expect(frame.findAll("button").some((b) => b.text() === "Skip")).toBe(true);
        } else if (caseName === "running") {
          expect(frame.findAll(".plan-list li").map((li) => li.attributes("data-status"))).toEqual([
            "completed",
            "in_progress",
            "pending",
          ]);
          expect(frame.find(".question__note").text()).toBe("steered");
          expect(frame.find(".answer__label--working").text()).toBe("working · query_metrics");
        } else if (caseName === "partial") {
          expect(frame.text()).toContain("Still to do");
          expect(frame.findAll(".answer__remaining li")).toHaveLength(2);
          expect(frame.findAll("button").some((b) => b.text() === "Continue")).toBe(true);
        } else if (caseName === "continued") {
          expect(frame.get('[data-part="earlier"] .survey-mark').attributes("data-label")).toBe("not_verified");
          expect(frame.get('[data-part="current"] .survey-mark').attributes("data-label")).toBe("verified");
          expect(frame.find(".answer__divider").text()).toContain("continued");
          expect(frame.find('[data-event="continued"]').text()).toBe("continued");
          expect(frame.find('[data-counter="cost"]').text()).toBe("cost n/a");
        }

        w.unmount();
      });
    }
  }

  it("renders lab-disabled when NUXT_PUBLIC_LAB is off", () => {
    labEnabled = false;
    routeQuery = { case: "formatted", theme: "light" };
    const w = mount(LabChat);
    expect(w.get('[data-testid="lab-disabled"]').text()).toContain("Lab disabled");
    expect(w.find('[data-testid="lab-chat-frame"]').exists()).toBe(false);
    w.unmount();
  });
});
