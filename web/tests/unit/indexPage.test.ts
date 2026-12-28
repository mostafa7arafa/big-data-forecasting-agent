// @vitest-environment happy-dom
// The workspace page's wiring (final review M2): the composer's mode follows the
// agent's `busy` (a run pending, streaming or the end-of-run read settling), not only
// `isLoading`, so Enter in the gap after a submit steers instead of sending a second
// question with no multitask strategy. Stop is offered only while a run streams.
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { defineComponent, h as render, ref, shallowRef } from "vue";

const h = vi.hoisted(() => ({
  stream: null as any,
  listThreads: vi.fn(async (): Promise<unknown[]> => []),
  searchStore: vi.fn(async (): Promise<{ items: unknown[] }> => ({ items: [] })),
  putStore: vi.fn(async () => {}),
  effects: [] as { channels: string[]; onEvent: (e: unknown) => void }[],
}));

vi.mock("@langchain/vue", async () => {
  const { shallowRef: sr } = await import("vue");
  return {
    useStream: () => h.stream,
    useSubmissionQueue: () => ({ entries: sr([]) }),
    useChannelEffect: (_s: unknown, channels: string[], o: { onEvent: (e: unknown) => void }) => {
      h.effects.push({ channels, onEvent: o.onEvent });
    },
  };
});

vi.mock("@langchain/langgraph-sdk", () => ({
  Client: class {
    threads = {
      search: h.listThreads,
      create: async (p: { metadata: Record<string, unknown> }) => ({ thread_id: "t1", created_at: "2026-11-16T00:00:00Z", metadata: p.metadata }),
      getState: async () => ({ values: { messages: [], trace: [] } }),
      get: async () => ({}),
    };
    runs = { list: async () => [], get: async () => ({}) };
    store = { searchItems: h.searchStore, putItem: h.putStore };
  },
}));

import Index from "../../app/pages/index.vue";
import ThreadRail from "../../app/components/shell/ThreadRail.vue";
import TracePanel from "../../app/components/shell/TracePanel.vue";
import Composer from "../../app/components/chat/Composer.vue";
import BackgroundTray from "../../app/components/tray/BackgroundTray.vue";
import { resetMeta } from "../../app/composables/useMeta";

function makeStream() {
  return {
    values: shallowRef({}),
    isLoading: ref(false),
    isThreadLoading: ref(false),
    error: ref<unknown>(undefined),
    submit: vi.fn(async () => {}),
    stop: vi.fn(async () => {}),
    client: {
      threads: {
        getState: vi.fn(async () => ({ values: { messages: [], trace: [] } })),
        search: vi.fn(async () => [{ status: "idle", interrupts: {} }]),
      },
      store: { searchItems: vi.fn(async () => ({ items: [] })) },
      runs: { list: vi.fn(async () => [{ run_id: "r-x", status: "pending" }]), cancel: vi.fn(async () => {}) },
    },
  };
}

const META = {
  datasets: [{ name: "demo", coverage: { start: "2023-01-01", end: "2026-09-30" }, geometries: [] }],
  models: [{ spec: "p:m", label: "M", context_window: null }],
  default_model: "p:m",
};

// The shell renders every slot; the rest of the page is stubbed.
const Workspace = defineComponent({
  props: ["dataset", "cutoff", "model"],
  setup(_p, { slots }) {
    return () => render("div", ["context", "rail", "rail-foot", "main", "composer", "trace"].map((n) => slots[n]?.()));
  },
});

beforeEach(() => {
  resetMeta();
  h.effects.length = 0;
  h.stream = makeStream();
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false, media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(META), { status: 200, headers: { "content-type": "application/json" } })));
  vi.stubGlobal("useRuntimeConfig", () => ({ public: { apiUrl: "http://api.test" } }));
  vi.stubGlobal("useRoute", () => ({ query: {} }));
  vi.stubGlobal("useRouter", () => ({ replace: vi.fn(async () => {}) }));
});
afterEach(() => {
  resetMeta();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function mountPage() {
  return mount(Index, {
    global: {
      stubs: {
        Workspace,
        ThreadRail: true, TracePanel: true, ContextPickers: true, BackgroundTray: true,
        // An element's `dataset` is a read-only DOM property: a plain stub cannot take it.
        ChatColumn: defineComponent({ name: "ChatColumn", inheritAttrs: false, render: () => null }),
        Composer: true,
      },
    },
  });
}

describe("index page", () => {
  it("in the gap after a submit (no run streaming yet) the composer is busy, so Enter steers; Stop waits for the run", async () => {
    const w = mountPage();
    await flushPromises();
    const composer = () => w.findComponent(Composer);
    expect(composer().props("busy")).toBe(false);
    composer().vm.$emit("submit", "Trips next month?", "new");
    await flushPromises();
    expect(h.stream.submit).toHaveBeenCalledTimes(1);
    expect(h.stream.isLoading.value).toBe(false);
    expect(composer().props("busy")).toBe(true);
    expect(composer().props("canStop")).toBe(false);
    h.stream.isLoading.value = true;
    await flushPromises();
    expect(composer().props("canStop")).toBe(true);
  });

  it("W3a-R6: clicking Show it in the background tray sends 'Show me the background result.' as a normal question", async () => {
    const w = mountPage();
    await flushPromises();
    const tray = w.findComponent(BackgroundTray);
    tray.vm.$emit("show", "task-1");
    await flushPromises();
    expect(h.stream.submit).toHaveBeenCalledTimes(1);
    const [input, options] = h.stream.submit.mock.calls[0];
    expect(input.messages[0]).toMatchObject({ type: "human", content: "Show me the background result." });
    expect(input.messages[0].additional_kwargs).toBeUndefined();
    expect(options.multitaskStrategy).toBe("reject");
  });

  it("the rail's list is read again when a run ends and when another thread is chosen", async () => {
    const w = mountPage();
    await flushPromises();
    h.listThreads.mockClear();
    h.stream.isLoading.value = true;
    await flushPromises();
    expect(h.listThreads).not.toHaveBeenCalled();
    h.stream.isLoading.value = false;
    await flushPromises();
    expect(h.listThreads).toHaveBeenCalledTimes(1);
    w.findComponent(ThreadRail).vm.$emit("select", "t2");
    await flushPromises();
    expect(h.listThreads).toHaveBeenCalledTimes(2);
  });

  it("I3: does not pass part 1's old live events to TracePanel when Continue starts (or stops before running)", async () => {
    const partialAns = {
      narrative: "Part 1.",
      claims: [],
      charts: [],
      sql: [],
      verification: null,
      background_tasks: [],
      partial: true,
      remaining: ["Part 2"],
    };
    const trace1 = {
      run_id: "r1",
      model: "p:m",
      started_at: "2026-11-16T10:00:00Z",
      ended_at: "2026-11-16T10:00:05Z",
      ttft_s: 1,
      total_s: 5,
      steps: [],
      tokens_in: 1000,
      tokens_out: 100,
      tokens_cached: 0,
      cost_usd: 0.02,
      context_tokens: 1000,
      context_window: null,
      compaction_trigger: 60000,
      events: [],
      verification: null,
      interrupted: false,
    };
    let stateValues: unknown = { messages: [{ type: "human", content: "Big q", id: "h1" }], trace: [] };
    h.stream.client.threads.getState.mockImplementation(async () => ({ values: stateValues }));
    h.stream.client.runs.list.mockResolvedValue([]);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (u: string | URL | Request) => {
        const url = String(u instanceof Request ? u.url : u);
        if (url.includes("question/close")) return Response.json({ status: "clear" });
        return new Response(JSON.stringify(META), { status: 200, headers: { "content-type": "application/json" } });
      }),
    );

    const w = mountPage();
    await flushPromises();
    w.findComponent(Composer).vm.$emit("submit", "Big q", "new");
    await flushPromises();
    const sentId = h.stream.submit.mock.calls[0][0].messages[0].id;
    h.stream.isLoading.value = true;
    await flushPromises();

    // Part 1 emits a custom trace event while streaming.
    for (const ef of h.effects) {
      if (ef.channels.includes("custom")) {
        ef.onEvent({
          method: "custom",
          params: {
            namespace: [],
            data: {
              type: "trace",
              event: "step_finished",
              step: { id: "m1", kind: "model", name: "m", started_at: "2026-11-16T10:00:00Z", ended_at: "2026-11-16T10:00:05Z", status: "ok", tokens_in: 1000, tokens_out: 100, tokens_cached: 0, tokens_reasoning: null, cost_usd: 0.02, reasoning: null },
            },
          },
        });
      }
    }
    await flushPromises();

    // Part 1 ends partial with its saved trace.
    stateValues = {
      messages: [
        { type: "human", content: "Big q", id: sentId },
        { type: "ai", content: "Part 1.", id: "a1", additional_kwargs: { analyst_answer: partialAns, analyst_run_id: "r1" } },
      ],
      trace: [trace1],
    };
    h.stream.isLoading.value = false;
    await flushPromises();

    // Press Continue (before the Continue run starts streaming: isLoading is still false!).
    h.stream.submit.mockImplementationOnce(() => new Promise(() => {}));
    const chat = w.findComponent({ name: "ChatColumn" });
    chat.vm.$emit("continue");
    await flushPromises();

    const tp = w.findComponent(TracePanel);
    expect(tp.props("earlierTraces")).toEqual([trace1]);
    // Must NOT carry Part 1's old custom events into Part 2!
    expect(tp.props("events")).toEqual([]);
  });

  it("V1 Task 9: refreshes chart versions from the Store when a run finishes", async () => {
    vi.stubGlobal("useRoute", () => ({ query: { thread: "t1" } }));
    h.searchStore.mockClear();
    const w = mountPage();
    await flushPromises();
    const initialCalls = h.searchStore.mock.calls.filter((c) => Array.isArray(c[0]) && c[0][0] === "charts").length;
    expect(initialCalls).toBeGreaterThanOrEqual(1);

    h.stream.isLoading.value = true;
    await flushPromises();
    const duringRun = h.searchStore.mock.calls.filter((c) => Array.isArray(c[0]) && c[0][0] === "charts").length;
    expect(duringRun).toBe(initialCalls);

    h.stream.isLoading.value = false;
    await flushPromises();
    const afterRun = h.searchStore.mock.calls.filter((c) => Array.isArray(c[0]) && c[0][0] === "charts").length;
    expect(afterRun).toBe(initialCalls + 1);
    w.unmount();
  });
});
