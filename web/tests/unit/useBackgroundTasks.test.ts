// @vitest-environment happy-dom
// useBackgroundTasks (Plan W2 Task 8): the thread state's async_tasks, each running
// task's run polled every 2 s with runs.get, its progress lines from its own run's
// custom stream. A finished task moves to "recent" with its duration and links to its
// result turn; a task whose run is missing reads "unknown", never "running" forever.
import { mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, nextTick, shallowRef } from "vue";
import { useBackgroundTasks, type AsyncTask, type TasksClient } from "../../app/composables/useBackgroundTasks";
import BackgroundTray from "../../app/components/tray/BackgroundTray.vue";
import type { Turn } from "../../app/lib/turns";

const T0 = Date.parse("2026-11-16T10:00:00Z");
const iso = (s: number) => new Date(T0 + s * 1000).toISOString().replace(".000Z", "Z");

const task = (over: Partial<AsyncTask> = {}): AsyncTask => ({
  task_id: "task-1", agent_name: "worker", thread_id: "task-1", run_id: "run-1", status: "running",
  created_at: iso(0), last_checked_at: iso(0), last_updated_at: iso(0),
  ...over,
});

type RunRow = { run_id: string; status: string; created_at: string; updated_at: string; kwargs?: unknown };
const run = (status: string, updated = 0, over: Partial<RunRow> = {}): RunRow => ({
  run_id: "run-1", status, created_at: iso(0), updated_at: iso(updated),
  kwargs: { input: { messages: [{ role: "user", content: "[context dataset=d cutoff=none model=m question_id=q]\nRun a daily backtest of trips." }] } },
  ...over,
});

/** A joinStream that yields the given chunks, then stays open until aborted. */
function streamOf(chunks: unknown[]) {
  const signals: AbortSignal[] = [];
  const fn = vi.fn((_t: string, _r: string, opts?: { signal?: AbortSignal; streamMode?: unknown }) => {
    if (opts?.signal) signals.push(opts.signal);
    return (async function* () {
      for (const c of chunks) yield { event: "custom", data: c };
      await new Promise<void>((resolve) => opts?.signal?.addEventListener("abort", () => resolve()));
    })();
  });
  return { fn, signals };
}

const turn = (over: Partial<Turn>): Turn => ({ id: "turn", question: "q", origin: "asked", steers: [], answer: null, trace: null, interrupted: false, runId: null, ...over });

let scope: ReturnType<typeof effectScope>;
beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(T0 + 24_000);
  scope = effectScope();
});
afterEach(() => {
  scope.stop();
  vi.useRealTimers();
});

function setup(client: TasksClient, tasks: AsyncTask[], turns: Turn[] = [], refresh = vi.fn()) {
  const state = shallowRef<{ async_tasks?: Record<string, AsyncTask> } | null>({
    async_tasks: Object.fromEntries(tasks.map((t) => [t.task_id, t])),
  });
  const turnsRef = shallowRef(turns);
  const bg = scope.run(() => useBackgroundTasks(() => state.value, { client, turns: () => turnsRef.value, refresh }))!;
  return { bg, state, turnsRef, refresh };
}

describe("useBackgroundTasks", () => {
  it("a running task shows its elapsed time and its latest progress line", async () => {
    const stream = streamOf([
      { type: "trace", event: "step_started", step: { id: "x", name: "forecast" } },
      { type: "progress", tool: "forecast", message: "backtest 7 of 12" },
      { type: "progress", tool: "forecast", message: "backtest 8 of 12" },
    ]);
    const client = { runs: { get: vi.fn(async () => run("running")), joinStream: stream.fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    const t = bg.running.value[0]!;
    expect(t.status).toBe("running");
    expect(t.elapsedS).toBe(24);
    expect(t.progress).toBe("backtest 8 of 12");
    expect(t.title).toBe("Run a daily backtest of trips.");
    expect(stream.fn).toHaveBeenCalledWith("task-1", "run-1", expect.objectContaining({ streamMode: ["custom"] }));
    await vi.advanceTimersByTimeAsync(3_000);
    expect(bg.running.value[0]!.elapsedS).toBe(27);
  });

  it("with no progress events the progress line is null, not made up", async () => {
    const client = { runs: { get: vi.fn(async () => run("running")), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.running.value[0]!.progress).toBeNull();
  });

  it("polls a running task's run every 2 s and stops when it ends", async () => {
    const get = vi.fn(async () => run("running"));
    const stream = streamOf([]);
    const client = { runs: { get, joinStream: stream.fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    expect(get).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(get).toHaveBeenCalledTimes(2);
    get.mockImplementation(async () => run("success", 30));
    await vi.advanceTimersByTimeAsync(2_000);
    expect(get).toHaveBeenCalledTimes(3);
    expect(bg.running.value).toHaveLength(0);
    expect(stream.signals.every((s) => s.aborted)).toBe(true);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(get).toHaveBeenCalledTimes(3);
  });

  it("a finished task moves to recent with its duration and links to its result turn", async () => {
    const client = { runs: { get: vi.fn(async () => run("success", 64)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const turns = [turn({ question: "start it" }), turn({ question: "", taskId: "task-1", runId: "r9" })];
    const { bg } = setup(client, [task({ status: "success", last_updated_at: iso(70) })], turns);
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.running.value).toHaveLength(0);
    const t = bg.recent.value[0]!;
    expect(t.status).toBe("success");
    expect(t.durationS).toBe(64); // the run's own timestamps win over the record's
    expect(t.resultTurn).toBe(1);
  });

  it("a result that arrived inside a user's turn links to that turn", async () => {
    const client = { runs: { get: vi.fn(async () => run("success", 64)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const turns = [turn({ question: "start it" }), turn({ question: "May?", taskResults: ["task-1"] })];
    const { bg } = setup(client, [task({ status: "success" })], turns);
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.recent.value[0]!.resultTurn).toBe(1);
  });

  it("the state's status alone is not trusted: a run that ended wins over 'running'", async () => {
    const client = { runs: { get: vi.fn(async () => run("error", 12)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task({ status: "running" })]);
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.recent.value[0]!.status).toBe("error");
    expect(bg.recent.value[0]!.label).toBe("failed");
  });

  it("a task whose run is missing shows unknown and is not polled again", async () => {
    const get = vi.fn(async () => {
      throw Object.assign(new Error("not found"), { status: 404 });
    });
    const client = { runs: { get, joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.running.value).toHaveLength(0);
    expect(bg.recent.value[0]!.status).toBe("unknown");
    expect(bg.recent.value[0]!.label).toBe("unknown");
    await vi.advanceTimersByTimeAsync(10_000);
    expect(get).toHaveBeenCalledTimes(1);
  });

  it("a server that keeps failing turns the task unknown after a few tries, never running forever", async () => {
    const get = vi.fn(async () => {
      throw new Error("network down");
    });
    const client = { runs: { get, joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { bg } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(6_000);
    expect(bg.running.value).toHaveLength(0);
    expect(bg.recent.value[0]!.status).toBe("unknown");
  });

  it("re-reads the thread until a finished task's result turn arrives", async () => {
    const client = { runs: { get: vi.fn(async () => run("success", 30)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { refresh, turnsRef } = setup(client, [task({ status: "running" })], [turn({ question: "start it" })]);
    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(3_000);
    expect(refresh).toHaveBeenCalled();
    const calls = refresh.mock.calls.length;
    turnsRef.value = [turn({ question: "start it" }), turn({ question: "", taskId: "task-1" })];
    await nextTick();
    await vi.advanceTimersByTimeAsync(9_000);
    expect(refresh.mock.calls.length).toBe(calls);
  });

  it("a poll of a superseded run that answers late arms no second poller", async () => {
    let releaseOld!: (r: RunRow) => void;
    const get = vi.fn((_t: string, runId: string) =>
      runId === "run-1" ? new Promise<RunRow>((r) => (releaseOld = r)) : Promise.resolve(run("running", 0, { run_id: "run-2" })),
    );
    const client = { runs: { get, joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const { state } = setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    // A queued follow-up: the record now names run-2 while run-1's read is in flight.
    state.value = { async_tasks: { "task-1": task({ run_id: "run-2" }) } };
    await vi.advanceTimersByTimeAsync(0);
    releaseOld(run("running"));
    await vi.advanceTimersByTimeAsync(0);
    const calls = () => get.mock.calls.map((c) => c[1]);
    expect(calls()).toEqual(["run-1", "run-2"]);
    await vi.advanceTimersByTimeAsync(2_000);
    // One poller only, on the current run.
    expect(calls()).toEqual(["run-1", "run-2", "run-2"]);
  });

  it("stops polling and closes the streams when the scope ends", async () => {
    const get = vi.fn(async () => run("running"));
    const stream = streamOf([]);
    const client = { runs: { get, joinStream: stream.fn } } as unknown as TasksClient;
    setup(client, [task()]);
    await vi.advanceTimersByTimeAsync(0);
    scope.stop();
    expect(stream.signals.every((s) => s.aborted)).toBe(true);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(get).toHaveBeenCalledTimes(1);
  });

  it("W3a-R6: a done task on a stopped thread marks resultReady until its result turn lands", async () => {
    const client = { runs: { get: vi.fn(async () => run("success", 30)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const state = shallowRef<{ async_tasks?: Record<string, AsyncTask> } | null>({
      // The analyst has not checked the task: its record still says running.
      async_tasks: { "task-1": task({ status: "running" }) },
    });
    const turnsRef = shallowRef<Turn[]>([turn({ question: "start it" })]);
    const stoppedRef = shallowRef(true);
    const bg = scope.run(() =>
      useBackgroundTasks(() => state.value, {
        client,
        turns: () => turnsRef.value,
        threadStopped: () => stoppedRef.value,
      }),
    )!;
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.recent.value[0]!.resultReady).toBe(true);
    expect(bg.recent.value[0]!.label).toBe("Result ready");

    // Once the result turn arrives, the row returns to normal.
    turnsRef.value = [turn({ question: "start it" }), turn({ question: "", taskId: "task-1" })];
    await nextTick();
    expect(bg.recent.value[0]!.resultReady).toBe(false);
    expect(bg.recent.value[0]!.label).toBe("done");
    expect(bg.recent.value[0]!.resultTurn).toBe(1);
  });
});

describe("BackgroundTray", () => {
  it("lists running tasks with elapsed time and progress, and recent ones with their duration", () => {
    const w = mount(BackgroundTray, {
      props: {
        running: [{ id: "a", agent: "worker", title: "Daily backtest", status: "running", label: "running", running: true, elapsedS: 24, durationS: null, progress: "backtest 8 of 12", resultTurn: null }],
        recent: [{ id: "b", agent: "worker", title: "Monthly drill-down", status: "success", label: "done", running: false, elapsedS: null, durationS: 64, progress: null, resultTurn: 3 }],
      },
    });
    const card = w.find('[data-task="a"]');
    expect(card.text()).toContain("Daily backtest");
    expect(card.text()).toContain("backtest 8 of 12");
    expect(card.text()).toContain("24.0 s");
    expect(w.find('[data-task="b"]').text()).toContain("1:04");
  });

  it("selecting a finished task emits its result turn", async () => {
    const w = mount(BackgroundTray, {
      props: {
        running: [],
        recent: [{ id: "b", agent: "worker", title: null, status: "success", label: "done", running: false, elapsedS: null, durationS: 64, progress: null, resultTurn: 3 }],
      },
    });
    await w.find('[data-task="b"] button').trigger("click");
    expect(w.emitted("select")).toEqual([[3]]);
  });

  it("a finished task with no result turn yet cannot be selected and says so", () => {
    const w = mount(BackgroundTray, {
      props: {
        running: [],
        recent: [{ id: "b", agent: "worker", title: null, status: "unknown", label: "unknown", running: false, elapsedS: null, durationS: null, progress: null, resultTurn: null }],
      },
    });
    expect(w.find('[data-task="b"] button').attributes("disabled")).toBeDefined();
    expect(w.find('[data-task="b"]').text()).toContain("unknown");
    expect(w.find('[data-task="b"]').text()).not.toContain("running");
  });

  it.each([
    ["success", "success", "done"],
    ["error", "running", "failed"],
    ["timeout", "running", "timed out"],
    ["interrupted", "running", "cancelled"],
  ])("a run that ended %s with its record %s reads its own outcome on a stopped thread", async (live, record, label) => {
    const client = { runs: { get: vi.fn(async () => run(live, 30)), joinStream: streamOf([]).fn } } as unknown as TasksClient;
    const records = { "task-1": task({ status: record, last_checked_at: iso(31), last_updated_at: iso(31) }) };
    const bg = scope.run(() =>
      useBackgroundTasks(() => ({ async_tasks: records }), { client, turns: () => [turn({})], threadStopped: () => true }),
    )!;
    await vi.advanceTimersByTimeAsync(0);
    expect(bg.recent.value[0]).toMatchObject({ label, resultReady: false });
  });

  it("with no tasks it says so", () => {
    const w = mount(BackgroundTray, { props: { running: [], recent: [] } });
    expect(w.text()).toContain("No tasks running.");
  });

  it("W3a-R6: shows Result ready and a Show it button when resultReady is true, then returns to normal", async () => {
    const w = mount(BackgroundTray, {
      props: {
        running: [],
        recent: [
          {
            id: "b",
            agent: "worker",
            title: "Daily backtest",
            status: "success",
            label: "Result ready",
            running: false,
            elapsedS: null,
            durationS: 64,
            progress: null,
            resultTurn: null,
            resultReady: true,
          },
        ],
      },
    });
    const row = w.find('[data-task="b"]');
    expect(row.text()).toContain("Result ready");
    const showBtn = row.findAll("button").find((b) => b.text() === "Show it");
    expect(showBtn).toBeDefined();
    await showBtn!.trigger("click");
    expect(w.emitted("show")).toEqual([["b"]]);

    await w.setProps({
      recent: [
        {
          id: "b",
          agent: "worker",
          title: "Daily backtest",
          status: "success",
          label: "done",
          running: false,
          elapsedS: null,
          durationS: 64,
          progress: null,
          resultTurn: 2,
          resultReady: false,
        },
      ],
    });
    expect(w.find('[data-task="b"]').text()).not.toContain("Show it");
    expect(w.find('[data-task="b"]').text()).toContain("done");
    await w.find('[data-task="b"] button').trigger("click");
    expect(w.emitted("select")).toEqual([[2]]);
  });
});
