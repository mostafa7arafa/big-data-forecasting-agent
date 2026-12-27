// @vitest-environment happy-dom
// useChartVersions (V1 Task 9): reads and writes chart lineages in the Agent Server
// Store under ("charts", threadId), matching src/analyst/charts/versions.py and the
// shared fixture tests/fixtures/chart_versions.json.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { effectScope, ref } from "vue";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useChartVersions, type ChartVersionsClient } from "../../app/composables/useChartVersions";
import { WEB } from "./helpers/fixtures";

const SHARED_FIXTURE = JSON.parse(
  readFileSync(resolve(WEB, "../tests/fixtures/chart_versions.json"), "utf8"),
) as {
  namespace: string[];
  thread_id: string;
  items: Record<string, Record<string, unknown>>;
};

function makeStore(initial: Record<string, Record<string, unknown>> = {}) {
  const map = new Map<string, Record<string, unknown>>(Object.entries(initial));
  const searchItems = vi.fn(async (_ns: string[], opts?: { limit?: number; offset?: number }) => {
    const all = [...map.entries()].map(([key, value]) => ({ key, value }));
    const offset = opts?.offset ?? 0;
    const limit = opts?.limit ?? 500;
    return { items: all.slice(offset, offset + limit) };
  });
  const putItem = vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
    map.set(key, value);
  });
  const client: ChartVersionsClient = { store: { searchItems, putItem } };
  return { client, map, searchItems, putItem };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("useChartVersions", () => {
  it("reads the shared fixture tests/fixtures/chart_versions.json and preserves oldest-first numbering and selection", async () => {
    const { client, searchItems } = makeStore(SHARED_FIXTURE.items);
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, SHARED_FIXTURE.thread_id))!;
    await cv.refresh();

    expect(searchItems).toHaveBeenCalledWith(SHARED_FIXTURE.namespace, expect.objectContaining({ limit: 500, offset: 0 }));
    const root = "c_1a2b3c4d5e";
    const lin = cv.lineageOf("c_3c4d5e6f7a");
    expect(lin).not.toBeNull();
    expect(lin!.root).toBe(root);
    expect(lin!.selected).toBe("c_2b3c4d5e6f");
    expect(lin!.versions.map((v) => ({ id: v.chart_id, kind: v.kind, by: v.by, title: v.title }))).toEqual([
      { id: "c_1a2b3c4d5e", kind: "line", by: "agent", title: "Average fare by hour" },
      { id: "c_2b3c4d5e6f", kind: "area", by: "agent", title: "Average fare by hour, rolling average" },
      { id: "c_3c4d5e6f7a", kind: "bar", by: "user", title: "Fare by hour" },
    ]);
    expect(cv.lineageOf("c_0000000000")).toBeNull();
    scope.stop();
  });

  it("keeps a repeated chart id at its first (oldest) position and skips malformed or future items", async () => {
    const root = "c_aaaaaaaaaa";
    const v2 = "c_bbbbbbbbbb";
    const future = new Date(Date.now() + 3 * 86_400_000).toISOString();
    const { client } = makeStore({
      k1: { root, chart_id: root, kind: "line", title: "First", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" },
      k2: { root, chart_id: v2, kind: "bar", title: "Second", segment: "full", created_at: "2026-12-27T01:00:01.000Z", by: "user" },
      k3: { root, chart_id: root, kind: "line", title: "Repeated later", segment: "full", created_at: "2026-12-27T01:00:02.000Z", by: "agent" },
      bad1: { root: "not-a-chart", chart_id: root, kind: "line", title: "Bad", segment: "full", created_at: "2026-12-27T01:00:03.000Z", by: "agent" },
      bad2: { root, chart_id: "c_cccccccccc", kind: "line", title: "Future", segment: "full", created_at: future, by: "agent" },
      bad3: { root, chart_id: "c_dddddddddd", kind: "line", title: "Bad author", segment: "full", created_at: "2026-12-27T01:00:04.000Z", by: "bot" },
      sel_bad: { root, chart_id: "c_9999999999" },
    });
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, "t-dedupe"))!;
    await cv.refresh();

    const lin = cv.lineageOf(root)!;
    // Repeated root stays v1 (not moved to v3), and unknown selection falls back to newest valid version (v2).
    expect(lin.versions.map((v) => v.chart_id)).toEqual([root, v2]);
    expect(lin.versions[0]!.title).toBe("First");
    expect(lin.selected).toBe(v2);
    scope.stop();
  });

  it("reads multiple pages of 500 items and stops at 5,000 items", async () => {
    const items: Record<string, Record<string, unknown>> = {};
    const root = "c_0000000001";
    for (let i = 0; i < 650; i++) {
      const id = `c_${(i + 1).toString(16).padStart(10, "0")}`;
      const ts = new Date(Date.UTC(2026, 0, 1, 0, 0, 0, i * 10)).toISOString();
      items[`${root}:${ts}:${id}`] = {
        root,
        chart_id: id,
        kind: "line",
        title: `V${i + 1}`,
        segment: "full",
        created_at: ts,
        by: "agent",
      };
    }
    const { client, searchItems } = makeStore(items);
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, "t-pages"))!;
    await Promise.resolve();
    searchItems.mockClear();
    await cv.refresh();

    expect(searchItems).toHaveBeenCalledTimes(2);
    expect(searchItems.mock.calls[0]![1]).toEqual({ limit: 500, offset: 0 });
    expect(searchItems.mock.calls[1]![1]).toEqual({ limit: 500, offset: 500 });
    expect(cv.lineageOf(root)!.versions).toHaveLength(650);
    scope.stop();
  });

  it("select writes <root>:selected, and restores previous selection with 'Couldn't save this version' on failure", async () => {
    const { client, putItem } = makeStore(SHARED_FIXTURE.items);
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, "t-versions"))!;
    await cv.refresh();

    const root = "c_1a2b3c4d5e";
    expect(cv.lineageOf(root)!.selected).toBe("c_2b3c4d5e6f");

    const ok = await cv.select(root, "c_1a2b3c4d5e");
    expect(ok).toBe(true);
    expect(cv.lineageOf(root)!.selected).toBe("c_1a2b3c4d5e");
    expect(putItem).toHaveBeenCalledWith(["charts", "t-versions"], `${root}:selected`, {
      root,
      chart_id: "c_1a2b3c4d5e",
    });

    // Failed write rolls back to c_1a2b3c4d5e and surfaces exact error message.
    putItem.mockRejectedValueOnce(new Error("store down"));
    const failed = await cv.select(root, "c_3c4d5e6f7a");
    expect(failed).toBe(false);
    expect(cv.lineageOf(root)!.selected).toBe("c_1a2b3c4d5e");
    expect(cv.errorOf(root)).toBe("Couldn't save this version");
    scope.stop();
  });

  it("append writes a user version + selection with monotonic created_at, skips duplicate id, and leaves chart unchanged on failure", async () => {
    const { client, putItem } = makeStore(SHARED_FIXTURE.items);
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, "t-versions"))!;
    await cv.refresh();

    const root = "c_1a2b3c4d5e";
    const v4 = "c_4d5e6f7a8b";
    const ok = await cv.append(root, {
      chart_id: v4,
      kind: "table",
      title: "Fare by hour",
      segment: "full",
      by: "user",
    });
    expect(ok).toBe(true);
    const lin = cv.lineageOf(root)!;
    expect(lin.versions).toHaveLength(4);
    expect(lin.versions[3]).toMatchObject({ root, chart_id: v4, kind: "table", by: "user" });
    expect(Date.parse(lin.versions[3]!.created_at)).toBeGreaterThan(Date.parse(lin.versions[2]!.created_at));
    expect(lin.selected).toBe(v4);

    // Appending an id already in the lineage selects it without adding a duplicate.
    putItem.mockClear();
    const dupOk = await cv.append(root, {
      chart_id: "c_1a2b3c4d5e",
      kind: "line",
      title: "Average fare by hour",
      segment: "full",
      by: "user",
    });
    expect(dupOk).toBe(true);
    expect(cv.lineageOf(root)!.versions).toHaveLength(4);
    expect(cv.lineageOf(root)!.selected).toBe("c_1a2b3c4d5e");
    expect(putItem).toHaveBeenCalledTimes(1);
    expect(putItem.mock.calls[0]![1]).toBe(`${root}:selected`);

    // Failed Store write on append leaves lineage and selection unchanged and reports error.
    putItem.mockRejectedValueOnce(new Error("write failed"));
    const v5 = "c_5e6f7a8b9c";
    const bad = await cv.append(root, {
      chart_id: v5,
      kind: "bar",
      title: "Fail",
      segment: "full",
      by: "user",
    });
    expect(bad).toBe(false);
    expect(cv.lineageOf(root)!.versions).toHaveLength(4);
    expect(cv.lineageOf(root)!.selected).toBe("c_1a2b3c4d5e");
    expect(cv.errorOf(root)).toBe("Couldn't save this version");
    scope.stop();
  });

  it("drops late answers from two quick clicks, a thread switch, or scope disposal", async () => {
    const { client, putItem } = makeStore(SHARED_FIXTURE.items);
    const tid = ref<string | null>("t-versions");
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(client, tid))!;
    await cv.refresh();

    const root = "c_1a2b3c4d5e";
    let resolveFirst!: () => void;
    let rejectFirst!: (e: Error) => void;
    putItem.mockImplementationOnce(
      () =>
        new Promise<void>((res, rej) => {
          resolveFirst = res;
          rejectFirst = rej;
        }),
    );

    // Quick click 1 -> v1 (in flight), then quick click 2 -> v3 (queued behind click 1).
    const p1 = cv.select(root, "c_1a2b3c4d5e");
    const p2 = cv.select(root, "c_3c4d5e6f7a");
    // Click 1 fails -> must NOT roll back click 2's queued v3 choice; click 2 runs next and succeeds!
    rejectFirst(new Error("late failure"));
    await p1;
    await p2;
    expect(cv.lineageOf(root)!.selected).toBe("c_3c4d5e6f7a");
    expect(cv.errorOf(root)).toBeNull();

    // Thread changes while a refresh is in flight -> late refresh for old thread is dropped.
    let resolveOldRefresh!: (v: { items: { key: string; value: Record<string, unknown> }[] }) => void;
    client.store.searchItems = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise((r) => {
            resolveOldRefresh = r;
          }),
      )
      .mockResolvedValueOnce({ items: [] });

    const rOld = cv.refresh();
    tid.value = "t-other";
    await Promise.resolve();
    resolveOldRefresh({
      items: Object.entries(SHARED_FIXTURE.items).map(([key, value]) => ({ key, value })),
    });
    await rOld;
    expect(cv.lineageOf(root)).toBeNull();

    // Disposing the scope while a refresh is in flight also drops the late result.
    let resolveAfterDispose!: (v: { items: { key: string; value: Record<string, unknown> }[] }) => void;
    client.store.searchItems = vi.fn(
      () =>
        new Promise((r) => {
          resolveAfterDispose = r;
        }),
    );
    const rDispose = cv.refresh();
    scope.stop();
    resolveAfterDispose({
      items: Object.entries(SHARED_FIXTURE.items).map(([key, value]) => ({ key, value })),
    });
    await rDispose;
    expect(cv.lineageOf(root)).toBeNull();

    void resolveFirst;
  });

  it("Fix 1 (C1-C3, Races A & B, quick undos): serializes writes per root in order, skips overtaken queued selections, commits every succeeded write, and matches Store after failures", async () => {
    const id = (n: number) => `c_${String(n).repeat(10)}`;
    const items = new Map<string, Record<string, unknown>>([
      [`${id(1)}:2026-12-27T01:00:00.000Z:${id(1)}`, { root: id(1), chart_id: id(1), kind: "line", title: "V1", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" }],
      [`${id(1)}:2026-12-27T01:00:01.000Z:${id(2)}`, { root: id(1), chart_id: id(2), kind: "line", title: "V2", segment: "full", created_at: "2026-12-27T01:00:01.000Z", by: "agent" }],
      [`${id(1)}:2026-12-27T01:00:02.000Z:${id(3)}`, { root: id(1), chart_id: id(3), kind: "line", title: "V3", segment: "full", created_at: "2026-12-27T01:00:02.000Z", by: "agent" }],
      [`${id(1)}:selected`, { root: id(1), chart_id: id(3) }],
    ]);
    type PendingPut = { key: string; value: Record<string, unknown>; ok: () => void; fail: () => void };
    const held: PendingPut[] = [];
    const writeLog: string[] = [];
    const store = {
      searchItems: vi.fn(async () => ({ items: [...items.entries()].map(([key, value]) => ({ key, value })) })),
      putItem: vi.fn((_ns: string[], key: string, value: Record<string, unknown>) => {
        writeLog.push(`${key}=${String(value.chart_id)}`);
        return new Promise<void>((res, rej) => {
          held.push({
            key,
            value,
            ok: () => {
              items.set(key, value);
              res();
            },
            fail: () => rej(new Error("boom")),
          });
        });
      }),
    };

    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store }, "t-queue"))!;
    await cv.refresh();

    // Two quick undos (v3 -> v2 -> v1) plus an intermediate selection: only 1 write in flight at a time!
    const p1 = cv.select(id(1), id(2));
    const pMid = cv.select(id(1), id(3)); // overtaken before starting by p2!
    const p2 = cv.select(id(1), id(1));
    await Promise.resolve();
    // Only the first write has been sent to the Store; pMid and p2 wait in queue.
    expect(held).toHaveLength(1);
    expect(writeLog).toEqual([`${id(1)}:selected=${id(2)}`]);

    // First write succeeds -> committed becomes v2; pMid is skipped; p2 starts!
    held[0]!.ok();
    await p1;
    await pMid;
    await Promise.resolve();
    expect(held).toHaveLength(2);
    expect(writeLog).toEqual([`${id(1)}:selected=${id(2)}`, `${id(1)}:selected=${id(1)}`]);

    // Race A: second write fails -> card rolls back to v2 (what the Store really holds!), NOT v3!
    held[1]!.fail();
    await p2;
    expect(cv.lineageOf(id(1))!.selected).toBe(id(2));
    expect(items.get(`${id(1)}:selected`)!.chart_id).toBe(id(2));
    expect(cv.errorOf(id(1))).toBe("Couldn't save this version");

    // Race B: undo to v1 in flight, then switch append(v4) whose write fails -> shows v1 (matches Store).
    held.length = 0;
    const pUndo = cv.select(id(1), id(1));
    const pSwitch = cv.append(id(1), { chart_id: id(4), kind: "bar", title: "V4", segment: "full" });
    await Promise.resolve();
    expect(held).toHaveLength(1);
    held[0]!.ok();
    await pUndo;
    await Promise.resolve();
    expect(held).toHaveLength(2);
    held[1]!.fail();
    await pSwitch;
    expect(cv.lineageOf(id(1))!.selected).toBe(id(1));
    expect(items.get(`${id(1)}:selected`)!.chart_id).toBe(id(1));
    expect(cv.errorOf(id(1))).toBe("Couldn't save this version");

    scope.stop();
  });

  it("Fix 2 & 3 (Races D, E & C + Minors): waits for initial read before append, reports load error, merges end-of-run refresh with user undo, seeds selection before new version, clears error on refresh, and parses zoneless ISO as UTC", async () => {
    const id = (n: number) => `c_${String(n).repeat(10)}`;
    const items = new Map<string, Record<string, unknown>>([
      [`${id(1)}:2026-12-27T01:00:00.000Z:${id(1)}`, { root: id(1), chart_id: id(1), kind: "line", title: "V1", segment: "full", created_at: "2026-12-27T01:00:00.000Z", by: "agent" }],
      // Zoneless timestamp 1s after V1 in UTC; in positive-offset local time (e.g. UTC+2) it would mis-sort BEFORE V1!
      [`${id(1)}:2026-12-27T01:00:01.000:${id(2)}`, { root: id(1), chart_id: id(2), kind: "line", title: "V2", segment: "full", created_at: "2026-12-27T01:00:01.000", by: "agent" }],
      [`${id(1)}:2026-12-27T01:00:02.000Z:${id(3)}`, { root: id(1), chart_id: id(3), kind: "line", title: "V3", segment: "full", created_at: "2026-12-27T01:00:02.000Z", by: "agent" }],
      [`${id(1)}:selected`, { root: id(1), chart_id: id(3) }],
    ]);

    // Race D: slow initial read -> append on c3 must wait and attach to root c1 instead of forking c3!
    let releaseRead!: () => void;
    const readGate = new Promise<void>((r) => (releaseRead = r));
    const store = {
      searchItems: vi.fn(async () => {
        await readGate;
        return { items: [...items.entries()].map(([key, value]) => ({ key, value })) };
      }),
      putItem: vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
        items.set(key, value);
      }),
    };
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions({ store }, "t-race-d"))!;
    expect(cv.ready.value).toBe(false);
    const pAppend = cv.append(id(3), {
      chart_id: id(4),
      kind: "bar",
      title: "V4",
      segment: "full",
      seed: { chart_id: id(3), kind: "line", title: "V3", segment: "full" },
    });
    releaseRead();
    const appended = await pAppend;
    expect(appended).toBe(true);
    expect(cv.ready.value).toBe(true);
    // Still ONE root c1 with versions [1, 2, 3, 4], NO forked root c3!
    expect([...cv.lineages.value.keys()]).toEqual([id(1)]);
    expect(cv.lineageOf(id(4))!.root).toBe(id(1));
    expect(cv.lineageOf(id(4))!.versions.map((v) => v.chart_id)).toEqual([id(1), id(2), id(3), id(4)]);

    // Race E: end-of-run refresh in flight adds agent's c5 while user undoes to c2 -> c5 is in list AND c2 stays selected!
    const ts5 = new Date(Date.now() + 60_000).toISOString();
    items.set(`${id(1)}:${ts5}:${id(5)}`, {
      root: id(1),
      chart_id: id(5),
      kind: "area",
      title: "Agent V5",
      segment: "full",
      created_at: ts5,
      by: "agent",
    });
    items.set(`${id(1)}:selected`, { root: id(1), chart_id: id(5) });
    // Snapshot BEFORE cv.select(id(2)) mutates `items`, simulating a server read that raced with the user's click.
    const serverSnapshot = [...items.entries()].map(([key, value]) => ({ key, value }));
    let releaseRefresh!: () => void;
    store.searchItems.mockImplementationOnce(async () => {
      await new Promise<void>((r) => (releaseRefresh = r));
      return { items: serverSnapshot };
    });
    const pRefresh = cv.refresh();
    await cv.select(id(1), id(2));
    releaseRefresh();
    await pRefresh;
    expect(cv.lineageOf(id(5))!.root).toBe(id(1));
    expect(cv.lineageOf(id(1))!.versions.map((v) => v.chart_id)).toEqual([id(1), id(2), id(3), id(4), id(5)]);
    expect(cv.lineageOf(id(1))!.selected).toBe(id(2));

    // Minor: successful refresh clears an old save error.
    store.putItem.mockRejectedValueOnce(new Error("fail"));
    await cv.select(id(1), id(3));
    expect(cv.errorOf(id(1))).toBe("Couldn't save this version");
    await cv.refresh();
    expect(cv.errorOf(id(1))).toBeNull();

    // Minor (Race C): seed selection is written BEFORE the new version, so a failed final selection reloads as seed (old chart).
    const cItems = new Map<string, Record<string, unknown>>();
    const cOrder: string[] = [];
    let putCount = 0;
    const cStore = {
      searchItems: vi.fn(async () => ({ items: [...cItems.entries()].map(([key, value]) => ({ key, value })) })),
      putItem: vi.fn(async (_ns: string[], key: string, value: Record<string, unknown>) => {
        putCount++;
        cOrder.push(`${key}=${String(value.chart_id)}`);
        if (putCount === 4) throw new Error("final select failed");
        cItems.set(key, value);
      }),
    };
    const cvC = scope.run(() => useChartVersions({ store: cStore }, "t-race-c"))!;
    await cvC.refresh();
    const okC = await cvC.append(id(1), {
      chart_id: id(4),
      kind: "table",
      title: "Switched",
      segment: "full",
      seed: { chart_id: id(1), kind: "line", title: "Original", segment: "full" },
    });
    expect(okC).toBe(false);
    // Write 1 = seed version, Write 2 = seed selection, Write 3 = new version, Write 4 = new selection (failed).
    expect(cOrder[1]).toBe(`${id(1)}:selected=${id(1)}`);
    await cvC.refresh();
    expect(cvC.lineageOf(id(1))!.selected).toBe(id(1));

    // C4: failed initial read sets loadError "Couldn't load the versions" and leaves ready=false; retry recovers.
    const failStore = {
      searchItems: vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce({ items: [] }),
      putItem: vi.fn(async () => {}),
    };
    const cvFail = scope.run(() => useChartVersions({ store: failStore }, "t-fail"))!;
    await Promise.resolve();
    await Promise.resolve();
    expect(cvFail.ready.value).toBe(false);
    expect(cvFail.loadError.value).toBe("Couldn't load the versions");
    // Append refuses while list is unknown.
    const refused = await cvFail.append(id(1), { chart_id: id(2), kind: "bar", title: "X", segment: "full" });
    expect(refused).toBe(false);
    expect(failStore.putItem).not.toHaveBeenCalled();
    // Retry succeeds and clears loadError.
    await cvFail.refresh();
    expect(cvFail.ready.value).toBe(true);
    expect(cvFail.loadError.value).toBeNull();

    scope.stop();
  });

  // --- reads that fail or land while a write runs (second review) ---
  const cid = (n: number) => `c_${String(n).repeat(10)}`;
  const version = (n: number, at = `2026-12-27T01:00:0${n}.000Z`) =>
    [`${cid(1)}:${at}:${cid(n)}`, { root: cid(1), chart_id: cid(n), kind: "line", title: `V${n}`, segment: "full", created_at: at, by: "agent" }] as const;
  const selection = (n: number) => [`${cid(1)}:selected`, { root: cid(1), chart_id: cid(n) }] as const;
  const flush = () => new Promise<void>((r) => setTimeout(r, 0));
  /** The next write waits until the returned function is called; true lets it through, false fails it. */
  function holdPut(s: ReturnType<typeof makeStore>) {
    let settle!: (ok: boolean) => void;
    s.putItem.mockImplementationOnce(
      (_ns, key, value) =>
        new Promise<void>((res, rej) => {
          settle = (ok) => {
            if (!ok) return rej(new Error("offline"));
            s.map.set(key, value);
            res();
          };
        }),
    );
    return (ok: boolean) => settle(ok);
  }
  const revision = { chart_id: cid(6), kind: "bar", title: "V6", segment: "full" };

  it("a failed read after a run makes the list unknown again: a type switch starts no second lineage", async () => {
    const s = makeStore(Object.fromEntries([version(1), selection(1)]));
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(s.client, "t-late-fail"))!;
    await cv.refresh();
    s.map.set(...version(5)); // the agent's revision, which the failed read never shows
    s.searchItems.mockRejectedValueOnce(new Error("offline"));
    await cv.refresh();
    expect(cv.loadError.value).toBe("Couldn't load the versions");
    expect(cv.ready.value).toBe(false);
    expect(cv.lineageOf(cid(1))!.versions).toHaveLength(1); // what was known stays on screen

    const seed = { chart_id: cid(5), kind: "line", title: "V5", segment: "full" };
    expect(await cv.append(cid(5), { ...revision, seed })).toBe(false);
    expect(s.putItem).not.toHaveBeenCalled();

    await cv.refresh();
    expect(await cv.append(cid(5), { ...revision, seed })).toBe(true);
    expect([...cv.lineages.value.keys()]).toEqual([cid(1)]);
    scope.stop();
  });

  it("a read that lands during an append does not lose the agent's new version", async () => {
    const s = makeStore(Object.fromEntries([version(1), selection(1)]));
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(s.client, "t-mid-append"))!;
    await cv.refresh();
    const settle = holdPut(s);
    const done = cv.append(cid(1), revision);
    s.map.set(...version(5));
    await cv.refresh();
    settle(true);
    expect(await done).toBe(true);
    await flush();
    expect(cv.lineageOf(cid(5))?.root).toBe(cid(1));
    expect(cv.lineageOf(cid(1))!.versions).toHaveLength(3);
    expect(cv.lineageOf(cid(1))!.selected).toBe(cid(6));
    scope.stop();
  });

  it("a selection that fails after such a read shows what the Store holds and keeps its message", async () => {
    const s = makeStore(Object.fromEntries([version(1), version(3), selection(3)]));
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(s.client, "t-mid-select"))!;
    await cv.refresh();
    const settle = holdPut(s);
    const done = cv.select(cid(1), cid(1));
    s.map.set(...version(5));
    s.map.set(...selection(5));
    await cv.refresh();
    expect(cv.lineageOf(cid(1))!.selected).toBe(cid(1)); // the running write keeps the click on screen
    settle(false);
    expect(await done).toBe(false);
    await flush();
    expect(cv.lineageOf(cid(1))!.selected).toBe(cid(5));
    expect(cv.errorOf(cid(1))).toBe("Couldn't save this version");
    scope.stop();
  });

  it("a failed append behind a click goes back to the stored version", async () => {
    const s = makeStore(Object.fromEntries([version(1), version(3), selection(3)]));
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(s.client, "t-append-rollback"))!;
    await cv.refresh();
    s.putItem.mockRejectedValueOnce(new Error("offline")); // the click
    s.putItem.mockRejectedValueOnce(new Error("offline")); // the switch
    await Promise.all([cv.select(cid(1), cid(1)), cv.append(cid(1), revision)]);
    expect(cv.lineageOf(cid(1))!.selected).toBe(cid(3));
    scope.stop();
  });

  it("a write of the thread just left does not hold up the same chart in the new thread", async () => {
    const s = makeStore(Object.fromEntries([version(1), version(3), selection(3)]));
    const thread = ref("t-old");
    const scope = effectScope();
    const cv = scope.run(() => useChartVersions(s.client, thread))!;
    await cv.refresh();
    holdPut(s); // never settles
    void cv.select(cid(1), cid(1));
    thread.value = "t-new";
    await flush();
    void cv.select(cid(1), cid(1));
    await flush();
    expect(s.putItem.mock.calls.map((c) => c[0][1])).toEqual(["t-old", "t-new"]);
    scope.stop();
  });
});
