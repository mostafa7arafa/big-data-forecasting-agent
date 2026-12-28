// Chart version history in the Agent Server Store (V1 Task 9).
// Mirrors src/analyst/charts/versions.py and tests/fixtures/chart_versions.json:
// - Namespace: ["charts", threadId]
// - Version items: key "<root>:<created_at ISO>:<chart_id>", value
//   { root, chart_id, kind, title, segment, created_at, by }
// - Selection items: key "<root>:selected", value { root, chart_id }
// Order, root and id always come from item.value (never from splitting keys), malformed
// or future items are skipped, zoneless timestamps parse as UTC like Python, repeated
// chart ids keep their first (oldest) place, writes per lineage are serialized in one
// queue (skipping overtaken selections before they start and recording every succeeded
// write in `committed`), and late responses never touch a new thread or disposed scope.
import {
  getCurrentScope,
  onScopeDispose,
  readonly,
  ref,
  shallowRef,
  toValue,
  watch,
  type MaybeRefOrGetter,
  type Ref,
} from "vue";

export type VersionBy = "agent" | "user";

export type ChartVersionItem = {
  root: string;
  chart_id: string;
  kind: string;
  title: string;
  segment: string;
  created_at: string;
  by: VersionBy;
};

export type ChartLineage = {
  root: string;
  versions: ChartVersionItem[];
  selected: string;
};

export type AppendChartInput = {
  chart_id: string;
  kind: string;
  title: string;
  segment: string;
  by?: VersionBy;
  /** Seed v1 when switching a chart that has no Store record yet. */
  seed?: {
    chart_id: string;
    kind: string;
    title: string;
    segment: string;
    by?: VersionBy;
  };
};

export type StoreSearchItem = {
  key: string;
  value: Record<string, unknown>;
  updated_at?: string;
};

export type ChartVersionsStore = {
  searchItems(
    namespacePrefix: string[],
    options?: { limit?: number; offset?: number },
  ): Promise<{ items: StoreSearchItem[] }>;
  putItem(namespace: string[], key: string, value: Record<string, unknown>): Promise<void>;
};

export type ChartVersionsClient = {
  store?: ChartVersionsStore | null;
};

export const SAVE_VERSION_ERROR = "Couldn't save this version";
export const LOAD_VERSIONS_ERROR = "Couldn't load the versions";

const CHARTS_NAMESPACE = "charts";
const PAGE_SIZE = 500;
const MAX_ITEMS = 5_000;
const FUTURE_TOLERANCE_MS = 86_400_000; // 1 day, matching versions.py
const CHART_ID_RE = /^c_[0-9a-f]{10}$/;
const HAS_TZ_RE = /(?:[zZ]|[+-]\d{2}:?\d{2})$/;
const DATE_ONLY_RE = /^\d{4}-\d{2}-\d{2}$/;
const VERSION_KEYS = ["kind", "title", "segment", "created_at", "by"] as const;

type QueueTask = {
  kind: "select" | "append";
  gen: number;
  run: (hasLaterSelect: () => boolean) => Promise<boolean>;
  resolve: (ok: boolean) => void;
};

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isChartId(v: unknown): v is string {
  return typeof v === "string" && CHART_ID_RE.test(v);
}

/** Parse ISO timestamp as UTC when no timezone offset is present (matching Python versions.py). */
function parseCreatedMs(value: string): number | null {
  if (!value || !/\d{4}-\d{2}-\d{2}/.test(value)) return null;
  const trimmed = value.trim();
  const normalized = DATE_ONLY_RE.test(trimmed)
    ? `${trimmed}T00:00:00Z`
    : HAS_TZ_RE.test(trimmed)
      ? trimmed
      : `${trimmed}Z`;
  const ms = Date.parse(normalized);
  if (!Number.isFinite(ms)) return null;
  if (ms > Date.now() + FUTURE_TOLERANCE_MS) return null;
  return ms;
}

function parseVersionItem(value: unknown): ChartVersionItem | null {
  if (!isRecord(value)) return null;
  const { root, chart_id, kind, title, segment, created_at, by } = value;
  if (!isChartId(root) || !isChartId(chart_id)) return null;
  if (
    typeof kind !== "string" ||
    typeof title !== "string" ||
    typeof segment !== "string" ||
    typeof created_at !== "string"
  ) {
    return null;
  }
  if (by !== "agent" && by !== "user") return null;
  if (parseCreatedMs(created_at) === null) return null;
  return { root, chart_id, kind, title, segment, created_at, by };
}

function parseSelection(value: unknown): { root: string; chart_id: string } | null {
  if (!isRecord(value)) return null;
  for (const key of VERSION_KEYS) {
    if (key in value) return null;
  }
  const { root, chart_id } = value;
  if (!isChartId(root) || !isChartId(chart_id)) return null;
  return { root, chart_id };
}

function sortAndDedupeVersions(raw: ChartVersionItem[]): ChartVersionItem[] {
  const copy = [...raw];
  copy.sort((a, b) => {
    const am = parseCreatedMs(a.created_at) ?? 0;
    const bm = parseCreatedMs(b.created_at) ?? 0;
    if (am !== bm) return am - bm;
    return a.chart_id < b.chart_id ? -1 : a.chart_id > b.chart_id ? 1 : 0;
  });
  // First (oldest) occurrence of each chart_id counts (M5 / Decided point 1).
  const seen = new Set<string>();
  const ordered: ChartVersionItem[] = [];
  for (const v of copy) {
    if (seen.has(v.chart_id)) continue;
    seen.add(v.chart_id);
    ordered.push(v);
  }
  return ordered;
}

function buildLineages(items: StoreSearchItem[]): Map<string, ChartLineage> {
  const versionsByRoot = new Map<string, ChartVersionItem[]>();
  const selectionByRoot = new Map<string, string>();

  for (const item of items) {
    const rec = parseVersionItem(item.value);
    if (rec) {
      let list = versionsByRoot.get(rec.root);
      if (!list) {
        list = [];
        versionsByRoot.set(rec.root, list);
      }
      list.push(rec);
      continue;
    }
    const sel = parseSelection(item.value);
    if (sel) {
      selectionByRoot.set(sel.root, sel.chart_id);
    }
  }

  const out = new Map<string, ChartLineage>();
  const roots = [...versionsByRoot.keys()].sort();
  for (const root of roots) {
    const ordered = sortAndDedupeVersions(versionsByRoot.get(root)!);
    if (ordered.length === 0) continue;
    const ids = new Set(ordered.map((v) => v.chart_id));
    const saved = selectionByRoot.get(root);
    const selected = saved && ids.has(saved) ? saved : ordered[ordered.length - 1]!.chart_id;
    out.set(root, { root, versions: ordered, selected });
  }
  return out;
}

/** Merge server-read versions with a locally written lineage, preserving new versions AND the user's selection. */
function mergeLineage(fresh: ChartLineage | undefined, local: ChartLineage | undefined): ChartLineage | undefined {
  if (!fresh) return local;
  if (!local) return fresh;
  const versions = sortAndDedupeVersions([...fresh.versions, ...local.versions]);
  const ids = new Set(versions.map((v) => v.chart_id));
  const selected = ids.has(local.selected) ? local.selected : fresh.selected;
  return { root: local.root, versions, selected };
}

function nextCreatedIso(afterIso: string | null): string {
  const afterMs = afterIso ? parseCreatedMs(afterIso) : null;
  let ms = Date.now();
  if (afterMs !== null && ms <= afterMs) ms = afterMs + 1;
  return new Date(ms).toISOString();
}

export function versionNumberOf(lineage: ChartLineage | null, chartId: string): number | null {
  if (!lineage) return null;
  const idx = lineage.versions.findIndex((v) => v.chart_id === chartId);
  return idx >= 0 ? idx + 1 : null;
}

export type ChartVersionsApi = ReturnType<typeof useChartVersions>;

export function useChartVersions(
  client: ChartVersionsClient | null | undefined,
  threadId: MaybeRefOrGetter<string | null | undefined>,
) {
  const lineages = shallowRef<Map<string, ChartLineage>>(new Map());
  const committed = new Map<string, ChartLineage>();
  const errors = shallowRef<Map<string, string>>(new Map());
  const loading = ref(false);
  const ready = ref(false);
  const loadError = ref<string | null>(null);

  let alive = true;
  let threadGen = 0;
  let refreshSeq = 0;
  let activeRefresh: Promise<void> | null = null;
  /** Reads that reached the list; a write that sees this change ran on an older copy. */
  let readsLanded = 0;
  const writeEpoch = new Map<string, number>();
  // Keyed by thread and root: chart ids come from the content, so two threads can share a root.
  const queues = new Map<string, QueueTask[]>();
  const runningRoots = new Set<string>();

  function dropWaitingQueues(): void {
    for (const q of queues.values()) {
      while (q.length > 0) q.shift()!.resolve(false);
    }
    queues.clear();
  }

  if (getCurrentScope()) {
    onScopeDispose(() => {
      alive = false;
      threadGen++;
      refreshSeq++;
      dropWaitingQueues();
    });
  }

  function currentThreadId(): string | null {
    const id = toValue(threadId);
    return typeof id === "string" && id.length > 0 ? id : null;
  }

  function setError(root: string, message: string | null): void {
    const next = new Map(errors.value);
    if (message) next.set(root, message);
    else next.delete(root);
    errors.value = next;
  }

  function setLineage(root: string, value: ChartLineage | undefined): void {
    const next = new Map(lineages.value);
    if (value) next.set(root, value);
    else next.delete(root);
    lineages.value = next;
  }

  function queueKey(root: string): string {
    return `${currentThreadId() ?? ""}/${root}`;
  }

  function hasPendingQueue(root: string): boolean {
    return (queues.get(queueKey(root))?.length ?? 0) > 0;
  }

  function enqueue(
    root: string,
    kind: "select" | "append",
    gen: number,
    run: (hasLaterSelect: () => boolean) => Promise<boolean>,
  ): Promise<boolean> {
    writeEpoch.set(root, (writeEpoch.get(root) ?? 0) + 1);
    const key = queueKey(root);
    return new Promise<boolean>((resolve) => {
      let q = queues.get(key);
      if (!q) {
        q = [];
        queues.set(key, q);
      }
      q.push({ kind, gen, run, resolve });
      if (!runningRoots.has(key)) {
        void drainQueue(key);
      }
    });
  }

  async function drainQueue(key: string): Promise<void> {
    runningRoots.add(key);
    const landedBefore = readsLanded;
    try {
      while (true) {
        const q = queues.get(key);
        if (!q || q.length === 0) break;
        const task = q.shift()!;
        if (!alive || task.gen !== threadGen) {
          task.resolve(false);
          continue;
        }
        const hasLaterSelect = () => q.some((t) => t.kind === "select" && t.gen === task.gen);
        let ok = false;
        try {
          ok = await task.run(hasLaterSelect);
        } catch {
          ok = false;
        }
        task.resolve(ok);
      }
    } finally {
      runningRoots.delete(key);
      if ((queues.get(key)?.length ?? 0) === 0) queues.delete(key);
    }
    // A read landed while these writes ran on the list from before it: read once more.
    if (alive && readsLanded !== landedBefore) void refresh({ keepErrors: true });
  }

  function lineageOf(chartId: string): ChartLineage | null {
    let best: ChartLineage | null = null;
    let bestMs = -Infinity;
    let bestRoot = "";
    for (const lin of lineages.value.values()) {
      for (const v of lin.versions) {
        if (v.chart_id !== chartId) continue;
        const ms = parseCreatedMs(v.created_at) ?? 0;
        if (!best || ms > bestMs || (ms === bestMs && lin.root > bestRoot)) {
          best = lin;
          bestMs = ms;
          bestRoot = lin.root;
        }
      }
    }
    return best;
  }

  function errorOf(root: string): string | null {
    return errors.value.get(root) ?? null;
  }

  function clearError(root: string): void {
    setError(root, null);
  }

  function refresh(opts: { keepErrors?: boolean } = {}): Promise<void> {
    const tid = currentThreadId();
    const store = client?.store;
    if (!tid || !store) {
      committed.clear();
      lineages.value = new Map();
      errors.value = new Map();
      loading.value = false;
      ready.value = false;
      loadError.value = null;
      return Promise.resolve();
    }
    const gen = threadGen;
    const seq = ++refreshSeq;
    const epochSnap = new Map(writeEpoch);
    loading.value = true;
    loadError.value = null;

    let p: Promise<void> | null = null;
    p = (async () => {
      try {
        const namespace = [CHARTS_NAMESPACE, tid];
        const items: StoreSearchItem[] = [];
        const seenKeys = new Set<string>();
        let offset = 0;
        let raw = 0;
        while (true) {
          const res = await store.searchItems(namespace, { limit: PAGE_SIZE, offset });
          if (!alive || gen !== threadGen || seq !== refreshSeq) return;
          const page = Array.isArray(res?.items) ? res.items : [];
          if (page.length === 0) break;
          raw += page.length;
          for (const item of page) {
            if (!item || typeof item.key !== "string" || seenKeys.has(item.key)) continue;
            seenKeys.add(item.key);
            items.push(item);
          }
          if (page.length < PAGE_SIZE || raw >= MAX_ITEMS) break;
          offset += page.length;
        }
        if (!alive || gen !== threadGen || seq !== refreshSeq) return;

        const fresh = buildLineages(items);
        const merged = new Map<string, ChartLineage>();
        const nextCommitted = new Map<string, ChartLineage>();
        const nextErrors = new Map<string, string>();

        const allRoots = new Set([...fresh.keys(), ...lineages.value.keys()]);
        for (const root of allRoots) {
          const wroteDuringRefresh =
            (writeEpoch.get(root) ?? 0) !== (epochSnap.get(root) ?? 0) || runningRoots.has(queueKey(root)) || hasPendingQueue(root);
          if (wroteDuringRefresh) {
            // Merge new server versions while keeping the user's later selection (Important 2 / Race E).
            const mergedLive = mergeLineage(fresh.get(root), lineages.value.get(root));
            if (mergedLive) merged.set(root, mergedLive);
            const mergedCom = mergeLineage(fresh.get(root), committed.get(root));
            if (mergedCom) nextCommitted.set(root, mergedCom);
            const curErr = errors.value.get(root);
            if (curErr) nextErrors.set(root, curErr);
          } else {
            const f = fresh.get(root);
            if (f) {
              merged.set(root, f);
              nextCommitted.set(root, f);
            }
          }
        }
        committed.clear();
        for (const [k, v] of nextCommitted) committed.set(k, v);
        lineages.value = merged;
        // A successful read clears old save errors on idle roots (Minor).
        if (!opts.keepErrors) errors.value = nextErrors;
        readsLanded++;
        ready.value = true;
        loadError.value = null;
      } catch {
        if (!alive || gen !== threadGen || seq !== refreshSeq) return;
        // The list may miss versions now: no switch may start a lineage from it.
        ready.value = false;
        loadError.value = LOAD_VERSIONS_ERROR;
      } finally {
        if (alive && gen === threadGen && seq === refreshSeq) {
          loading.value = false;
        }
        if (activeRefresh === p) activeRefresh = null;
      }
    })();

    activeRefresh = p;
    return p;
  }

  function select(root: string, chartId: string): Promise<boolean> {
    const tid = currentThreadId();
    const store = client?.store;
    const current = lineages.value.get(root);
    if (!tid || !store || !current) return Promise.resolve(false);
    if (!current.versions.some((v) => v.chart_id === chartId)) return Promise.resolve(false);

    const gen = threadGen;
    if (!committed.has(root)) committed.set(root, current);
    setError(root, null);
    setLineage(root, { ...current, selected: chartId });

    return enqueue(root, "select", gen, async (hasLaterSelect) => {
      // A selection overtaken before it even starts is skipped (C1-C3).
      if (hasLaterSelect()) return false;
      try {
        await store.putItem([CHARTS_NAMESPACE, tid], `${root}:selected`, { root, chart_id: chartId });
        if (!alive || gen !== threadGen) return false;
        // Record every succeeded write in committed, even if another write is queued behind it.
        const base = committed.get(root) ?? lineages.value.get(root) ?? current;
        const nextCommitted: ChartLineage = { ...base, selected: chartId };
        committed.set(root, nextCommitted);
        if (!hasPendingQueue(root)) {
          setLineage(root, nextCommitted);
          setError(root, null);
        }
        return true;
      } catch {
        if (!alive || gen !== threadGen) return false;
        if (!hasPendingQueue(root)) {
          setLineage(root, committed.get(root));
          setError(root, SAVE_VERSION_ERROR);
        }
        return false;
      }
    });
  }

  async function append(root: string, chart: AppendChartInput): Promise<boolean> {
    const tid = currentThreadId();
    const store = client?.store;
    if (!tid || !store) return false;
    const gen = threadGen;

    // Never start a new lineage while the list for this thread is unknown (Important 1 / Race D).
    if (!ready.value) {
      if (activeRefresh) await activeRefresh;
      if (!alive || gen !== threadGen) return false;
      if (!ready.value) {
        setError(root, SAVE_VERSION_ERROR);
        return false;
      }
    }

    // Re-resolve against the loaded lineages so revising a non-root version never forks.
    const existingByChart = lineageOf(chart.seed?.chart_id ?? root) ?? lineages.value.get(root) ?? null;
    const targetRoot = existingByChart ? existingByChart.root : root;

    return enqueue(targetRoot, "append", gen, async () => {
      const existing = committed.get(targetRoot) ?? lineages.value.get(targetRoot) ?? null;
      if (existing && !committed.has(targetRoot)) committed.set(targetRoot, existing);
      const namespace = [CHARTS_NAMESPACE, tid];
      const alreadyInLineage = existing?.versions.some((v) => v.chart_id === chart.chart_id) ?? false;
      let curCommitted: ChartLineage | null = existing;

      try {
        if (!alreadyInLineage) {
          let lastCreated = curCommitted?.versions.at(-1)?.created_at ?? null;
          if (!curCommitted && chart.seed && chart.seed.chart_id !== chart.chart_id) {
            const seedCreated = nextCreatedIso(lastCreated);
            const seedItem: ChartVersionItem = {
              root: targetRoot,
              chart_id: chart.seed.chart_id,
              kind: chart.seed.kind,
              title: chart.seed.title,
              segment: chart.seed.segment,
              created_at: seedCreated,
              by: chart.seed.by ?? "agent",
            };
            await store.putItem(namespace, `${targetRoot}:${seedCreated}:${seedItem.chart_id}`, seedItem);
            if (!alive || gen !== threadGen) return false;
            curCommitted = { root: targetRoot, versions: [seedItem], selected: seedItem.chart_id };
            committed.set(targetRoot, curCommitted);

            // Write seed selection BEFORE the new version so a failed final selection reloads as the old chart (Race C).
            await store.putItem(namespace, `${targetRoot}:selected`, { root: targetRoot, chart_id: seedItem.chart_id });
            if (!alive || gen !== threadGen) return false;
            lastCreated = seedCreated;
          }

          const createdAt = nextCreatedIso(lastCreated);
          const item: ChartVersionItem = {
            root: targetRoot,
            chart_id: chart.chart_id,
            kind: chart.kind,
            title: chart.title,
            segment: chart.segment,
            created_at: createdAt,
            by: chart.by ?? "user",
          };
          await store.putItem(namespace, `${targetRoot}:${createdAt}:${item.chart_id}`, item);
          if (!alive || gen !== threadGen) return false;
          const prevVersions = curCommitted ? curCommitted.versions : [];
          curCommitted = {
            root: targetRoot,
            versions: [...prevVersions, item],
            selected: curCommitted ? curCommitted.selected : item.chart_id,
          };
          committed.set(targetRoot, curCommitted);
        }

        await store.putItem(namespace, `${targetRoot}:selected`, { root: targetRoot, chart_id: chart.chart_id });
        if (!alive || gen !== threadGen) return false;
        curCommitted = {
          root: targetRoot,
          versions: curCommitted ? curCommitted.versions : [],
          selected: chart.chart_id,
        };
        committed.set(targetRoot, curCommitted);

        if (!hasPendingQueue(targetRoot)) {
          setLineage(targetRoot, curCommitted);
          setError(targetRoot, null);
        }
        return true;
      } catch {
        if (!alive || gen !== threadGen) return false;
        if (!hasPendingQueue(targetRoot)) {
          setLineage(targetRoot, committed.get(targetRoot));
          setError(targetRoot, SAVE_VERSION_ERROR);
        }
        return false;
      }
    });
  }

  watch(
    () => currentThreadId(),
    (nextId, prevId) => {
      if (nextId === prevId) return;
      threadGen++;
      refreshSeq++;
      activeRefresh = null;
      dropWaitingQueues();
      writeEpoch.clear();
      committed.clear();
      lineages.value = new Map();
      errors.value = new Map();
      ready.value = false;
      loadError.value = null;
      if (nextId) void refresh();
    },
    { immediate: true },
  );

  return {
    lineages: readonly(lineages) as Readonly<Ref<ReadonlyMap<string, ChartLineage>>>,
    loading: readonly(loading),
    ready: readonly(ready),
    loadError: readonly(loadError),
    errors: readonly(errors) as Readonly<Ref<ReadonlyMap<string, string>>>,
    lineageOf,
    errorOf,
    clearError,
    select,
    append,
    refresh,
  };
}
