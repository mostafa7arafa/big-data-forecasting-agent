<script setup lang="ts">
// Survey Sheet data table renderer (V1 Task 8).
// Built on @tanstack/vue-table v9 (manual server-side sorting) and @tanstack/vue-virtual
// (fixed-height sticky-header scroll body, max 420px). Every header, unit and cell is
// rendered strictly as a text node. Extra pages are released when far off screen while
// sort and scroll position stay in CHART_MEMORY and reload sequentially on return.
import {
  rowSortingFeature,
  tableFeatures,
  useTable,
  type ColumnDef,
  type SortingState,
  type Updater,
} from "@tanstack/vue-table";
import { useVirtualizer } from "@tanstack/vue-virtual";
import { computed, inject, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch, watchEffect } from "vue";
import { CHART_MEMORY } from "../../../composables/useUplot";
import { scrollParent } from "../../../composables/useFreeze";
import { ApiError, api } from "../../../lib/api";
import type { TableCell, TableColumn, TableData } from "../../../lib/payload";
import {
  computeColumnWidths,
  formatTableCellWithTitle,
  isNumericColumn,
  updateYearStates,
  type FormattedCell,
  type YearState,
} from "../../../lib/tableFormat";

export type TableSort = { column: string; desc: boolean } | null;

type SavedTableState = {
  sort: TableSort;
  scrollTop: number;
  scrollLeft: number;
};

const ROW_HEIGHT = 32;
const MAX_BODY_HEIGHT = 420;
const OVERSCAN = 8;
const FETCH_AHEAD_ROWS = 20;
const EVICT_MARGIN_PX = 800;
const MEMORY_KEY = "table:state";

const props = defineProps<{
  data: TableData;
  title?: string;
  dataset?: string;
  segment?: string;
  chartId?: string;
  apiUrl?: string;
  /** Hide the footer CSV link when ChartCard renders it in ChartActions. */
  hideCsv?: boolean;
}>();
const emit = defineEmits<{ drawn: [] }>();

const root = ref<HTMLElement | null>(null);
const scrollEl = ref<HTMLElement | null>(null);
const memory = inject(CHART_MEMORY, null);

const live = computed(() => Boolean(props.dataset && props.segment && props.chartId));
const tableLabel = computed(() => props.title || "Data table");

// --- Core data state: pages map keyed by page index (0..N) ---
const columns = shallowRef<TableColumn[]>(props.data.columns);
const pageSize = ref(props.data.page_size);
const totalRows = ref(props.data.total);
const shownRows = ref(props.data.shown);
const pages = shallowRef<Map<number, TableCell[][]>>(new Map([[props.data.page, props.data.rows]]));

// Flatten contiguous loaded pages starting from 0 into one array for TanStack Table.
const loadedRows = shallowRef<TableCell[][]>([]);
watchEffect(
  () => {
    const map = pages.value;
    if (map.size === 1) {
      loadedRows.value = map.get(0) ?? [...map.values()][0] ?? [];
      return;
    }
    const out: TableCell[][] = [];
    for (let p = 0; map.has(p); p++) {
      const chunk = map.get(p)!;
      for (let i = 0; i < chunk.length; i++) out.push(chunk[i]!);
    }
    loadedRows.value = out;
  },
  { flush: "sync" },
);

const loadedPageCount = () => pages.value.size;

// Year detection and grow-only column widths: updated whenever rows arrive, never shrunk
// while the same chart is shown, and never changed by scrolling over loaded rows.
let yearStates: YearState[] = [];
const yearFlags = shallowRef<boolean[]>([]);
const colWidths = shallowRef<number[]>([]);
let rowFormatCache = new WeakMap<TableCell[], FormattedCell[]>();

function resetColumnMetrics(cols: TableColumn[], initialRows: TableCell[][]): void {
  const res = updateYearStates(null, cols, initialRows);
  yearStates = res.states;
  yearFlags.value = res.flags;
  rowFormatCache = new WeakMap();
  colWidths.value = computeColumnWidths(cols, initialRows, res.flags, undefined, true);
}

function growColumnMetrics(newRows: TableCell[][], includeHeaders = false): void {
  const res = updateYearStates(yearStates, columns.value, newRows);
  yearStates = res.states;
  if (res.flipped) {
    yearFlags.value = res.flags;
    rowFormatCache = new WeakMap();
    // Re-measure all loaded rows when a column flips off year mode (commas add width).
    colWidths.value = computeColumnWidths(columns.value, loadedRows.value, res.flags, colWidths.value, includeHeaders);
    return;
  }
  colWidths.value = computeColumnWidths(columns.value, newRows, yearFlags.value, colWidths.value, includeHeaders);
}

resetColumnMetrics(props.data.columns, props.data.rows);

const totalTableWidth = computed(() => colWidths.value.reduce((a, b) => a + b, 0));

// --- Sorting, paging & restore state with sequence guards ---
const committedSort = ref<TableSort>(null);
const requestedSort = ref<TableSort>(null);
const sorting = ref(false);
const sortError = ref<string | null>(null);
const loadingPage = ref(false);
const pageError = ref<string | null>(null);
const failedPageIndex = ref<number | null>(null);

let chartGen = 0;
let sortSeq = 0;
let pageSeq = 0;
let restoreSeq = 0;
let restoring = false;
let programmaticScroll = false;
let expectedScrollTop = 0;
let offScreen = false;
let alive = true;

const sortingState = computed<SortingState>(() =>
  committedSort.value ? [{ id: committedSort.value.column, desc: committedSort.value.desc }] : [],
);

const features = tableFeatures({ rowSortingFeature });
type TableFeaturesUsed = typeof features;

const columnDefs = shallowRef<ColumnDef<TableFeaturesUsed, TableCell[], unknown>[]>([]);
watchEffect(
  () => {
    const isLive = live.value;
    columnDefs.value = columns.value.map((col, index) => ({
      id: col.name,
      accessorFn: (row: TableCell[]) => row[index],
      header: col.name,
      enableSorting: isLive,
    }));
  },
  { flush: "sync" },
);

const controlledState = shallowRef<{ sorting: SortingState }>({ sorting: [] });
watchEffect(
  () => {
    controlledState.value = { sorting: sortingState.value };
  },
  { flush: "sync" },
);

function nextCycleFrom(current: TableSort, column: string): TableSort {
  if (!current || current.column !== column) return { column, desc: false };
  if (!current.desc) return { column, desc: true };
  return null;
}

function handleSortingChange(updater: Updater<SortingState>): void {
  if (!live.value) return;
  const next = typeof updater === "function" ? updater(sortingState.value) : updater;
  const target: TableSort = next.length > 0 ? { column: next[0]!.id, desc: Boolean(next[0]!.desc) } : null;
  void requestSort(target);
}

const table = useTable<TableFeaturesUsed, TableCell[]>({
  features,
  columns: columnDefs,
  data: loadedRows,
  manualSorting: true,
  enableMultiSort: false,
  enableSortingRemoval: true,
  sortDescFirst: false,
  state: controlledState,
  onSortingChange: handleSortingChange,
});

const headerGroup = computed(() => table.getHeaderGroups()[0]);
const tableRows = computed(() => table.getRowModel().rows);

// --- Virtualizer ---
function observeScrollRect(
  instance: { scrollElement: HTMLElement | null; targetWindow: (Window & typeof globalThis) | null },
  cb: (rect: { width: number; height: number }) => void,
) {
  const el = instance.scrollElement;
  if (!el) return;
  const report = () => {
    cb({
      width: Math.round(el.clientWidth || 640),
      height: Math.round(el.clientHeight || MAX_BODY_HEIGHT),
    });
  };
  report();
  const win = instance.targetWindow;
  if (!win?.ResizeObserver) return () => {};
  const ro = new win.ResizeObserver(report);
  ro.observe(el);
  return () => ro.disconnect();
}

const rowVirtualizer = useVirtualizer(
  computed(() => ({
    count: tableRows.value.length,
    getScrollElement: () => scrollEl.value,
    estimateSize: () => ROW_HEIGHT,
    initialRect: { width: 640, height: MAX_BODY_HEIGHT },
    overscan: OVERSCAN,
    observeElementRect: observeScrollRect,
  })),
);

const virtualRows = computed(() => rowVirtualizer.value.getVirtualItems());
const totalSize = computed(() => rowVirtualizer.value.getTotalSize());
const paddingTop = computed(() => (virtualRows.value.length > 0 ? virtualRows.value[0]!.start : 0));
const paddingBottom = computed(() =>
  virtualRows.value.length > 0 ? Math.max(0, totalSize.value - virtualRows.value[virtualRows.value.length - 1]!.end) : 0,
);

// Format each visible cell once per row (cached per row reference, invalidated on yearFlags/columns change).
function formatRowOnce(row: TableCell[], cols: TableColumn[], years: boolean[]): FormattedCell[] {
  const cached = rowFormatCache.get(row);
  if (cached) return cached;
  const cells = new Array<FormattedCell>(cols.length);
  for (let ci = 0; ci < cols.length; ci++) {
    cells[ci] = formatTableCellWithTitle(row[ci], cols[ci]!, years[ci] ?? false);
  }
  rowFormatCache.set(row, cells);
  return cells;
}

const renderedRows = computed(() => {
  const cols = columns.value;
  const years = yearFlags.value;
  const allRows = tableRows.value;
  return virtualRows.value.map((vRow) => ({
    index: vRow.index,
    cells: formatRowOnce(allRows[vRow.index]!.original, cols, years),
  }));
});

// --- Formatting & header helpers ---
function formatError(err: unknown): string {
  if (err instanceof ApiError) return [err.error, err.hint].filter(Boolean).join(". ");
  return err instanceof Error ? err.message : String(err);
}

function headerTooltip(col: TableColumn): string {
  return col.unit ? `${col.name} (${col.unit})` : col.name;
}

function ariaSortFor(colName: string): "ascending" | "descending" | undefined {
  const s = committedSort.value;
  if (!s || s.column !== colName) return undefined;
  return s.desc ? "descending" : "ascending";
}

function sortGlyph(colName: string): string {
  const s = committedSort.value;
  if (!s || s.column !== colName) return "";
  return s.desc ? "↓" : "↑";
}

// --- Memory persistence & scroll restoration ---
function saveMemory(): void {
  if (!memory || offScreen || restoring) return;
  const el = scrollEl.value;
  const prev = memory.get(MEMORY_KEY) as SavedTableState | undefined;
  memory.set(MEMORY_KEY, {
    sort: committedSort.value ? { ...committedSort.value } : null,
    scrollTop: el ? Math.max(0, Math.round(el.scrollTop)) : (prev?.scrollTop ?? 0),
    scrollLeft: el ? Math.max(0, Math.round(el.scrollLeft)) : (prev?.scrollLeft ?? 0),
  } satisfies SavedTableState);
}

function cancelRestore(): void {
  if (!restoring) return;
  restoreSeq++;
  restoring = false;
}

function applyScroll(top: number | null, left: number | null): void {
  const el = scrollEl.value;
  if (!el) return;
  programmaticScroll = true;
  if (left !== null) el.scrollLeft = left;
  if (top !== null) {
    el.scrollTop = top;
    // Sync virtualizer's cached scrollOffset immediately (browsers fire scroll asynchronously).
    el.dispatchEvent(new Event("scroll"));
  }
  expectedScrollTop = el.scrollTop;
  queueMicrotask(() => {
    programmaticScroll = false;
  });
}

async function restorePosition(target: { top: number; left: number }): Promise<void> {
  const seq = ++restoreSeq;
  const gen = chartGen;
  restoring = true;
  await nextTick();
  if (!alive || gen !== chartGen || seq !== restoreSeq || offScreen) {
    if (seq === restoreSeq) restoring = false;
    return;
  }
  const el = scrollEl.value;
  if (!el) {
    restoring = false;
    return;
  }
  if (target.left > 0) applyScroll(null, target.left);
  expectedScrollTop = el.scrollTop;

  const viewH = el.clientHeight || MAX_BODY_HEIGHT;
  const neededRows = Math.ceil((target.top + viewH) / ROW_HEIGHT);

  while (alive && restoring && !offScreen && gen === chartGen && seq === restoreSeq) {
    if (loadedRows.value.length >= neededRows) break;
    const next = nextUnloadedPage();
    if (next === null || !live.value) break;
    const ok = await fetchPage(next);
    if (!ok || !alive || !restoring || offScreen || gen !== chartGen || seq !== restoreSeq) {
      if (seq === restoreSeq) restoring = false;
      return;
    }
    await nextTick();
    if (scrollEl.value) expectedScrollTop = scrollEl.value.scrollTop;
  }

  if (!alive || !restoring || offScreen || gen !== chartGen || seq !== restoreSeq) {
    if (seq === restoreSeq) restoring = false;
    return;
  }

  await nextTick();
  applyScroll(target.top, target.left);
  restoring = false;
  saveMemory();
  void nextTick(maybeFetchMore);
}

// --- Server-side sorting ---
function onHeaderClick(colName: string, event: MouseEvent): void {
  if (!live.value) return;
  cancelRestore();
  if (sorting.value) {
    // Follow the last click even when requestedSort is null (original order).
    void requestSort(nextCycleFrom(requestedSort.value, colName));
    return;
  }
  const header = headerGroup.value?.headers.find((h) => h.column.id === colName);
  const toggle = header?.column.getToggleSortingHandler();
  if (toggle) toggle(event);
  else void requestSort(nextCycleFrom(committedSort.value, colName));
}

async function requestSort(
  target: TableSort,
  opts?: { restoreScroll?: { top: number; left: number } },
): Promise<void> {
  if (!live.value) return;
  if (!opts?.restoreScroll) cancelRestore();
  const gen = chartGen;
  const seq = ++sortSeq;
  // Cancel any in-flight page fetch for the previous sort and clear stale page errors.
  pageSeq++;
  loadingPage.value = false;
  pageError.value = null;
  failedPageIndex.value = null;
  requestedSort.value = target;
  sorting.value = true;
  sortError.value = null;

  try {
    const res = await api(props.apiUrl ?? "").table(props.dataset!, props.segment!, props.chartId!, {
      page: 0,
      ...(target ? { sort: target.column, desc: target.desc } : {}),
    });
    if (!alive || gen !== chartGen || seq !== sortSeq) return;
    committedSort.value = target;
    requestedSort.value = target;
    sortError.value = null;
    pageError.value = null;
    failedPageIndex.value = null;
    columns.value = res.data.columns;
    pageSize.value = res.data.page_size;
    totalRows.value = res.data.total;
    shownRows.value = res.data.shown;
    pages.value = new Map([[0, res.data.rows]]);
    growColumnMetrics(res.data.rows);
    if (!opts?.restoreScroll) {
      applyScroll(0, null);
      rowVirtualizer.value.scrollToOffset(0);
    }
    sorting.value = false;
    await nextTick();
    if (opts?.restoreScroll && (opts.restoreScroll.top > 0 || opts.restoreScroll.left > 0)) {
      void restorePosition(opts.restoreScroll);
    } else {
      saveMemory();
    }
  } catch (err) {
    if (!alive || gen !== chartGen || seq !== sortSeq) return;
    requestedSort.value = committedSort.value;
    sorting.value = false;
    sortError.value = `Could not sort: ${formatError(err)}`;
    // A failed sort may have cancelled an in-flight page fetch; resume paging if needed.
    void nextTick(maybeFetchMore);
  }
}

// --- Server-side paging ---
function nextUnloadedPage(): number | null {
  if (loadedRows.value.length >= shownRows.value) return null;
  let p = 0;
  while (pages.value.has(p)) p++;
  if (p * pageSize.value >= shownRows.value) return null;
  return p;
}

async function fetchPage(pageIndex: number): Promise<boolean> {
  if (!live.value || sorting.value || loadingPage.value || offScreen) return false;
  if (pages.value.has(pageIndex)) return true;
  const gen = chartGen;
  const seq = ++pageSeq;
  const sortSnap = committedSort.value;
  loadingPage.value = true;
  pageError.value = null;
  failedPageIndex.value = null;

  try {
    const res = await api(props.apiUrl ?? "").table(props.dataset!, props.segment!, props.chartId!, {
      page: pageIndex,
      ...(sortSnap ? { sort: sortSnap.column, desc: sortSnap.desc } : {}),
    });
    if (!alive || gen !== chartGen || seq !== pageSeq) return false;
    if (res.data.rows.length > 0 && !pages.value.has(pageIndex)) {
      const next = new Map(pages.value);
      next.set(pageIndex, res.data.rows);
      pages.value = next;
      growColumnMetrics(res.data.rows);
    }
    totalRows.value = res.data.total;
    shownRows.value = res.data.shown;
    loadingPage.value = false;
    return true;
  } catch (err) {
    if (!alive || gen !== chartGen || seq !== pageSeq) return false;
    loadingPage.value = false;
    failedPageIndex.value = pageIndex;
    pageError.value = `Could not load more rows: ${formatError(err)}`;
    return false;
  }
}

function maybeFetchMore(): void {
  if (!live.value || sorting.value || loadingPage.value || offScreen || restoring || pageError.value) return;
  const next = nextUnloadedPage();
  if (next === null) return;
  const count = tableRows.value.length;
  const vItems = virtualRows.value;
  const lastVisible = vItems.length > 0 ? vItems[vItems.length - 1]!.index : -1;
  const el = scrollEl.value;
  const nearByScroll =
    !!el && el.scrollTop + (el.clientHeight || MAX_BODY_HEIGHT) >= totalSize.value - FETCH_AHEAD_ROWS * ROW_HEIGHT;
  if (lastVisible >= count - FETCH_AHEAD_ROWS || nearByScroll) {
    void fetchPage(next);
  }
}

function retryPage(): void {
  if (sorting.value) return;
  scrollEl.value?.focus();
  const target = failedPageIndex.value ?? nextUnloadedPage();
  pageError.value = null;
  failedPageIndex.value = null;
  if (target !== null) void fetchPage(target);
}

function onUserInput(): void {
  if (restoring) cancelRestore();
}

function onScroll(): void {
  if (offScreen) return;
  if (programmaticScroll) return;
  if (restoring) {
    const el = scrollEl.value;
    if (el && Math.abs(el.scrollTop - expectedScrollTop) > 2) {
      cancelRestore();
      saveMemory();
      maybeFetchMore();
    }
    return;
  }
  saveMemory();
  maybeFetchMore();
}

watch(virtualRows, () => {
  maybeFetchMore();
});

// --- Status text, CSV link and row summary ---
const statusText = computed(() => {
  if (sorting.value) return "Sorting…";
  if (loadingPage.value) return "Loading more rows…";
  return "";
});

const csvHref = computed<string | null>(() => {
  if (!live.value) return null;
  const s = committedSort.value;
  return api(props.apiUrl ?? "").csvUrl(
    props.dataset!,
    props.segment!,
    props.chartId!,
    s ? { sort: s.column, desc: s.desc } : undefined,
  );
});

const rowSummary = computed(() => {
  const shown = shownRows.value;
  const total = totalRows.value;
  if (shown < total) {
    return `first ${shown.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} rows`;
  }
  if (total === 1) return "1 row";
  return `${total.toLocaleString("en-US")} rows`;
});

// --- Reset when chart identity or initial data changes ---
watch(
  () => [props.dataset, props.segment, props.chartId, props.data] as const,
  ([, , , nextData]) => {
    cancelRestore();
    chartGen++;
    sortSeq++;
    pageSeq++;
    committedSort.value = null;
    requestedSort.value = null;
    sorting.value = false;
    sortError.value = null;
    loadingPage.value = false;
    pageError.value = null;
    failedPageIndex.value = null;
    columns.value = nextData.columns;
    pageSize.value = nextData.page_size;
    totalRows.value = nextData.total;
    shownRows.value = nextData.shown;
    pages.value = new Map([[nextData.page, nextData.rows]]);
    resetColumnMetrics(nextData.columns, nextData.rows);
    applyScroll(0, 0);
  },
);

// --- Off-screen page eviction & lifecycle ---
let evictObserver: IntersectionObserver | null = null;

function evictExtraPages(): void {
  if (!offScreen && !restoring) saveMemory();
  cancelRestore();
  offScreen = true;
  pageSeq++;
  loadingPage.value = false;
  pageError.value = null;
  failedPageIndex.value = null;
  if (pages.value.size > 1) {
    const first = pages.value.get(0);
    if (first) pages.value = new Map([[0, first]]);
  }
}

onMounted(() => {
  alive = true;
  const saved = memory?.get(MEMORY_KEY) as SavedTableState | undefined;
  if (saved) {
    if (saved.sort && live.value && columns.value.some((c) => c.name === saved.sort!.column)) {
      void requestSort(saved.sort, { restoreScroll: { top: saved.scrollTop, left: saved.scrollLeft } });
    } else if (saved.scrollTop > 0 || saved.scrollLeft > 0) {
      void restorePosition({ top: saved.scrollTop, left: saved.scrollLeft });
    }
  }
  if (typeof IntersectionObserver !== "undefined" && root.value) {
    evictObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (!entry) return;
        if (!entry.isIntersecting) {
          evictExtraPages();
        } else if (offScreen) {
          offScreen = false;
          const mem = memory?.get(MEMORY_KEY) as SavedTableState | undefined;
          if (mem && (mem.scrollTop > 0 || mem.scrollLeft > 0)) {
            void restorePosition({ top: mem.scrollTop, left: mem.scrollLeft });
          } else {
            void nextTick(maybeFetchMore);
          }
        }
      },
      { root: scrollParent(root.value), rootMargin: `${EVICT_MARGIN_PX}px 0px` },
    );
    evictObserver.observe(root.value);
  }
  if (typeof document !== "undefined") {
    const fonts = (document as Document & { fonts?: FontFaceSet }).fonts;
    if (fonts?.ready && typeof fonts.ready.then === "function") {
      const genAtMount = chartGen;
      void fonts.ready.then(() => {
        if (!alive || genAtMount !== chartGen) return;
        colWidths.value = computeColumnWidths(columns.value, loadedRows.value, yearFlags.value, colWidths.value, true);
      });
    }
  }
  emit("drawn");
});

onBeforeUnmount(() => {
  if (!offScreen && !restoring) saveMemory();
  cancelRestore();
  alive = false;
  chartGen++;
  sortSeq++;
  pageSeq++;
  evictObserver?.disconnect();
  evictObserver = null;
});

defineExpose({
  loadedPageCount,
  currentSort: committedSort,
  csvHref,
});
</script>

<template>
  <div ref="root" class="tbl" data-renderer="table">
    <div
      ref="scrollEl"
      class="tbl__scroll"
      tabindex="0"
      role="region"
      :aria-label="tableLabel"
      :aria-busy="sorting ? 'true' : undefined"
      @scroll="onScroll"
      @wheel.passive="onUserInput"
      @pointerdown.passive="onUserInput"
      @touchstart.passive="onUserInput"
      @keydown="onUserInput"
    >
      <table
        class="tbl__table"
        :aria-label="tableLabel"
        :aria-rowcount="Math.max(1, shownRows + 1)"
        :aria-colcount="columns.length"
        :style="{ width: `${totalTableWidth}px` }"
      >
        <colgroup>
          <col
            v-for="(col, ci) in columns"
            :key="`${ci}:${col.name}`"
            :style="{ width: `${colWidths[ci]}px` }"
          />
        </colgroup>
        <thead v-if="headerGroup" class="tbl__head">
          <tr aria-rowindex="1">
            <th
              v-for="(header, ci) in headerGroup.headers"
              :key="`${ci}:${header.id}`"
              scope="col"
              class="tbl__th"
              :aria-sort="ariaSortFor(header.column.id)"
              :data-align="isNumericColumn(columns[ci]!) ? 'right' : 'left'"
            >
              <button
                type="button"
                class="tbl__sort"
                :disabled="!live"
                :data-sorted="ariaSortFor(header.column.id) ? '' : undefined"
                :title="headerTooltip(columns[ci]!)"
                @click="onHeaderClick(header.column.id, $event)"
              >
                <span class="tbl__hlabel">
                  <span class="tbl__hname" dir="auto">{{ columns[ci]!.name }}</span>
                  <span v-if="columns[ci]!.unit" class="tbl__hunit"> ({{ columns[ci]!.unit }})</span>
                </span>
                <span v-if="sortGlyph(header.column.id)" class="tbl__hicon" aria-hidden="true">
                  {{ sortGlyph(header.column.id) }}
                </span>
              </button>
            </th>
          </tr>
        </thead>
        <tbody class="tbl__body">
          <tr v-if="tableRows.length === 0" class="tbl__empty">
            <td :colspan="Math.max(1, columns.length)">No rows</td>
          </tr>
          <template v-else>
            <tr v-if="paddingTop > 0" class="tbl__spacer" aria-hidden="true">
              <td :colspan="columns.length" :style="{ height: `${paddingTop}px` }"></td>
            </tr>
            <tr
              v-for="row in renderedRows"
              :key="row.index"
              class="tbl__row"
              :aria-rowindex="row.index + 2"
            >
              <td
                v-for="(col, ci) in columns"
                :key="`${ci}:${col.name}`"
                class="tbl__td"
                :data-align="isNumericColumn(col) ? 'right' : 'left'"
                :data-type="col.type"
                :dir="col.type === 'text' ? 'auto' : undefined"
                :data-null="row.cells[ci]!.text === null ? '' : undefined"
                :title="row.cells[ci]!.title"
              >
                <template v-if="row.cells[ci]!.text === null">
                  <span class="tbl__dash" aria-hidden="true">—</span>
                  <span class="visually-hidden">no value</span>
                </template>
                <template v-else>{{ row.cells[ci]!.text }}</template>
              </td>
            </tr>
            <tr v-if="paddingBottom > 0" class="tbl__spacer" aria-hidden="true">
              <td :colspan="columns.length" :style="{ height: `${paddingBottom}px` }"></td>
            </tr>
          </template>
        </tbody>
      </table>
    </div>

    <div class="tbl__foot">
      <div class="tbl__meta">
        <span class="tbl__count" data-part="row-count">{{ rowSummary }}</span>
        <span class="tbl__status" role="status" aria-live="polite">{{ statusText }}</span>
        <span v-if="sortError" class="tbl__error" role="alert">{{ sortError }}</span>
        <span v-if="pageError" class="tbl__error" role="alert">
          {{ pageError }}
          <button type="button" class="tbl__retry" @click="retryPage">Try again</button>
        </span>
      </div>
      <a v-if="csvHref && !hideCsv" :href="csvHref" download class="tbl__csv">CSV</a>
    </div>
  </div>
</template>

<style scoped>
.tbl {
  display: flex;
  flex-direction: column;
  gap: 6px;
  width: 100%;
  min-width: 0;
  max-width: 100%;
  background: var(--paper);
  color: var(--ink);
}
.tbl__scroll {
  position: relative;
  width: 100%;
  max-width: 100%;
  max-height: 420px;
  min-width: 0;
  overflow: auto;
  background: var(--paper);
}
.tbl__scroll:focus-visible {
  outline: 2px solid var(--water);
  outline-offset: -2px;
}
.tbl__table {
  min-width: 100%;
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 0;
  background: var(--paper);
  font-size: 14px;
  line-height: 1.45;
  font-variant-numeric: tabular-nums;
}
.tbl__th {
  position: sticky;
  top: 0;
  z-index: 1;
  padding: 0;
  background: var(--paper);
  border-bottom: var(--hair) solid var(--ink);
  text-align: left;
  vertical-align: bottom;
}
.tbl__th[data-align="right"] {
  text-align: right;
}
.tbl__sort {
  display: flex;
  align-items: baseline;
  gap: 4px;
  width: 100%;
  padding: 6px 12px;
  border: 0;
  background: transparent;
  color: var(--ink-2);
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.4;
  text-align: left;
}
.tbl__th:first-child .tbl__sort,
.tbl__td:first-child {
  padding-left: 2px;
}
.tbl__th:last-child .tbl__sort,
.tbl__td:last-child {
  padding-right: 2px;
}
.tbl__th[data-align="right"] .tbl__sort {
  justify-content: flex-end;
  text-align: right;
}
.tbl__sort:hover:not(:disabled) {
  background: var(--water-tint);
  color: var(--ink);
}
.tbl__sort:focus-visible {
  outline: 2px solid var(--water);
  outline-offset: -2px;
}
.tbl__sort[data-sorted] {
  color: var(--ink);
}
.tbl__sort:disabled {
  cursor: default;
}
.tbl__hlabel {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.tbl__hunit {
  font-weight: 400;
  color: var(--ink-2);
}
.tbl__hicon {
  flex: none;
  color: var(--ink);
}
.tbl__row {
  height: 32px;
}
.tbl__td {
  position: relative;
  height: 32px;
  padding: 5px 12px;
  border-bottom: var(--hair) solid var(--rule);
  color: var(--ink);
  overflow: hidden;
  white-space: nowrap;
  vertical-align: middle;
}
.tbl__td[data-type="text"] {
  text-overflow: ellipsis;
}
.tbl__td[data-align="right"] {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.tbl__dash {
  color: var(--ink-2);
}
.tbl__empty td {
  padding: 18px 2px;
  border-bottom: var(--hair) solid var(--rule);
  color: var(--ink-2);
  font-size: 13px;
  text-align: left;
}
.tbl__spacer td {
  padding: 0;
  border: 0;
}
.tbl__foot {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 8px 16px;
  font-size: 12.5px;
  color: var(--ink-2);
}
.tbl__meta {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 8px 12px;
  min-width: 0;
}
.tbl__status {
  color: var(--ink-2);
}
.tbl__status:empty {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
}
.tbl__error {
  display: inline-flex;
  align-items: baseline;
  gap: 8px;
  color: var(--ink);
}
.tbl__retry {
  padding: 2px 8px;
  border: var(--hair) solid var(--ink);
  border-radius: 6px;
  background: transparent;
  color: var(--ink);
  font-size: 12px;
}
.tbl__retry:hover {
  background: var(--water-tint);
}
.tbl__csv {
  flex: none;
  color: var(--water);
  font-size: 12.5px;
}
</style>
