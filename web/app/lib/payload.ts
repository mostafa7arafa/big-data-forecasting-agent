// Chart payload contract (version 1), mirroring src/analyst/charts/payload.py.
// Pure TypeScript; the fixtures in tests/fixtures/charts/*.json are the source of truth.
import type { ThemeName } from "../composables/useTheme";

export class PayloadError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PayloadError";
  }
}

/** A value that is null where the source has a gap. Gaps draw as gaps, never as 0. */
export type Num = number | null;
export type XY = { x: string[]; y: Num[] };
export type FanBand = { x: string[]; yhat: Num[]; lo_80: Num[]; hi_80: Num[]; lo_95: Num[]; hi_95: Num[] };

export type FanData = {
  series_id: string;
  history: XY;
  forecast: FanBand;
  origin: string | null;
  last_year: XY | null;
  baseline: XY | null;
  replay: (FanBand & { actual: Num[] }) | null;
  model: string | null;
  scorecard: {
    mase: Num;
    relative_mae: Num;
    coverage_80: Num;
    coverage_95: Num;
    windows_used: number | null;
    windows: number | null;
    beats_baseline: boolean | null;
  };
};
export type BarData = { categories: unknown[]; series: { name: string; values: Num[] }[]; other: boolean };
export type LineData = { series: { name: string; x: string[]; y: Num[] }[] };
export type ScatterData =
  | { mode: "points"; x: Num[]; y: Num[]; color: unknown[] | null }
  | { mode: "density"; x_edges: Num[]; y_edges: Num[]; counts: number[][] };
export type CustomData = {
  views: Record<ThemeName, object>;
  datasets: Record<string, Record<string, unknown>[]>;
};
export type TableColumnType = "number" | "integer" | "date" | "text" | "boolean";
export type TableColumn = { name: string; type: TableColumnType; unit: string | null };
export type TableCell = string | number | boolean | null;
export type TableData = {
  columns: TableColumn[];
  rows: TableCell[][];
  page: number;
  page_size: number;
  total: number;
  shown: number;
};

export type SwitchKind = "line" | "area" | "bar" | "hbar" | "table";

export type ChartBase = {
  version: 1;
  chart_id: string;
  dataset: string;
  cutoff: string | null;
  title: string;
  notes: string[];
  downsampled: { from: number; to: number } | null;
  /** Valid type-switch destinations from the server (empty when none apply). */
  switch: SwitchKind[];
  /** The chart spec as stored; its optional fields vary by kind. */
  spec: Record<string, unknown>;
};

export type ChartPayload = ChartBase &
  (
    | { kind: "line"; data: LineData }
    | { kind: "area"; data: LineData }
    | { kind: "forecast_fan"; data: FanData }
    | { kind: "bar"; data: BarData }
    | { kind: "heatmap"; data: { x: unknown[]; y: unknown[]; values: Num[][] } }
    | {
        kind: "map";
        data: { geometry: string; key_property: string; keys: (string | null)[]; values: Num[]; unmatched: string[] };
      }
    | { kind: "histogram"; data: { edges: Num[]; counts: Num[] } }
    | {
        kind: "box";
        data: { groups: { name: string; min: Num; q1: Num; median: Num; q3: Num; max: Num; n: number }[] };
      }
    | { kind: "scatter"; data: ScatterData }
    | {
        kind: "kpi";
        data: { value: Num; label: string; comparison: Num; change_pct: Num; trend: XY | null };
      }
    | {
        kind: "small_multiples";
        data: {
          inner_kind: "line" | "area" | "bar" | "forecast_fan";
          facets: { name: string; data: LineData | BarData | FanData }[];
          y_range: [number, number];
        };
      }
    | { kind: "custom"; data: CustomData }
    | { kind: "table"; data: TableData }
  );

export type ChartKind = ChartPayload["kind"];
export type TablePayload = Extract<ChartPayload, { kind: "table" }>;

export type RevealPayload = {
  series: {
    series_id: string;
    x: string[];
    actual: Num[];
    yhat: Num[];
    inside_80: (boolean | null)[];
    inside_95: (boolean | null)[];
  }[];
};

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Throws PayloadError naming `path` unless every path in `paths` is an array under `data`. */
function needArrays(data: Record<string, unknown>, kind: string, paths: string[]): void {
  for (const path of paths) {
    let cur: unknown = data;
    for (const key of path.split(".")) cur = isObj(cur) ? cur[key] : undefined;
    if (!Array.isArray(cur)) throw new PayloadError(`${kind} payload is missing data.${path}`);
  }
}

const REQUIRED: Record<string, string[]> = {
  line: ["series"],
  area: ["series"],
  forecast_fan: ["history.x", "history.y", "forecast.x", "forecast.yhat", "forecast.lo_80", "forecast.hi_80", "forecast.lo_95", "forecast.hi_95"],
  bar: ["categories", "series"],
  heatmap: ["x", "y", "values"],
  map: ["keys", "values"],
  histogram: ["edges", "counts"],
  box: ["groups"],
  scatter: [],
  kpi: [],
  small_multiples: ["facets"],
  custom: [],
  table: ["columns", "rows"],
};

const TABLE_COL_TYPES = new Set<string>(["number", "integer", "date", "text", "boolean"]);
const SWITCH_KINDS = new Set<string>(["line", "area", "bar", "hbar", "table"]);

const isNonNegInt = (v: unknown): v is number =>
  typeof v === "number" && Number.isInteger(v) && v >= 0;

function validateTableData(data: Record<string, unknown>): void {
  const columns = data.columns as unknown[];
  for (const col of columns) {
    if (
      !isObj(col) ||
      typeof col.name !== "string" ||
      typeof col.type !== "string" ||
      !TABLE_COL_TYPES.has(col.type) ||
      (col.unit !== null && typeof col.unit !== "string")
    ) {
      throw new PayloadError("table payload has invalid column metadata");
    }
  }
  const rows = data.rows as unknown[];
  if (!rows.every((r) => Array.isArray(r))) {
    throw new PayloadError("table payload rows must be arrays");
  }
  if (!isNonNegInt(data.page)) throw new PayloadError("table payload has invalid data.page");
  if (!isNonNegInt(data.page_size) || data.page_size < 1) {
    throw new PayloadError("table payload has invalid data.page_size");
  }
  if (!isNonNegInt(data.total)) throw new PayloadError("table payload has invalid data.total");
  if (!isNonNegInt(data.shown) || data.shown > data.total) {
    throw new PayloadError("table payload has invalid data.shown");
  }
}

const isCustomViews = (v: unknown): v is Record<ThemeName, object> =>
  isObj(v) && isObj(v.light) && isObj(v.night);

const isCustomDatasets = (v: unknown): v is Record<string, Record<string, unknown>[]> =>
  isObj(v) && Object.values(v).every((rows) => Array.isArray(rows));

export function parsePayload(json: unknown): ChartPayload {
  if (!isObj(json)) throw new PayloadError("chart payload is not an object");
  if (json.version !== 1) throw new PayloadError(`unsupported chart payload version ${String(json.version)}`);
  const kind = json.kind;
  if (typeof kind !== "string" || !(kind in REQUIRED)) throw new PayloadError(`unknown chart kind ${String(kind)}`);
  if (!isObj(json.data)) throw new PayloadError(`${kind} payload is missing data`);
  needArrays(json.data, kind, REQUIRED[kind]!);
  if (kind === "scatter") {
    const mode = json.data.mode;
    if (mode === "points") needArrays(json.data, kind, ["x", "y"]);
    else if (mode === "density") needArrays(json.data, kind, ["x_edges", "y_edges", "counts"]);
    else throw new PayloadError(`scatter payload has unknown mode ${String(mode)}`);
  }
  if (kind === "custom") {
    if (!isCustomViews(json.data.views))
      throw new PayloadError("custom payload needs data.views.light and data.views.night objects");
    if (!isCustomDatasets(json.data.datasets))
      throw new PayloadError("custom payload needs data.datasets as an object of arrays");
  }
  if (kind === "table") {
    validateTableData(json.data);
  }
  const ds = json.downsampled;
  const downsampled =
    isObj(ds) && typeof ds.from === "number" && typeof ds.to === "number" ? { from: ds.from, to: ds.to } : null;
  const sw = Array.isArray(json.switch)
    ? json.switch.filter((k): k is SwitchKind => typeof k === "string" && SWITCH_KINDS.has(k))
    : [];
  return {
    ...(json as object),
    notes: Array.isArray(json.notes) ? (json.notes as string[]) : [],
    spec: isObj(json.spec) ? json.spec : {},
    switch: sw,
    downsampled,
    cutoff: typeof json.cutoff === "string" ? json.cutoff : null,
  } as ChartPayload;
}
