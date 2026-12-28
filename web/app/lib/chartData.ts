// Questions about a parsed payload that the chart card asks before drawing.
import type { ChartPayload, Num } from "./payload";

const blank = (ys: Num[]) => ys.every((v) => v === null);

/** True when the payload has nothing to draw (no series, or only gaps). */
export function isEmptyPayload(p: ChartPayload): boolean {
  switch (p.kind) {
    case "line":
    case "area":
      return p.data.series.length === 0 || p.data.series.every((s) => s.x.length === 0 || blank(s.y));
    case "forecast_fan":
      return blank(p.data.history.y) && blank(p.data.forecast.yhat);
    case "kpi":
      return p.data.value === null && !p.data.trend;
    case "small_multiples":
      return p.data.facets.length === 0;
    case "bar":
      return p.data.categories.length === 0;
    case "heatmap":
      return p.data.values.length === 0;
    case "map":
      return p.data.keys.length === 0;
    case "histogram":
      return p.data.edges.length < 2 || p.data.counts.length === 0;
    case "box":
      return p.data.groups.length === 0;
    case "scatter":
      return p.data.mode === "points" ? p.data.x.length === 0 : p.data.counts.length === 0;
    case "custom":
      return Object.values(p.data.datasets).every((rows) => rows.length === 0);
    case "table":
      return p.data.columns.length === 0;
  }
}

/** The result handle a chart was drawn from, for the caption. */
export function handleOf(p: ChartPayload): string | null {
  const h = p.spec.handle ?? p.spec.forecast_handle;
  return typeof h === "string" ? h : null;
}
