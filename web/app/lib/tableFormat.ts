// Formatting, incremental year detection, and real-DOM column-width helpers for Table.vue (V1 Task 8).
// Rules:
// - Decimals: thousands separators, as many decimals as the value has, at most 6 significant decimals
//   (for |v| < 1, 6 significant digits starting from the first non-zero fractional digit; for |v| >= 1,
//   at most 6 fractional digits). When rounded, the cell title holds the exact server value.
// - Big integers (strings): keep every digit, with thousands separators.
// - Integer column whose non-null values all lie in 1900..2100: no thousands separators (years),
//   re-judged whenever new rows arrive (flips to grouped once any value lies outside 1900..2100).
// - Dates: verbatim as the server sends them.
// - Booleans: "true" / "false".
// - null / undefined: handled by renderer as "—" with accessible "no value".
// - "" (empty string): empty cell, never "—".
// - Numbers, dates and booleans are NEVER cut: column widths scan all loaded rows, measure in the
//   real DOM with tabular-nums, have no upper cap for non-text columns, and only grow per chart.
import type { TableCell, TableColumn } from "./payload";

export type FormattedCell = { text: string | null; title: string | undefined };
export type YearState = "unknown" | "year" | "not_year";

const DECIMAL_RE = /^([+-]?)(\d+)(?:\.(\d+))?$/;
const SCI_RE = /^([+-]?)(\d+)(?:\.(\d+))?[eE]([+-]?\d+)$/;
const INT_RE = /^([+-]?)(\d+)$/;
const MAX_DECIMALS = 6;
const YEAR_MIN = 1900;
const YEAR_MAX = 2100;

function groupDigits(digits: string): string {
  return digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function isYearValue(v: TableCell): boolean {
  let n: number;
  if (typeof v === "number") {
    if (!Number.isInteger(v)) return false;
    n = v;
  } else if (typeof v === "string") {
    if (!INT_RE.test(v)) return false;
    if (v.length > 5) return false;
    n = Number(v);
  } else {
    return false;
  }
  return n >= YEAR_MIN && n <= YEAR_MAX;
}

/** True when `col` is an integer column and every non-null value in `values` lies in 1900..2100. */
export function isYearColumn(col: TableColumn, values: TableCell[]): boolean {
  if (col.type !== "integer") return false;
  let count = 0;
  for (const v of values) {
    if (v === null || v === undefined) continue;
    if (!isYearValue(v)) return false;
    count++;
  }
  return count > 0;
}

/** Incrementally judge year columns as new rows arrive; once "not_year", never flips back. */
export function updateYearStates(
  prev: YearState[] | null,
  columns: TableColumn[],
  rows: TableCell[][],
): { states: YearState[]; flags: boolean[]; flipped: boolean } {
  const states: YearState[] = columns.map((col, ci) => {
    if (col.type !== "integer") return "not_year";
    const cur = prev?.[ci] ?? "unknown";
    if (cur === "not_year") return "not_year";
    let next: YearState = cur;
    for (let r = 0; r < rows.length; r++) {
      const v = rows[r]?.[ci];
      if (v === null || v === undefined) continue;
      if (!isYearValue(v)) return "not_year";
      next = "year";
    }
    return next;
  });
  let flipped = false;
  if (prev) {
    for (let ci = 0; ci < states.length; ci++) {
      if ((prev[ci] === "year") !== (states[ci] === "year")) {
        flipped = true;
        break;
      }
    }
  }
  return { states, flags: states.map((s) => s === "year"), flipped };
}

function roundDigitString(digits: string, carryIn: boolean): { digits: string; carry: boolean } {
  if (!carryIn) return { digits, carry: false };
  const out = digits.split("");
  let carry = true;
  for (let i = out.length - 1; i >= 0 && carry; i--) {
    const d = Number(out[i]) + 1;
    if (d === 10) {
      out[i] = "0";
    } else {
      out[i] = String(d);
      carry = false;
    }
  }
  return { digits: out.join(""), carry };
}

function incrementDigits(digits: string): string {
  const { digits: out, carry } = roundDigitString(digits, true);
  return carry ? `1${out}` : out;
}

/** Expand a JS scientific-notation string like "9e-7" or "-1.23e-8" into plain decimal form. */
function expandSmallSci(s: string): string | null {
  const m = SCI_RE.exec(s);
  if (!m) return null;
  const sign = m[1] === "-" ? "-" : "";
  const exp = Number(m[4]);
  if (exp >= 0 || exp < -18) return null;
  const digits = (m[2] ?? "") + (m[3] ?? "");
  const zeros = Math.abs(exp) - (m[2]?.length ?? 1);
  if (zeros < 0) return null;
  return `${sign}0.${"0".repeat(zeros)}${digits}`;
}

/** Format an arbitrary-precision decimal string and report whether rounding occurred. */
function formatDecimalStringWithInfo(raw: string): { text: string; rounded: boolean } {
  const trimmedRaw = raw.trim();
  const expanded = trimmedRaw.includes("e") || trimmedRaw.includes("E") ? expandSmallSci(trimmedRaw) : null;
  const m = DECIMAL_RE.exec(expanded ?? trimmedRaw);
  if (!m) return { text: raw, rounded: false };
  const neg = m[1] === "-";
  const intRaw = (m[2] ?? "0").replace(/^0+(?=\d)/, "");
  const fracRaw = (m[3] ?? "").replace(/0+$/, "");

  if (intRaw === "0") {
    if (!fracRaw) return { text: "0", rounded: false };
    const firstNonZero = fracRaw.search(/[1-9]/);
    if (firstNonZero === -1) return { text: "0", rounded: false };
    const sigCount = fracRaw.length - firstNonZero;
    if (sigCount > MAX_DECIMALS) {
      const end = firstNonZero + MAX_DECIMALS;
      const sliced = fracRaw.slice(0, end);
      const next = Number(fracRaw[end]);
      const rounded = roundDigitString(sliced, next >= 5);
      const trimmed = rounded.digits.replace(/0+$/, "");
      const outInt = rounded.carry ? "1" : "0";
      const zero = outInt === "0" && !trimmed;
      return {
        text: `${neg && !zero ? "-" : ""}${outInt}${trimmed ? `.${trimmed}` : ""}`,
        rounded: true,
      };
    }
    return { text: `${neg ? "-" : ""}0.${fracRaw}`, rounded: false };
  }

  if (fracRaw.length > MAX_DECIMALS) {
    const keep = fracRaw.slice(0, MAX_DECIMALS);
    const nextDigit = Number(fracRaw[MAX_DECIMALS]);
    const rounded = roundDigitString(keep, nextDigit >= 5);
    const finalInt = rounded.carry ? incrementDigits(intRaw) : intRaw;
    const trimmed = rounded.digits.replace(/0+$/, "");
    const zero = finalInt === "0" && !trimmed;
    return {
      text: `${neg && !zero ? "-" : ""}${groupDigits(finalInt)}${trimmed ? `.${trimmed}` : ""}`,
      rounded: true,
    };
  }

  const zero = intRaw === "0" && !fracRaw;
  return {
    text: `${neg && !zero ? "-" : ""}${groupDigits(intRaw)}${fracRaw ? `.${fracRaw}` : ""}`,
    rounded: false,
  };
}

function formatInteger(value: string | number, suppressGrouping: boolean): string {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "";
    if (Object.is(value, -0) || value === 0) return "0";
    const s = Math.trunc(value).toString();
    if (suppressGrouping) return s;
    const neg = s.startsWith("-");
    const digits = neg ? s.slice(1) : s;
    return `${neg ? "-" : ""}${groupDigits(digits)}`;
  }
  const m = INT_RE.exec(value.trim());
  if (!m) return value;
  const neg = m[1] === "-";
  const digits = (m[2] ?? "0").replace(/^0+(?=\d)/, "");
  const zero = digits === "0";
  const body = suppressGrouping ? digits : groupDigits(digits);
  return `${neg && !zero ? "-" : ""}${body}`;
}

function formatNumberWithInfo(value: string | number): { text: string; rounded: boolean } {
  if (typeof value === "string") return formatDecimalStringWithInfo(value);
  if (!Number.isFinite(value)) return { text: "", rounded: false };
  if (Object.is(value, -0) || value === 0) return { text: "0", rounded: false };
  const abs = Math.abs(value);
  if (abs >= 1e21) return { text: String(value), rounded: false };
  if (abs < 1e-12) {
    const text = String(Number(value.toPrecision(MAX_DECIMALS)));
    return { text, rounded: Number(text) !== value };
  }
  return formatDecimalStringWithInfo(String(value));
}

/** Format a non-null table cell to its exact display text. Null/undefined returns null. */
export function formatTableCell(
  value: TableCell | undefined,
  col: TableColumn,
  yearColumn: boolean,
): string | null {
  if (value === null || value === undefined) return null;
  if (col.type === "boolean") {
    if (typeof value === "boolean") return value ? "true" : "false";
    return String(value);
  }
  if (col.type === "date") return String(value);
  if (col.type === "integer") {
    if (typeof value === "number" || typeof value === "string") {
      return formatInteger(value, yearColumn);
    }
    return String(value);
  }
  if (col.type === "number") {
    if (typeof value === "number") {
      if (!Number.isFinite(value)) return null;
      return formatNumberWithInfo(value).text;
    }
    if (typeof value === "string") return formatNumberWithInfo(value).text;
    return String(value);
  }
  return String(value);
}

/** Format one cell once, returning both its display text and tooltip title. */
export function formatTableCellWithTitle(
  value: TableCell | undefined,
  col: TableColumn,
  yearColumn: boolean,
): FormattedCell {
  if (value === null || value === undefined) return { text: null, title: undefined };
  if (col.type === "number") {
    if (typeof value === "number") {
      if (!Number.isFinite(value)) return { text: null, title: undefined };
      const { text, rounded } = formatNumberWithInfo(value);
      return { text, title: rounded ? String(value) : text || undefined };
    }
    if (typeof value === "string") {
      const { text, rounded } = formatNumberWithInfo(value);
      return { text, title: rounded ? value : text || undefined };
    }
    const text = String(value);
    return { text, title: text || undefined };
  }
  const text = formatTableCell(value, col, yearColumn);
  return { text, title: text && text.length > 0 ? text : undefined };
}

export function isNumericColumn(col: TableColumn): boolean {
  return col.type === "number" || col.type === "integer";
}

// --- Real-DOM, grow-only column-width calculation ---
const MIN_COL_WIDTH = 54;
const MAX_TEXT_COL_WIDTH = 176;
const MAX_HEADER_WIDTH = 220;
const CELL_PAD_PX = 24;
const EDGE_PAD_PX = 16;
const HEADER_EXTRA_PX = 28; // padding + sort indicator
const DOM_SAFETY_PX = 2; // covers subpixel rounding
const CELL_FONT = '400 14px/1.45 "Public Sans", system-ui, sans-serif';
const HEAD_FONT = '600 12.5px/1.4 "Public Sans", system-ui, sans-serif';

// Fallback widths when no DOM layout engine is available (e.g. happy-dom).
// Real Chromium measurement (14px Public Sans tabular-nums) gives 428px / 50 chars = 8.56px/char
// and canvas ratio 1.1323; we use 9.6px/char fallback and 1.15 canvas fallback when DOM returns 0.
const FALLBACK_TABULAR_CHAR_PX = 9.6;
const FALLBACK_TEXT_CHAR_PX = 8.4;
const FALLBACK_HEAD_CHAR_PX = 7.8;

let measurerHost: HTMLDivElement | null = null;

function getMeasurerHost(): HTMLDivElement | null {
  if (typeof document === "undefined" || !document.body) return null;
  if (measurerHost && measurerHost.isConnected) return measurerHost;
  const div = document.createElement("div");
  div.setAttribute("aria-hidden", "true");
  div.style.cssText =
    "position:fixed;top:-9999px;left:-9999px;visibility:hidden;pointer-events:none;white-space:nowrap;contain:layout style;";
  document.body.appendChild(div);
  measurerHost = div;
  return div;
}

type Probe = { text: string; font: string; tabular: boolean; fallbackCharPx: number };

/** Measure a batch of strings in the real DOM with exact CSS font & tabular-nums in one reflow. */
function measureBatchPx(probes: Probe[]): number[] {
  if (probes.length === 0) return [];
  const host = getMeasurerHost();
  if (host) {
    const spans: HTMLSpanElement[] = [];
    const frag = document.createDocumentFragment();
    for (const p of probes) {
      const span = document.createElement("span");
      span.style.font = p.font;
      span.style.fontVariantNumeric = p.tabular ? "tabular-nums" : "normal";
      span.style.display = "inline-block";
      span.style.whiteSpace = "nowrap";
      span.textContent = p.text;
      frag.appendChild(span);
      spans.push(span);
    }
    host.textContent = "";
    host.appendChild(frag);
    const widths = spans.map((s) => s.getBoundingClientRect().width);
    host.textContent = "";
    if (widths.some((w) => w > 0)) {
      return widths.map((w, i) =>
        w > 0 ? Math.ceil(w) + DOM_SAFETY_PX : Math.ceil(probes[i]!.text.length * probes[i]!.fallbackCharPx),
      );
    }
  }
  return probes.map((p) => Math.ceil(p.text.length * p.fallbackCharPx));
}

/** The strings that decide one column's width, from ALL rows. */
function widestCandidates(rows: TableCell[][], ci: number, col: TableColumn, year: boolean): string[] {
  const n = rows.length;
  if (n === 0) return [];

  if (col.type === "text") {
    let best = "";
    let bestLen = 0;
    for (let r = 0; r < n; r++) {
      const v = rows[r]?.[ci];
      if (v === null || v === undefined) continue;
      const s = typeof v === "string" ? v : String(v);
      if (s.length > bestLen) {
        best = s;
        bestLen = s.length;
        // Clearly past MAX_TEXT_COL_WIDTH; no need to scan further for this text column.
        if (bestLen >= 40) break;
      }
    }
    return best ? [best.length > 48 ? best.slice(0, 48) : best] : [];
  }

  if (col.type === "boolean") {
    let hasFalse = false;
    let hasTrue = false;
    for (let r = 0; r < n; r++) {
      const v = rows[r]?.[ci];
      if (v === false) {
        hasFalse = true;
        break;
      }
      if (v === true) hasTrue = true;
    }
    return hasFalse ? ["false"] : hasTrue ? ["true"] : [];
  }

  if (col.type === "date") {
    let longest = "";
    for (let r = 0; r < n; r++) {
      const v = rows[r]?.[ci];
      if (v === null || v === undefined) continue;
      const s = String(v);
      if (s.length > longest.length) longest = s;
    }
    return longest ? [longest] : [];
  }

  // integer or number: the digits have equal width, so a value's width depends only on its
  // shape (sign, digits before the point, decimals shown). Take the shape of EVERY value and
  // measure one string of zeros per shape: guessing the widest value from its raw length or
  // size misses 123,456.789123 between 0.12345678901234568 and 5,000,000.
  const decimalsFor = new Map<string, number>(); // sign and integer digits -> most decimals
  const odd = new Set<string>(); // 1e+21 and the like, measured as they are
  for (let r = 0; r < n; r++) {
    const v = rows[r]?.[ci];
    if (v === null || v === undefined) continue;
    let s = String(v);
    let m = DECIMAL_RE.exec(s);
    if (!m || /^0*$/.test(m[2]!)) {
      // Below 1 the leading zeros count, too: take the shown text itself.
      s = (formatTableCell(v, col, year) ?? "").replace(/,/g, "");
      if (!s) continue;
      m = DECIMAL_RE.exec(s);
      if (!m) {
        odd.add(s);
        continue;
      }
    }
    const key = `${m[1] === "-" ? "-" : ""}${"0".repeat(m[2]!.length)}`;
    const shown = m[3] ?? "";
    const decimals = m[2] === "0" ? shown.length : Math.min(shown.length, MAX_DECIMALS);
    if (decimals > (decimalsFor.get(key) ?? -1)) decimalsFor.set(key, decimals);
  }
  const shapes = [...decimalsFor].map(
    ([key, decimals]) => `${year ? key : groupDigits(key)}${decimals ? `.${"0".repeat(decimals)}` : ""}`,
  );
  return [...shapes, ...odd];
}

/**
 * Compute column widths over ALL rows in `rows` using real DOM measurement.
 * When `prevWidths` is passed, widths only grow (`Math.max(prev, next)`) and never shrink.
 * Numbers, dates and booleans have no upper cap; only text columns cap at MAX_TEXT_COL_WIDTH.
 */
export function computeColumnWidths(
  columns: TableColumn[],
  rows: TableCell[][],
  yearFlags: boolean[],
  prevWidths?: number[],
  includeHeaders = true,
): number[] {
  const last = columns.length - 1;
  const probes: Probe[] = [];
  const headerIdx: number[] = [];
  const cellSlices: [number, number][] = [];

  for (let ci = 0; ci < columns.length; ci++) {
    const col = columns[ci]!;
    if (includeHeaders) {
      const headerLabel = col.unit ? `${col.name} (${col.unit})` : col.name;
      headerIdx.push(probes.length);
      probes.push({ text: headerLabel, font: HEAD_FONT, tabular: false, fallbackCharPx: FALLBACK_HEAD_CHAR_PX });
    } else {
      headerIdx.push(-1);
    }
    const start = probes.length;
    const cands = widestCandidates(rows, ci, col, yearFlags[ci] ?? false);
    const tabular = isNumericColumn(col) || col.type === "date";
    for (const text of cands) {
      probes.push({
        text,
        font: CELL_FONT,
        tabular,
        fallbackCharPx: tabular ? FALLBACK_TABULAR_CHAR_PX : FALLBACK_TEXT_CHAR_PX,
      });
    }
    cellSlices.push([start, probes.length]);
  }

  const measured = measureBatchPx(probes);

  return columns.map((col, ci) => {
    const pad = ci === 0 || ci === last ? EDGE_PAD_PX : CELL_PAD_PX;
    const hIdx = headerIdx[ci]!;
    const headerW = hIdx >= 0 ? measured[hIdx]! + HEADER_EXTRA_PX : 0;
    const [s, e] = cellSlices[ci]!;
    let cellW = 0;
    for (let k = s; k < e; k++) {
      const w = measured[k]! + pad;
      if (w > cellW) cellW = w;
    }

    let nextW: number;
    if (col.type === "text") {
      nextW = Math.max(MIN_COL_WIDTH, Math.min(MAX_TEXT_COL_WIDTH, Math.max(headerW, cellW)));
    } else {
      // Numbers, dates and booleans are NEVER cut: no upper cap on cellW.
      nextW = Math.max(MIN_COL_WIDTH, Math.min(headerW, MAX_HEADER_WIDTH), cellW);
    }
    const prev = prevWidths?.[ci] ?? 0;
    return Math.max(prev, Math.ceil(nextW));
  });
}
