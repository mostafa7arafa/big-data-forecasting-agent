// Composed PNG export for built-in and custom charts (V1 Task 9).
// Produces a 2x PNG in the current theme and zoom containing:
//   - top ink hairline, title (left) and source handle/model (right)
//   - plot (custom charts via Custom.vue's toPng; built-in charts from their canvases,
//     SVGs, facet headings, axis/KPI text and sequential legends, exported whole even
//     when wider than the card)
//   - legend entries with their geometric forms
//   - notes that change the reading (payload notes, downsampled line, cutoff)
//   - bottom sheet hairline
// Never exceeds 8,000 px on a side or 32,000,000 pixels total (lowers scale instead).
// No external libraries and zero network requests.
import type { ThemeName } from "../composables/useTheme";
import { redrawCanvasAtDpr } from "../composables/useFrame";
import type { KeyForm } from "../components/charts/LegendKey.vue";

export const MAX_PNG_SIDE = 8_000;
export const MAX_PNG_PIXELS = 32_000_000;

export type PngLegendItem = {
  label: string;
  color: string;
  form?: KeyForm;
};

export type ComposePngOptions = {
  title: string | null | undefined;
  legend?: PngLegendItem[];
  source: string | null | undefined;
  notes?: string[];
  cutoff?: string | null;
  theme: ThemeName;
  scale?: number;
  /** Custom chart exporter (Custom.vue's exposed toPng). */
  customPng?: (scale: number) => Promise<Blob>;
};

type ThemeColors = {
  paper: string;
  ink: string;
  ink2: string;
  rule: string;
  seq: string[];
};

const LIGHT_DEFAULTS: ThemeColors = {
  paper: "#f7f6f1",
  ink: "#1d1d1b",
  ink2: "#55544f",
  rule: "#cfccc2",
  seq: ["#e7f4db", "#d4dfb6", "#c6c890", "#bdaf6f", "#b59551", "#aa7c3e", "#9d6330", "#875027", "#713e1e"],
};

const NIGHT_DEFAULTS: ThemeColors = {
  paper: "#10151c",
  ink: "#ece5d6",
  ink2: "#a9a293",
  rule: "#2e3540",
  seq: ["#112621", "#1f3b2b", "#375031", "#546435", "#767739", "#9b8943", "#c19a54", "#dcb072", "#f7c790"],
};

const FONT_FAMILY = '"Public Sans", system-ui, sans-serif';
const FONT_SPECS = [
  '400 12px "Public Sans"',
  '500 13px "Public Sans"',
  '600 12.5px "Public Sans"',
  '600 32px "Public Sans"',
];
const UNSAFE_FILENAME_RE = /[^A-Za-z0-9-]+/g;

/** Safe ASCII PNG filename from a title: letters, digits and dashes, <= 80 chars, "chart" fallback. */
export function pngFilename(title: string | null | undefined): string {
  const base = (title ?? "")
    .replace(UNSAFE_FILENAME_RE, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80)
    .replace(/^-+|-+$/g, "");
  return `${base || "chart"}.png`;
}

/** Lower `scale` if needed so width*s <= 8000, height*s <= 8000, and total pixels <= 32,000,000. */
export function clampExportScale(width: number, height: number, scale: number): number {
  const w = Math.max(1, width);
  const h = Math.max(1, height);
  let s = Number.isFinite(scale) && scale > 0 ? scale : 2;
  if (w * s > MAX_PNG_SIDE) s = Math.min(s, MAX_PNG_SIDE / w);
  if (h * s > MAX_PNG_SIDE) s = Math.min(s, MAX_PNG_SIDE / h);
  if (w * h * s * s > MAX_PNG_PIXELS) {
    s = Math.min(s, Math.sqrt(MAX_PNG_PIXELS / (w * h)));
  }
  return Math.max(0.01, s);
}

async function waitForPublicSans(): Promise<void> {
  if (typeof document === "undefined") return;
  const fonts = (document as Document & { fonts?: FontFaceSet }).fonts;
  if (!fonts) return;
  try {
    if (typeof fonts.load === "function") {
      await Promise.all(FONT_SPECS.map((spec) => fonts.load(spec)));
    }
    if (fonts.ready && typeof fonts.ready.then === "function") {
      await fonts.ready;
    }
  } catch {
    // Continue with available font metrics if the font API rejects.
  }
}

function readThemeColors(card: HTMLElement, theme: ThemeName): ThemeColors {
  const fallback = theme === "night" ? NIGHT_DEFAULTS : LIGHT_DEFAULTS;
  if (typeof getComputedStyle !== "function") return fallback;
  const scope = card.closest("[data-theme]") ?? card;
  const cs = getComputedStyle(scope);
  const pick = (name: string, fb: string) => cs.getPropertyValue(name).trim() || fb;
  const scopeTheme = scope.getAttribute("data-theme");
  // If opts.theme differs from DOM scope (e.g. unit test without CSS), trust fallback for opts.theme.
  if (scopeTheme && scopeTheme !== theme) return fallback;
  const paper = pick("--paper", fallback.paper);
  if (theme === "night" && paper.toLowerCase() === LIGHT_DEFAULTS.paper) return fallback;
  return {
    paper,
    ink: pick("--ink", fallback.ink),
    ink2: pick("--ink-2", fallback.ink2),
    rule: pick("--rule", fallback.rule),
    seq: fallback.seq.map((fb, i) => pick(`--seq-${i}`, fb)),
  };
}

function resolveColor(raw: string, scope: Element, fallback: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  if (!trimmed.includes("var(") || typeof getComputedStyle !== "function") return trimmed;
  const cs = getComputedStyle(scope);
  const replaced = trimmed.replace(/var\((--[a-zA-Z0-9-]+)\)/g, (_, name: string) => cs.getPropertyValue(name).trim() || fallback);
  return replaced || fallback;
}

function extractLegendFromDom(card: HTMLElement, colors: ThemeColors): PngLegendItem[] {
  const scope = card.closest("[data-theme]") ?? card;
  const items: PngLegendItem[] = [];
  for (const el of card.querySelectorAll<HTMLElement>(".legend-key")) {
    // Skip inactive seasonal-naive toggle button when not pressed.
    const toggle = el.closest<HTMLButtonElement>("button.renderer__toggle");
    if (toggle && toggle.getAttribute("aria-pressed") === "false") continue;
    const label = el.querySelector("span")?.textContent?.trim() ?? el.textContent?.trim() ?? "";
    if (!label) continue;
    const svg = el.querySelector("svg");
    const lines = svg ? [...svg.querySelectorAll("line")] : [];
    const rect = svg?.querySelector("rect");
    const circle = svg?.querySelector("circle");
    let form: KeyForm = "line";
    let color = colors.ink;
    if (lines.length >= 2) {
      form = "contour";
      color = resolveColor(lines[0]!.getAttribute("stroke") ?? "", scope, colors.ink2);
    } else if (rect) {
      form = "band";
      color = resolveColor(rect.getAttribute("fill") ?? lines[0]?.getAttribute("stroke") ?? "", scope, colors.ink);
    } else if (circle) {
      form = "points";
      const g = circle.closest("g");
      color = resolveColor(g?.getAttribute("fill") ?? circle.getAttribute("fill") ?? "", scope, colors.ink);
    } else if (lines.length === 1) {
      const l = lines[0]!;
      const dash = l.getAttribute("stroke-dasharray") ?? "";
      const sw = Number(l.getAttribute("stroke-width") ?? "1.5");
      if (dash.startsWith("1")) form = "dotted";
      else if (dash) form = "dashed";
      else if (sw >= 2.2) form = "thick";
      color = resolveColor(l.getAttribute("stroke") ?? "", scope, colors.ink);
    }
    items.push({ label, color, form });
  }
  return items;
}

function collectNotes(card: HTMLElement, opts: ComposePngOptions): string[] {
  const out: string[] = [];
  const push = (s: string) => {
    const t = s.trim();
    if (t && !out.includes(t)) out.push(t);
  };
  if (opts.notes) {
    for (const n of opts.notes) push(n);
  } else {
    for (const p of card.querySelectorAll<HTMLElement>(".chart-frame__foot p")) {
      push(p.textContent ?? "");
    }
  }
  const scaleNote = card.querySelector<HTMLElement>(".multiples__scale")?.textContent?.trim();
  if (scaleNote) push(scaleNote);
  const aside = card.querySelector<HTMLElement>(".renderer__aside")?.textContent?.trim();
  if (aside) push(aside);
  if (opts.cutoff && !out.some((n) => n.includes(opts.cutoff!))) {
    push(`data through ${opts.cutoff}`);
  }
  return out;
}

type DecodedImg = { source: CanvasImageSource; width: number; height: number; close?: () => void };

async function decodeBlob(blob: Blob): Promise<DecodedImg> {
  if (typeof createImageBitmap === "function") {
    const bmp = await createImageBitmap(blob);
    return { source: bmp, width: bmp.width, height: bmp.height, close: () => bmp.close?.() };
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = () => reject(new Error("could not decode chart image"));
      i.src = url;
    });
    return { source: img, width: img.naturalWidth || img.width, height: img.naturalHeight || img.height };
  } finally {
    URL.revokeObjectURL(url);
  }
}

function inlineSvgStyles(orig: SVGElement, clone: SVGElement): void {
  if (typeof getComputedStyle !== "function") return;
  const origNodes = [orig, ...orig.querySelectorAll<Element>("*")];
  const cloneNodes = [clone, ...clone.querySelectorAll<Element>("*")];
  const props = [
    "fill",
    "fill-opacity",
    "stroke",
    "stroke-width",
    "stroke-dasharray",
    "stroke-linecap",
    "stroke-opacity",
    "opacity",
    "font-family",
    "font-size",
    "font-weight",
    "text-anchor",
    "dominant-baseline",
  ];
  for (let i = 0; i < origNodes.length && i < cloneNodes.length; i++) {
    const src = origNodes[i]!;
    const dst = cloneNodes[i]! as HTMLElement;
    const cs = getComputedStyle(src);
    const parts: string[] = [];
    for (const p of props) {
      const v = cs.getPropertyValue(p);
      if (v && v !== "none" && v !== "normal") parts.push(`${p}:${v}`);
      else if ((p === "fill" || p === "stroke") && v === "none") parts.push(`${p}:none`);
    }
    if (parts.length) dst.setAttribute("style", parts.join(";"));
  }
}

async function svgToImage(svg: SVGSVGElement, w: number, h: number): Promise<DecodedImg | null> {
  if (typeof XMLSerializer === "undefined") return null;
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", String(w));
  clone.setAttribute("height", String(h));
  inlineSvgStyles(svg, clone);
  const xml = new XMLSerializer().serializeToString(clone);
  const url = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(xml)}`;
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = () => reject(new Error("could not render SVG"));
      i.src = url;
    });
    return { source: img, width: w, height: h };
  } catch {
    return null;
  }
}

function drawLegendSwatch(ctx: CanvasRenderingContext2D, item: PngLegendItem, x: number, midY: number): void {
  const form = item.form ?? "line";
  ctx.save();
  ctx.strokeStyle = item.color;
  ctx.fillStyle = item.color;
  ctx.setLineDash([]);
  if (form === "contour") {
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, midY - 2.5);
    ctx.lineTo(x + 20, midY - 2.5);
    ctx.moveTo(x, midY + 2.5);
    ctx.lineTo(x + 20, midY + 2.5);
    ctx.stroke();
  } else if (form === "band") {
    ctx.save();
    ctx.globalAlpha = 0.35;
    ctx.fillRect(x, midY - 3, 20, 7);
    ctx.restore();
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x, midY - 2.5);
    ctx.lineTo(x + 20, midY - 2.5);
    ctx.stroke();
  } else if (form === "points") {
    for (const cx of [x + 4, x + 10, x + 16]) {
      ctx.beginPath();
      ctx.arc(cx, midY, 2, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    ctx.lineWidth = form === "thick" ? 2.5 : form === "dotted" ? 1.25 : 1.5;
    if (form === "dashed") ctx.setLineDash([4, 3]);
    else if (form === "dotted") ctx.setLineDash([1.5, 3]);
    ctx.beginPath();
    ctx.moveTo(x, midY);
    ctx.lineTo(x + 20, midY);
    ctx.stroke();
  }
  ctx.restore();
}

function breakLongWord(ctx: CanvasRenderingContext2D, word: string, maxWidth: number): string[] {
  if (!word || ctx.measureText(word).width <= maxWidth) return [word];
  const parts: string[] = [];
  let cur = "";
  for (const ch of word) {
    const next = cur + ch;
    if (cur && ctx.measureText(next).width > maxWidth) {
      parts.push(cur);
      cur = ch;
    } else {
      cur = next;
    }
  }
  if (cur) parts.push(cur);
  return parts;
}

function wrapLines(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string[] {
  if (!text) return [];
  const limit = Math.max(16, maxWidth);
  const lines: string[] = [];
  for (const para of text.split(/\r?\n/)) {
    const trimmed = para.trim();
    if (!trimmed) continue;
    if (ctx.measureText(trimmed).width <= limit) {
      lines.push(trimmed);
      continue;
    }
    const words = trimmed.split(/\s+/);
    let cur = "";
    for (const w of words) {
      if (ctx.measureText(w).width > limit) {
        if (cur) {
          lines.push(cur);
          cur = "";
        }
        const chunks = breakLongWord(ctx, w, limit);
        for (let i = 0; i < chunks.length - 1; i++) lines.push(chunks[i]!);
        cur = chunks[chunks.length - 1] ?? "";
        continue;
      }
      const next = cur ? `${cur} ${w}` : w;
      if (cur && ctx.measureText(next).width > limit) {
        lines.push(cur);
        cur = w;
      } else {
        cur = next;
      }
    }
    if (cur) lines.push(cur);
  }
  return lines;
}

function layoutLegendRows(
  ctx: CanvasRenderingContext2D,
  items: PngLegendItem[],
  maxWidth: number,
): { items: { item: PngLegendItem; x: number; w: number }[] }[] {
  if (items.length === 0) return [];
  ctx.font = `400 12px ${FONT_FAMILY}`;
  const rows: { items: { item: PngLegendItem; x: number; w: number }[] }[] = [];
  let row: { item: PngLegendItem; x: number; w: number }[] = [];
  let x = 0;
  for (const item of items) {
    const w = 26 + Math.ceil(ctx.measureText(item.label).width);
    if (row.length > 0 && x + w > maxWidth) {
      rows.push({ items: row });
      row = [];
      x = 0;
    }
    row.push({ item, x, w });
    x += w + 18;
  }
  if (row.length > 0) rows.push({ items: row });
  return rows;
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  if (typeof canvas.toBlob === "function") {
    return new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("PNG export failed"));
      }, "image/png");
    });
  }
  const url = typeof canvas.toDataURL === "function" ? canvas.toDataURL("image/png") : "";
  if (!url) return Promise.reject(new Error("PNG export failed"));
  const comma = url.indexOf(",");
  const b64 = comma >= 0 ? url.slice(comma + 1) : "";
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return Promise.resolve(new Blob([bytes], { type: "image/png" }));
}

/**
 * Compose a 2x Survey Sheet PNG of `card` with title, legend, plot, notes and source handle.
 * Custom charts export via `opts.customPng` (`Custom.vue`'s `toPng`); built-in charts export
 * from their live canvases, SVGs and annotations. Output is strictly <= 8,000 px per side
 * and <= 32,000,000 pixels total.
 */
export async function composePng(card: HTMLElement, opts: ComposePngOptions): Promise<Blob> {
  await waitForPublicSans();
  const colors = readThemeColors(card, opts.theme);
  const requestedScale = opts.scale ?? 2;
  const padX = 16;
  const padTop = 14;
  const padBottom = 14;

  const plotBox = card.querySelector<HTMLElement>(".chart-card__plot") ?? card;
  const plotRect = plotBox.getBoundingClientRect();

  // Compute logical plot width and height (whole width, never clipped by horizontal scroll).
  let customDecoded: DecodedImg | null = null;
  let plotW = Math.max(plotBox.scrollWidth || 0, plotBox.clientWidth || 0, Math.ceil(plotRect.width) || 0);
  let plotH = Math.max(plotBox.scrollHeight || 0, plotBox.clientHeight || 0, Math.ceil(plotRect.height) || 0);

  if (opts.customPng) {
    // Request Vega's native PNG at clamped scale in [1, 3]; exact composition clamp runs below.
    const roughW = Math.max(plotW || 600, 1);
    const roughH = Math.max(plotH || 360, 1);
    const vegaScale = Math.min(3, Math.max(1, clampExportScale(roughW + padX * 2, roughH + 120, requestedScale)));
    const blob = await opts.customPng(vegaScale);
    customDecoded = await decodeBlob(blob);
    plotW = Math.max(1, Math.round(customDecoded.width / vegaScale));
    plotH = Math.max(1, Math.round(customDecoded.height / vegaScale));
  } else {
    // Ensure width/height cover any child canvas or SVG that extends wider than the card.
    const scroller = plotBox.querySelector<HTMLElement>(".custom__scroll");
    const scrollOffsetX = scroller ? scroller.scrollLeft : 0;
    for (const el of plotBox.querySelectorAll<HTMLElement | SVGElement>("canvas, svg")) {
      if (el.closest(".legend-key")) continue;
      const r = el.getBoundingClientRect();
      const right = r.right - plotRect.left + scrollOffsetX;
      const bottom = r.bottom - plotRect.top;
      if (right > plotW) plotW = Math.ceil(right);
      if (bottom > plotH) plotH = Math.ceil(bottom);
    }
    if (plotW < 1) plotW = 560;
    if (plotH < 1) plotH = 220;
  }

  // Measure chrome heights using a scratch canvas context.
  const measureCanvas = document.createElement("canvas");
  const mctx = measureCanvas.getContext("2d");
  if (!mctx) {
    customDecoded?.close?.();
    throw new Error("2D canvas context unavailable");
  }

  const contentW = Math.max(240, plotW);
  const titleText = (opts.title ?? "").trim();
  const sourceText = (opts.source ?? "").trim();
  const legendItems = opts.legend !== undefined ? opts.legend : extractLegendFromDom(card, colors);
  const notes = collectNotes(card, opts);

  mctx.font = `400 12.5px ${FONT_FAMILY}`;
  const sourceW = sourceText ? Math.ceil(mctx.measureText(sourceText).width) : 0;
  mctx.font = `500 13px ${FONT_FAMILY}`;
  const titleMaxW = sourceW > 0 ? Math.max(120, contentW - sourceW - 16) : contentW;
  const titleLines = titleText ? wrapLines(mctx, titleText, titleMaxW) : [];
  const headerH = titleLines.length || sourceText ? Math.max(20, titleLines.length * 18) + 10 : 0;

  // Exclude in-DOM legend area height from built-in plotH if we draw our own clean legend below.
  let builtInPlotH = plotH;
  if (!customDecoded) {
    const domLegend = plotBox.querySelector<HTMLElement>(".renderer__legend, .multiples__legend");
    if (domLegend) {
      const lr = domLegend.getBoundingClientRect();
      if (lr.height > 0 && lr.top >= plotRect.top) {
        builtInPlotH = Math.max(40, Math.ceil(lr.top - plotRect.top));
      }
    }
  }

  // Pre-plan wrapped built-in text (facet names, KPI labels/change, unmatched notes) so
  // the picture grows whenever wrapped text needs more lines than the DOM box held.
  const builtInPlan = customDecoded ? null : planBuiltInLayout(mctx, plotBox, plotRect, contentW, builtInPlotH);
  if (builtInPlan) builtInPlotH = builtInPlan.totalHeight;

  const legendRows = layoutLegendRows(mctx, legendItems, contentW);
  const legendH = legendRows.length ? 8 + legendRows.length * 18 : 0;

  mctx.font = `400 12px ${FONT_FAMILY}`;
  const wrappedNotes: string[] = [];
  for (const n of notes) wrappedNotes.push(...wrapLines(mctx, n, contentW));
  const notesH = wrappedNotes.length ? 8 + wrappedNotes.length * 16 : 0;

  const logicalW = contentW + padX * 2;
  const logicalH = padTop + 1 + headerH + builtInPlotH + legendH + notesH + 10 + 1 + padBottom;
  const effScale = clampExportScale(logicalW, logicalH, requestedScale);
  const outW = Math.min(MAX_PNG_SIDE, Math.max(1, Math.floor(logicalW * effScale)));
  const outH = Math.min(MAX_PNG_SIDE, Math.max(1, Math.floor(logicalH * effScale)));

  const out = document.createElement("canvas");
  out.width = outW;
  out.height = outH;
  const ctx = out.getContext("2d");
  if (!ctx) {
    customDecoded?.close?.();
    throw new Error("2D canvas context unavailable");
  }

  try {
    ctx.scale(outW / logicalW, outH / logicalH);

    // 1. Survey paper background.
    ctx.fillStyle = colors.paper;
    ctx.fillRect(0, 0, logicalW, logicalH);

    // 2. Top ink hairline rule.
    let y = padTop;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, y + 0.5);
    ctx.lineTo(logicalW - padX, y + 0.5);
    ctx.stroke();
    y += 10;

    // 3. Caption: title left, source handle/model right.
    if (titleLines.length || sourceText) {
      ctx.textBaseline = "top";
      if (titleLines.length) {
        ctx.font = `500 13px ${FONT_FAMILY}`;
        ctx.fillStyle = colors.ink;
        ctx.textAlign = "left";
        for (let i = 0; i < titleLines.length; i++) {
          ctx.fillText(titleLines[i]!, padX, y + i * 18);
        }
      }
      if (sourceText) {
        ctx.font = `400 12.5px ${FONT_FAMILY}`;
        ctx.fillStyle = colors.ink2;
        ctx.textAlign = "right";
        ctx.fillText(sourceText, logicalW - padX, y);
      }
      y += Math.max(20, titleLines.length * 18) + 2;
    }

    // 4. Plot region.
    const plotOriginX = padX;
    const plotOriginY = y;

    if (customDecoded) {
      ctx.drawImage(customDecoded.source, plotOriginX, plotOriginY, plotW, plotH);
    } else {
      const targetDpr = Math.min(3, Math.max(typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1, effScale));
      await drawBuiltInPlot(ctx, plotBox, plotRect, plotOriginX, plotOriginY, contentW, colors, builtInPlan!, targetDpr);
    }
    y += builtInPlotH;

    // 5. Legend rows.
    if (legendRows.length) {
      y += 8;
      ctx.font = `400 12px ${FONT_FAMILY}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const row of legendRows) {
        const midY = y + 8;
        for (const entry of row.items) {
          drawLegendSwatch(ctx, entry.item, padX + entry.x, midY);
          ctx.fillStyle = colors.ink2;
          ctx.fillText(entry.item.label, padX + entry.x + 26, midY);
        }
        y += 18;
      }
    }

    // 6. Notes (payload notes, downsampled, cutoff).
    if (wrappedNotes.length) {
      y += 8;
      ctx.font = `400 12px ${FONT_FAMILY}`;
      ctx.fillStyle = colors.ink2;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (const line of wrappedNotes) {
        ctx.fillText(line, padX, y);
        y += 16;
      }
    }

    // 7. Bottom closing rule.
    y += 10;
    ctx.strokeStyle = colors.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, y + 0.5);
    ctx.lineTo(logicalW - padX, y + 0.5);
    ctx.stroke();

    return await canvasToBlob(out);
  } finally {
    customDecoded?.close?.();
  }
}

type FacetPlan = {
  el: HTMLElement;
  ruleX1: number;
  ruleX2: number;
  ruleY: number;
  nameX: number;
  nameY: number;
  nameLines: string[];
  rowShift: number;
  innerShift: number;
};

type KpiPlan = {
  valueLines: { x: number; y: number; lines: string[] } | null;
  labelLines: { x: number; y: number; lines: string[] } | null;
  change: {
    x: number;
    y: number;
    pctText: string;
    pctWidth: number;
    sameLineRest: string;
    wrappedRest: string[];
  } | null;
};

type UnmatchedPlan = { x: number; y: number; lines: string[] }[];

type BuiltInLayoutPlan = {
  totalHeight: number;
  facets: FacetPlan[];
  facetShiftOf: Map<HTMLElement, number>;
  kpi: KpiPlan | null;
  unmatched: UnmatchedPlan;
};

const FACET_LINE_H = 17;
const KPI_VAL_LINE_H = 36;
const KPI_LABEL_LINE_H = 17;
const KPI_CHANGE_LINE_H = 18;
const SMALL_LINE_H = 15;

function planBuiltInLayout(
  ctx: CanvasRenderingContext2D,
  plotBox: HTMLElement,
  plotRect: DOMRect,
  contentW: number,
  baseHeight: number,
): BuiltInLayoutPlan {
  let totalHeight = baseHeight;
  const facets: FacetPlan[] = [];
  const facetShiftOf = new Map<HTMLElement, number>();

  // 1. SmallMultiples facets: wrap long facet names within their facet column width and
  //    track any extra height per visual row so nothing overlaps vertically or horizontally.
  const facetEls = [...plotBox.querySelectorAll<HTMLElement>(".multiples__facet")];
  if (facetEls.length > 0) {
    ctx.font = `600 12.5px ${FONT_FAMILY}`;
    type RawFacet = {
      el: HTMLElement;
      fr: DOMRect;
      nr: DOMRect | null;
      lines: string[];
      extra: number;
      rowKey: number;
    };
    const raw: RawFacet[] = facetEls.map((el) => {
      const fr = el.getBoundingClientRect();
      const nameEl = el.querySelector<HTMLElement>(".multiples__name");
      const nr = nameEl ? nameEl.getBoundingClientRect() : null;
      const text = nameEl?.textContent?.trim() ?? "";
      const maxW = Math.max(40, nr?.width || fr.width || contentW);
      const lines = text ? wrapLines(ctx, text, maxW) : [];
      const neededH = lines.length * FACET_LINE_H;
      const actualH = nr ? Math.max(FACET_LINE_H, nr.height) : FACET_LINE_H;
      const extra = Math.max(0, Math.ceil(neededH - actualH));
      return { el, fr, nr, lines, extra, rowKey: Math.round((fr.top - plotRect.top) / 8) };
    });

    const rowKeys = [...new Set(raw.map((r) => r.rowKey))].sort((a, b) => a - b);
    const rowExtra = new Map<number, number>();
    for (const rk of rowKeys) {
      rowExtra.set(rk, Math.max(0, ...raw.filter((r) => r.rowKey === rk).map((r) => r.extra)));
    }
    const rowShift = new Map<number, number>();
    let accum = 0;
    for (const rk of rowKeys) {
      rowShift.set(rk, accum);
      accum += rowExtra.get(rk) ?? 0;
    }
    totalHeight = Math.max(totalHeight, baseHeight + accum);

    for (const r of raw) {
      const rs = rowShift.get(r.rowKey) ?? 0;
      const innerShift = rs + r.extra;
      facetShiftOf.set(r.el, innerShift);
      facets.push({
        el: r.el,
        ruleX1: r.fr.left - plotRect.left,
        ruleX2: r.fr.right - plotRect.left,
        ruleY: r.fr.top - plotRect.top + rs,
        nameX: (r.nr ? r.nr.left : r.fr.left) - plotRect.left,
        nameY: (r.nr ? r.nr.top : r.fr.top) - plotRect.top + rs,
        nameLines: r.lines,
        rowShift: rs,
        innerShift,
      });
      const facetBottom = r.fr.bottom - plotRect.top + innerShift;
      if (facetBottom > totalHeight) totalHeight = Math.ceil(facetBottom);
    }
  }

  // 2. KPI text: wrap value/label/change within available width, break long words,
  //    grow height when wrapped text needs more lines, and keep percentage bold.
  let kpi: KpiPlan | null = null;
  const kpiRoot = plotBox.querySelector<HTMLElement>(".kpi");
  if (kpiRoot) {
    let shiftY = 0;
    let valueLines: KpiPlan["valueLines"] = null;
    let labelLines: KpiPlan["labelLines"] = null;
    let change: KpiPlan["change"] = null;

    const valEl = kpiRoot.querySelector<HTMLElement>(".kpi__value");
    if (valEl && valEl.textContent?.trim()) {
      const vr = valEl.getBoundingClientRect();
      const x = Math.max(0, vr.left - plotRect.left);
      const y = Math.max(0, vr.top - plotRect.top);
      const maxW = Math.max(60, Math.min(vr.width || contentW, contentW - x));
      ctx.font = `600 32px ${FONT_FAMILY}`;
      const lines = wrapLines(ctx, valEl.textContent.trim(), maxW);
      valueLines = { x, y, lines };
      const extra = Math.max(0, Math.ceil(lines.length * KPI_VAL_LINE_H - Math.max(KPI_VAL_LINE_H, vr.height)));
      shiftY += extra;
      totalHeight = Math.max(totalHeight, Math.ceil(y + lines.length * KPI_VAL_LINE_H + 4));
    }

    const labEl = kpiRoot.querySelector<HTMLElement>(".kpi__label");
    if (labEl && labEl.textContent?.trim()) {
      const lr = labEl.getBoundingClientRect();
      const x = Math.max(0, lr.left - plotRect.left);
      const y = Math.max(0, lr.top - plotRect.top) + shiftY;
      const availW = Math.max(40, contentW - x);
      const maxW = lr.width > 0 ? Math.min(lr.width, availW) : availW;
      ctx.font = `400 12.5px ${FONT_FAMILY}`;
      const lines = wrapLines(ctx, labEl.textContent.trim(), maxW);
      labelLines = { x, y, lines };
      const extra = Math.max(0, Math.ceil(lines.length * KPI_LABEL_LINE_H - Math.max(KPI_LABEL_LINE_H, lr.height)));
      shiftY += extra;
      totalHeight = Math.max(totalHeight, Math.ceil(y + lines.length * KPI_LABEL_LINE_H + 4));
    }

    const chgEl = kpiRoot.querySelector<HTMLElement>(".kpi__change");
    if (chgEl && chgEl.textContent?.trim()) {
      const cr = chgEl.getBoundingClientRect();
      const x = Math.max(0, cr.left - plotRect.left);
      const y = Math.max(0, cr.top - plotRect.top) + shiftY;
      const availW = Math.max(40, contentW - x);
      const pctEl = chgEl.querySelector<HTMLElement>(".kpi__pct");
      const pctText = pctEl?.textContent?.trim() ?? "";
      const fullText = chgEl.textContent.replace(/\s+/g, " ").trim();
      const restRaw = pctText && fullText.startsWith(pctText) ? fullText.slice(pctText.length) : pctText ? "" : fullText;

      ctx.font = `600 13px ${FONT_FAMILY}`;
      const pctWidth = pctText ? ctx.measureText(pctText).width : 0;
      ctx.font = `400 13px ${FONT_FAMILY}`;
      let sameLineRest = "";
      let wrappedRest: string[] = [];
      if (restRaw) {
        if (pctWidth + ctx.measureText(restRaw).width <= availW) {
          sameLineRest = restRaw;
        } else {
          wrappedRest = wrapLines(ctx, restRaw.trim(), availW);
        }
      }
      change = { x, y, pctText, pctWidth, sameLineRest, wrappedRest };
      const chgLines = (pctText || sameLineRest ? 1 : 0) + wrappedRest.length;
      totalHeight = Math.max(totalHeight, Math.ceil(y + Math.max(1, chgLines) * KPI_CHANGE_LINE_H + 4));
    }

    kpi = { valueLines, labelLines, change };
  }

  // 3. Unmatched map notes: wrap cleanly within contentW.
  const unmatched: UnmatchedPlan = [];
  ctx.font = `400 11px ${FONT_FAMILY}`;
  for (const el of plotBox.querySelectorAll<HTMLElement>(".map__unmatched")) {
    const text = el.textContent?.trim();
    if (!text) continue;
    const r = el.getBoundingClientRect();
    const x = Math.max(0, r.left - plotRect.left);
    const y = Math.max(0, r.top - plotRect.top);
    const lines = wrapLines(ctx, text, Math.max(40, contentW - x));
    unmatched.push({ x, y, lines });
    totalHeight = Math.max(totalHeight, Math.ceil(y + lines.length * SMALL_LINE_H + 4));
  }

  return { totalHeight, facets, facetShiftOf, kpi, unmatched };
}

async function drawBuiltInPlot(
  ctx: CanvasRenderingContext2D,
  plotBox: HTMLElement,
  plotRect: DOMRect,
  originX: number,
  originY: number,
  _contentW: number,
  colors: ThemeColors,
  plan: BuiltInLayoutPlan,
  targetDpr: number,
): Promise<void> {
  const shiftFor = (el: Element): number => {
    const facet = el.closest<HTMLElement>(".multiples__facet");
    return facet ? (plan.facetShiftOf.get(facet) ?? 0) : 0;
  };

  // Draw facet headings (wrapped within facet column width) and top rules (SmallMultiples).
  for (const f of plan.facets) {
    if (f.ruleX2 > f.ruleX1) {
      ctx.strokeStyle = colors.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(originX + f.ruleX1, originY + f.ruleY + 0.5);
      ctx.lineTo(originX + f.ruleX2, originY + f.ruleY + 0.5);
      ctx.stroke();
    }
    if (f.nameLines.length) {
      ctx.font = `600 12.5px ${FONT_FAMILY}`;
      ctx.fillStyle = colors.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (let i = 0; i < f.nameLines.length; i++) {
        ctx.fillText(f.nameLines[i]!, originX + f.nameX, originY + f.nameY + i * FACET_LINE_H);
      }
    }
  }

  // Draw canvases (uPlot line/area/fan/scatter, heatmap, map, KPI sparkline).
  // Boost `useCanvas`-managed renderers (Heatmap, Map, Scatter density) to targetDpr
  // on 1x screens so exported PNGs are crisp, then restore immediately.
  const nativeDpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  for (const c of plotBox.querySelectorAll<HTMLCanvasElement>("canvas")) {
    const r = c.getBoundingClientRect();
    if (r.width < 1 || r.height < 1 || c.width < 1 || c.height < 1) continue;
    const boosted = targetDpr > nativeDpr && redrawCanvasAtDpr(c, targetDpr);
    try {
      ctx.drawImage(c, originX + (r.left - plotRect.left), originY + (r.top - plotRect.top) + shiftFor(c), r.width, r.height);
    } finally {
      if (boosted) redrawCanvasAtDpr(c, undefined);
    }
  }

  // Draw plot SVGs (Bar, Histogram, Box, SmallMultiples bars) skipping LegendKey icons.
  for (const svg of plotBox.querySelectorAll<SVGSVGElement>("svg")) {
    if (svg.closest(".legend-key")) continue;
    const r = svg.getBoundingClientRect();
    const w = Math.round(r.width) || Number(svg.getAttribute("width")) || 0;
    const h = Math.round(r.height) || Number(svg.getAttribute("height")) || 0;
    if (w < 1 || h < 1) continue;
    const img = await svgToImage(svg, w, h);
    if (img) {
      ctx.drawImage(img.source, originX + (r.left - plotRect.left), originY + (r.top - plotRect.top) + shiftFor(svg), w, h);
    }
  }

  // Draw KPI text elements (wrapped, bold percentage in ink + regular comparison in ink-2).
  if (plan.kpi) {
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    if (plan.kpi.valueLines) {
      ctx.font = `600 32px ${FONT_FAMILY}`;
      ctx.fillStyle = colors.ink;
      for (let i = 0; i < plan.kpi.valueLines.lines.length; i++) {
        ctx.fillText(plan.kpi.valueLines.lines[i]!, originX + plan.kpi.valueLines.x, originY + plan.kpi.valueLines.y + i * KPI_VAL_LINE_H);
      }
    }
    if (plan.kpi.labelLines) {
      ctx.font = `400 12.5px ${FONT_FAMILY}`;
      ctx.fillStyle = colors.ink2;
      for (let i = 0; i < plan.kpi.labelLines.lines.length; i++) {
        ctx.fillText(plan.kpi.labelLines.lines[i]!, originX + plan.kpi.labelLines.x, originY + plan.kpi.labelLines.y + i * KPI_LABEL_LINE_H);
      }
    }
    if (plan.kpi.change) {
      const ch = plan.kpi.change;
      if (ch.pctText) {
        ctx.font = `600 13px ${FONT_FAMILY}`;
        ctx.fillStyle = colors.ink;
        ctx.fillText(ch.pctText, originX + ch.x, originY + ch.y);
      }
      if (ch.sameLineRest) {
        ctx.font = `400 13px ${FONT_FAMILY}`;
        ctx.fillStyle = colors.ink2;
        ctx.fillText(ch.sameLineRest, originX + ch.x + ch.pctWidth, originY + ch.y);
      }
      if (ch.wrappedRest.length) {
        ctx.font = `400 13px ${FONT_FAMILY}`;
        ctx.fillStyle = colors.ink2;
        const startY = ch.y + (ch.pctText ? KPI_CHANGE_LINE_H : 0);
        for (let i = 0; i < ch.wrappedRest.length; i++) {
          ctx.fillText(ch.wrappedRest[i]!, originX + ch.x, originY + startY + i * KPI_CHANGE_LINE_H);
        }
      }
    }
  }

  // Draw Heatmap / Scatter-density HTML axis labels.
  const labelSels = [".hm__ylab", ".hm__xlab", ".dens__x", ".dens__y"];
  ctx.font = `400 11px ${FONT_FAMILY}`;
  ctx.fillStyle = colors.ink2;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  for (const el of plotBox.querySelectorAll<HTMLElement>(labelSels.join(","))) {
    const text = el.textContent?.trim();
    if (!text) continue;
    const r = el.getBoundingClientRect();
    ctx.fillText(text, originX + (r.left - plotRect.left), originY + (r.top - plotRect.top));
  }

  // Draw wrapped unmatched map notes.
  for (const u of plan.unmatched) {
    for (let i = 0; i < u.lines.length; i++) {
      ctx.fillText(u.lines[i]!, originX + u.x, originY + u.y + i * SMALL_LINE_H);
    }
  }

  // Draw sequential color scale bars (Heatmap, Map, Scatter density).
  for (const seq of plotBox.querySelectorAll<HTMLElement>(".seq")) {
    const bar = seq.querySelector<HTMLElement>(".seq__bar");
    if (bar) {
      const br = bar.getBoundingClientRect();
      if (br.width > 0 && br.height > 0) {
        const bx = originX + (br.left - plotRect.left);
        const by = originY + (br.top - plotRect.top);
        const grad = ctx.createLinearGradient(bx, by, bx + br.width, by);
        colors.seq.forEach((c, i) => grad.addColorStop(i / Math.max(1, colors.seq.length - 1), c));
        ctx.fillStyle = grad;
        ctx.fillRect(bx, by, br.width, br.height);
      }
    }
    ctx.font = `400 11px ${FONT_FAMILY}`;
    ctx.fillStyle = colors.ink2;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    for (const tick of seq.querySelectorAll<HTMLElement>(".seq__tick")) {
      const tr = tick.getBoundingClientRect();
      ctx.fillText(tick.textContent?.trim() ?? "", originX + (tr.left - plotRect.left), originY + (tr.top - plotRect.top));
    }
  }
}
