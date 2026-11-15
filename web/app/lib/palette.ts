// Single source of the categorical and sequential colours (Ruling R-W1).
// Survey red (#c8322b) is reserved for agent predictions and is never used here.
// Task 4 checks colour-blind distinctness and may adjust the values.

export type Theme = "light" | "night";

export const CATEGORICAL: Readonly<Record<Theme, readonly string[]>> = {
  light: ["#2f6fa8", "#9a5b2a", "#5f8a3c", "#7a5c9e", "#c49a1a", "#2a8a8a"],
  night: ["#6fa8dc", "#d2955a", "#9cc46a", "#b49ad6", "#e0bf52", "#5fc0c0"],
};

// Hypsometric tints, low to high: pale lowland green through buff to brown.
const SEQ: Record<Theme, string[]> = {
  light: ["#e8efd8", "#cfe0b4", "#e6dda4", "#d9b873", "#b9824a", "#8a5226"],
  night: ["#1f2b2a", "#2f4a3a", "#566b3e", "#8a8442", "#b08446", "#d9a05f"],
};

const toRgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Colour for t in [0, 1] (clamped), interpolated across the hypsometric stops. */
export function sequential(t: number, theme: Theme): string {
  const stops = SEQ[theme];
  const c = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const pos = c * (stops.length - 1);
  const i = Math.min(Math.floor(pos), stops.length - 2);
  const f = pos - i;
  const a = toRgb(stops[i]!);
  const b = toRgb(stops[i + 1]!);
  return "#" + a.map((v, k) => Math.round(v + (b[k]! - v) * f).toString(16).padStart(2, "0")).join("");
}
