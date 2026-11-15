// Single source of the categorical and sequential colours (Ruling R-W1).
// web/app/assets/tokens.css carries the same values as --cat-1..6 and --seq-0..8;
// tests/unit/palette.test.ts fails if the two drift.
//
// Survey red is reserved for agent predictions and is never used here. The
// categorical six sit on a lightness x blue-yellow grid so they stay at least 0.08
// apart in OKLab under normal vision and under deuteranopia and protanopia
// (Machado 2009, severity 1.0), and each reads at 3:1 or better on its paper.

export type Theme = "light" | "night";

// Water blue, umber, woodland green, plum, ochre, teal.
export const CATEGORICAL: Readonly<Record<Theme, readonly string[]>> = {
  light: ["#2f6fa8", "#663c19", "#467328", "#543a78", "#aa881d", "#3d929e"],
  night: ["#74a9de", "#90561c", "#8fb96a", "#8a6fb6", "#e6cc80", "#a3d0cf"],
};

// Hypsometric tints, low to high, evenly spaced in OKLab lightness (monotone, so a
// value reads without hue): light runs pale lowland green through buff to umber;
// night rises from the ground through moss and ochre to a lifted sand.
export const SEQUENTIAL: Readonly<Record<Theme, readonly string[]>> = {
  light: ["#e7f4db", "#d4dfb6", "#c6c890", "#bdaf6f", "#b59551", "#aa7c3e", "#9d6330", "#875027", "#713e1e"],
  night: ["#112621", "#1f3b2b", "#375031", "#546435", "#767739", "#9b8943", "#c19a54", "#dcb072", "#f7c790"],
};

const toRgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Colour for t in [0, 1] (clamped; NaN reads as 0), interpolated across the stops. */
export function sequential(t: number, theme: Theme): string {
  const stops = SEQUENTIAL[theme];
  const c = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const pos = c * (stops.length - 1);
  const i = Math.min(Math.floor(pos), stops.length - 2);
  const f = pos - i;
  const a = toRgb(stops[i]!);
  const b = toRgb(stops[i + 1]!);
  return "#" + a.map((v, k) => Math.round(v + (b[k]! - v) * f).toString(16).padStart(2, "0")).join("");
}
