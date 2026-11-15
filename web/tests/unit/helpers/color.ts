// Colour math for the token and palette tests. No dependency: the formulas are short.
//
// - WCAG 2.2 relative luminance and contrast ratio (https://www.w3.org/TR/WCAG22/#dfn-contrast-ratio).
// - OKLab (Björn Ottosson, 2020, https://bottosson.github.io/posts/oklab/); distance is
//   Euclidean in OKLab, where 0.02 is about one just-noticeable difference.
// - Colour-vision deficiency simulation: Machado, Oliveira and Fernandes, "A
//   Physiologically-based Model for Simulation of Color Vision Deficiency", IEEE TVCG
//   15(6), 2009. Matrices for severity 1.0 from the authors' published table
//   (https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/CVD_Simulation.html),
//   applied to linear-light sRGB and clamped to [0, 1].

export type Rgb = [number, number, number]; // 0..1, gamma-encoded sRGB
type Mat3 = readonly [Rgb, Rgb, Rgb];

export function hexToRgb(hex: string): Rgb {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) throw new Error(`not a #rrggbb colour: ${hex}`);
  const n = parseInt(m[1]!, 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toGamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const clamp01 = (c: number) => Math.min(1, Math.max(0, c));

export function luminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map(toLinear) as Rgb;
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

const mul = (m: Mat3, v: Rgb): Rgb => [
  m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
];

export const MACHADO_SEVERITY_1: Readonly<Record<"protanopia" | "deuteranopia", Mat3>> = {
  protanopia: [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
  ],
  deuteranopia: [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.01182, 0.04294, 0.968881],
  ],
};

export type Vision = "normal" | keyof typeof MACHADO_SEVERITY_1;

/** The colour as a viewer with this vision sees it, as gamma-encoded sRGB in 0..1. */
export function simulate(hex: string, vision: Vision): Rgb {
  const rgb = hexToRgb(hex);
  if (vision === "normal") return rgb;
  const lin = mul(MACHADO_SEVERITY_1[vision], rgb.map(toLinear) as Rgb);
  return lin.map((c) => toGamma(clamp01(c))) as Rgb;
}

export function oklab(rgb: Rgb): Rgb {
  const [r, g, b] = rgb.map(toLinear) as Rgb;
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** Euclidean OKLab distance between two colours as seen with the given vision. */
export function distance(a: string, b: string, vision: Vision = "normal"): number {
  const p = oklab(simulate(a, vision));
  const q = oklab(simulate(b, vision));
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

/** Custom properties per selector block of a plain CSS file (no nesting, no media). */
export function cssBlocks(css: string): Map<string, Record<string, string>> {
  const out = new Map<string, Record<string, string>>();
  const text = css.replace(/\/\*[\s\S]*?\*\//g, "");
  for (const m of text.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const vars: Record<string, string> = {};
    for (const d of m[2]!.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) vars[d[1]!] = d[2]!.trim();
    if (Object.keys(vars).length) out.set(m[1]!.trim().replace(/\s+/g, " "), vars);
  }
  return out;
}
