// Number and time formatting. Unknown (null) is an em dash, or "cost n/a" for cost; never 0.

const DASH = "—";
const MINUS = "−";

/** Compact units: 3.93M, 12.4K, 1.25B; at most three significant digits. */
export function formatCompact(n: number | null): string {
  if (n === null || !Number.isFinite(n)) return DASH;
  const abs = Math.abs(n);
  const sign = n < 0 ? MINUS : "";
  const units: [number, string][] = [[1e9, "B"], [1e6, "M"], [1e3, "K"], [1, ""]];
  for (let i = 0; i < units.length; i++) {
    const [size, suffix] = units[i]!;
    if (abs < size && size !== 1) continue;
    const text = trim(abs / size);
    // Rounding can reach 1000 of this unit (999_950 -> "1000K"): move up one unit.
    if (Number(text) >= 1000 && i > 0) return `${sign}${trim(abs / units[i - 1]![0])}${units[i - 1]![1]}`;
    return `${sign}${text}${suffix}`;
  }
  return `${sign}${trim(abs)}`;
}

function trim(x: number): string {
  const digits = x >= 100 ? 0 : x >= 10 ? 1 : 2;
  return String(Number(x.toFixed(digits)));
}

export function formatTokens(n: number | null): string {
  return n === null ? DASH : Math.round(n).toLocaleString("en-US");
}

export function formatCost(usd: number | null): string {
  if (usd === null) return "cost n/a";
  // Rounds to $0.000 but is not free: say it is under a tenth of a cent.
  if (usd > 0 && usd < 0.0005) return "<$0.001";
  return usd >= 1 ? `$${usd.toFixed(2)}` : `$${usd.toFixed(3)}`;
}

/** Under a minute: "1.9 s"; otherwise m:ss. */
export function formatDuration(s: number | null): string {
  if (s === null || !Number.isFinite(s)) return DASH;
  if (s < 60) return `${s.toFixed(1)} s`;
  const total = Math.round(s);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

/** `x` is a fraction (0.123 gives "12.3%"). */
export function formatPercent(x: number | null): string {
  if (x === null || !Number.isFinite(x)) return DASH;
  return `${Number((x * 100).toFixed(1))}%`;
}
