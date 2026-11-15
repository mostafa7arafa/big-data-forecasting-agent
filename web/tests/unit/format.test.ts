import { describe, expect, it } from "vitest";
import {
  formatCompact,
  formatCost,
  formatDuration,
  formatPercent,
  formatTokens,
} from "../../app/lib/format";

describe("format", () => {
  it("formatCompact", () => {
    expect(formatCompact(3930000)).toBe("3.93M");
    expect(formatCompact(12400)).toBe("12.4K");
    expect(formatCompact(999)).toBe("999");
    expect(formatCompact(1_250_000_000)).toBe("1.25B");
    expect(formatCompact(-4200)).toBe("−4.2K");
    expect(formatCompact(null)).toBe("—");
    expect(formatCompact(0)).toBe("0");
    expect(formatCompact(999_950)).toBe("1M");
    expect(formatCompact(999_999)).toBe("1M");
    expect(formatCompact(999_999_999)).toBe("1B");
    expect(formatCompact(999.7)).toBe("1K");
  });
  it("formatCost never shows null as zero", () => {
    expect(formatCost(0.0312)).toBe("$0.031");
    expect(formatCost(null)).toBe("cost n/a");
    expect(formatCost(1.5)).toBe("$1.50");
  });
  it("formatTokens", () => {
    expect(formatTokens(18412)).toBe("18,412");
    expect(formatTokens(null)).toBe("—");
  });
  it("formatDuration", () => {
    expect(formatDuration(1.94)).toBe("1.9 s");
    expect(formatDuration(184)).toBe("3:04");
    expect(formatDuration(null)).toBe("—");
  });
  it("formatPercent", () => {
    expect(formatPercent(0.123)).toBe("12.3%");
    expect(formatPercent(null)).toBe("—");
  });
});
