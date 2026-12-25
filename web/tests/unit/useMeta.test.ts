// useMeta (final review M5): /meta drives the pickers and unblocks the composer. A
// failed load (a server that starts slowly or restarts after the page loaded) is
// retried with backoff, and can be retried at once, instead of blocking until reload.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetMeta, useMeta } from "../../app/composables/useMeta";

const META = { datasets: [{ name: "demo" }], models: [{ spec: "p:m", label: "M" }], default_model: "p:m" };
const ok = () => new Response(JSON.stringify(META), { status: 200, headers: { "content-type": "application/json" } });

let fetchMock: ReturnType<typeof vi.fn>;
beforeEach(() => {
  vi.useFakeTimers();
  resetMeta();
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  resetMeta();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("useMeta", () => {
  it("retries a failed load by itself, and the error clears once it answers", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch")).mockResolvedValueOnce(ok());
    const m = useMeta("http://api.test");
    await vi.advanceTimersByTimeAsync(0);
    expect(m.error.value).toBeTruthy();
    expect(m.meta.value).toBeNull();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(m.meta.value).toMatchObject({ default_model: "p:m" });
    expect(m.error.value).toBeNull();
  });

  it("backs off between attempts and never stops trying", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    useMeta("http://api.test");
    await vi.advanceTimersByTimeAsync(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2 * 60_000);
    const calls = fetchMock.mock.calls.length;
    expect(calls).toBeGreaterThan(3);
    expect(calls).toBeLessThan(20);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(fetchMock.mock.calls.length).toBeGreaterThan(calls);
  });

  it("retry() tries again at once", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch")).mockResolvedValueOnce(ok());
    const m = useMeta("http://api.test");
    await vi.advanceTimersByTimeAsync(0);
    m.retry();
    await vi.advanceTimersByTimeAsync(0);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(m.meta.value).not.toBeNull();
  });
});
