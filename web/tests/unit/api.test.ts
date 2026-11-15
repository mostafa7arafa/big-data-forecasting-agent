import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, segmentOf } from "../../app/lib/api";

const FIX = fileURLToPath(new URL("../../../tests/fixtures/charts/line.json", import.meta.url));

afterEach(() => vi.unstubAllGlobals());
const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("api", () => {
  it("throws ApiError carrying the server's error and hint", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json(404, { error: "unknown segment", hint: "use 'full'" })));
    await expect(api("http://h").chart("demo", "x", "c_0123456789", { width: 640 })).rejects.toMatchObject({
      status: 404,
      error: "unknown segment",
      hint: "use 'full'",
    });
    await expect(api("http://h").meta()).rejects.toBeInstanceOf(ApiError);
  });
  it("builds the chart url and parses the payload", async () => {
    const f = vi.fn(async () => new Response(readFileSync(FIX, "utf8"), { status: 200 }));
    vi.stubGlobal("fetch", f);
    const p = await api("http://h/").chart("demo", "2026-06-30", "c_0123456789", { width: 640 });
    expect(p.kind).toBe("line");
    expect(f.mock.calls[0]![0]).toBe("http://h/charts/demo/2026-06-30/c_0123456789?width=640");
  });
  it("adds from and to, and builds reveal and geo urls", async () => {
    const f = vi.fn(async () => json(200, { series: [] }));
    vi.stubGlobal("fetch", f);
    const a = api("http://h");
    await a.chart("d", "full", "c_1", { width: 100, from: "2024-01-01", to: "2024-02-01" }).catch(() => {});
    expect(f.mock.calls[0]![0]).toBe("http://h/charts/d/full/c_1?width=100&from=2024-01-01&to=2024-02-01");
    await a.reveal("d", "full", "c_1");
    expect(f.mock.calls[1]![0]).toBe("http://h/charts/d/full/c_1/reveal");
    await a.geo("d", "areas");
    expect(f.mock.calls[2]![0]).toBe("http://h/geo/d/areas");
  });
  it("posts feedback and accepts 204", async () => {
    const f = vi.fn(async () => new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", f);
    await api("http://h").feedback({ thread_id: "t", run_id: "r", rating: "up" });
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://h/feedback");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ thread_id: "t", run_id: "r", rating: "up" });
  });
  it("wraps a network failure as ApiError status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("fail"); }));
    await expect(api("http://h").meta()).rejects.toMatchObject({ status: 0 });
  });
  it("segmentOf", () => {
    expect(segmentOf(null)).toBe("full");
    expect(segmentOf("2026-06-30")).toBe("2026-06-30");
    expect(segmentOf("2026-06-30T00:00:00")).toBe("2026-06-30");
  });
});
