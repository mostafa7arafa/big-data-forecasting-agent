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
  it("fetches a table page with optional sort and desc", async () => {
    const tablePayload = {
      version: 1,
      chart_id: "c_0123456789",
      kind: "table",
      dataset: "demo",
      cutoff: null,
      title: "Sample",
      notes: [],
      downsampled: null,
      spec: { kind: "table", title: "Sample", handle: "r_1", columns: null },
      data: {
        columns: [{ name: "n", type: "integer", unit: null }],
        rows: [[1], [2]],
        page: 1,
        page_size: 1000,
        total: 1002,
        shown: 1002,
      },
    };
    const f = vi.fn(async () => json(200, tablePayload));
    vi.stubGlobal("fetch", f);
    const a = api("http://h/");
    const p1 = await a.table("demo", "full", "c_0123456789", { page: 0 });
    expect(p1.kind).toBe("table");
    expect(f.mock.calls[0]![0]).toBe("http://h/charts/demo/full/c_0123456789?page=0");
    await a.table("demo", "2026-06-30", "c_0123456789", { page: 2, sort: "n", desc: true });
    expect(f.mock.calls[1]![0]).toBe("http://h/charts/demo/2026-06-30/c_0123456789?page=2&sort=n&desc=true");
    await a.table("demo", "full", "c_0123456789", { page: 0, sort: "n", desc: false });
    expect(f.mock.calls[2]![0]).toBe("http://h/charts/demo/full/c_0123456789?page=0&sort=n&desc=false");
  });
  it("rejects non-table payloads from api().table()", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(readFileSync(FIX, "utf8"), { status: 200 })));
    await expect(api("http://h").table("demo", "full", "c_1", { page: 0 })).rejects.toThrow(/table/);
  });
  it("builds csvUrl carrying the current sort or omitting it for original order", () => {
    const a = api("http://h/");
    expect(a.csvUrl("demo", "full", "c_1")).toBe("http://h/charts/demo/full/c_1/csv");
    expect(a.csvUrl("demo", "full", "c_1", {})).toBe("http://h/charts/demo/full/c_1/csv");
    expect(a.csvUrl("demo", "full", "c_1", { sort: "col a", desc: false })).toBe(
      "http://h/charts/demo/full/c_1/csv?sort=col+a&desc=false",
    );
    expect(a.csvUrl("demo", "2026-06-30", "c_1", { sort: "amount", desc: true })).toBe(
      "http://h/charts/demo/2026-06-30/c_1/csv?sort=amount&desc=true",
    );
    expect(api("").csvUrl("demo", "full", "c_1", { sort: "x", desc: true })).toBe(
      "/charts/demo/full/c_1/csv?sort=x&desc=true",
    );
  });
  it("posts switchChart with kind and returns new chart_id or surfaces server hint on 400", async () => {
    const f = vi
      .fn()
      .mockResolvedValueOnce(json(200, { chart_id: "c_2b3c4d5e6f" }))
      .mockResolvedValueOnce(json(400, { error: "cannot switch a scatter chart to 'bar'", hint: "available: table" }));
    vi.stubGlobal("fetch", f);
    const a = api("http://h/");
    const res = await a.switchChart("demo", "2026-06-30", "c_1a2b3c4d5e", "bar");
    expect(res).toEqual({ chart_id: "c_2b3c4d5e6f" });
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://h/charts/demo/2026-06-30/c_1a2b3c4d5e/switch");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ kind: "bar" });
    await expect(a.switchChart("demo", "full", "c_1a2b3c4d5e", "bar")).rejects.toMatchObject({
      status: 400,
      error: "cannot switch a scatter chart to 'bar'",
      hint: "available: table",
    });
  });
});
