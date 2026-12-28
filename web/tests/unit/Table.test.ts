// @vitest-environment happy-dom
// Table renderer (V1 Task 8): server-side sorting, paging, formatting, accessibility,
// single-line truncation, memory eviction off screen, CHART_MEMORY persistence, and
// ChartCard integration (no refetch on width change, never frozen).
import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { nextTick } from "vue";
import { CHART_MEMORY } from "../../app/composables/useUplot";
import type { TableCell, TableColumn, TableData } from "../../app/lib/payload";
import { computeColumnWidths, formatTableCell, isYearColumn } from "../../app/lib/tableFormat";
import Table from "../../app/components/charts/renderers/Table.vue";
import ChartCard from "../../app/components/charts/ChartCard.vue";

function makeTableData(overrides: Partial<TableData> = {}): TableData {
  return {
    columns: [
      { name: "name", type: "text", unit: null },
      { name: "amount", type: "number", unit: "USD" },
    ],
    rows: [
      ["alpha", 10.5],
      ["beta", 20],
    ],
    page: 0,
    page_size: 1000,
    total: 2,
    shown: 2,
    ...overrides,
  };
}

function makeTablePayload(data: TableData, extra: Record<string, unknown> = {}) {
  return {
    version: 1,
    chart_id: "c_0123456789",
    kind: "table",
    dataset: "demo",
    cutoff: null,
    title: "Revenue by region",
    notes: [],
    downsampled: null,
    spec: { kind: "table", title: "Revenue by region", handle: "r_1234567890", columns: null },
    data,
    ...extra,
  };
}

const jsonResponse = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

beforeEach(() => {
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: false,
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })) as unknown as typeof window.matchMedia;
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("table formatting (point 7)", () => {
  it("formats decimals with thousands separators and up to 6 significant decimals", () => {
    const col: TableColumn = { name: "v", type: "number", unit: "USD" };
    expect(formatTableCell(1234, col, false)).toBe("1,234");
    expect(formatTableCell(2500000, col, false)).toBe("2,500,000");
    expect(formatTableCell(1234.5, col, false)).toBe("1,234.5");
    expect(formatTableCell(1234.123456, col, false)).toBe("1,234.123456");
    expect(formatTableCell(1234.123456789, col, false)).toBe("1,234.123457");
    expect(formatTableCell(1234.1000001, col, false)).toBe("1,234.1");
    expect(formatTableCell(-0, col, false)).toBe("0");
    expect(formatTableCell(0.0000001234567, col, false)).not.toBe("0");
    // Exact Decimal strings preserve all integer digits and cap fractional digits at 6.
    expect(formatTableCell("99999999999999999999.12345678", col, false)).toBe(
      "99,999,999,999,999,999,999.123457",
    );
    expect(formatTableCell("1234.50000000", col, false)).toBe("1,234.5");
  });

  it("keeps every digit of big-integer strings with thousands separators", () => {
    const col: TableColumn = { name: "id", type: "integer", unit: null };
    expect(formatTableCell("9007199254740993", col, false)).toBe("9,007,199,254,740,993");
    expect(formatTableCell("-900719925474099312345", col, false)).toBe("-900,719,925,474,099,312,345");
    expect(formatTableCell(2500000, col, false)).toBe("2,500,000");
  });

  it("suppresses separators for integer columns whose non-null values all lie in 1900..2100", () => {
    const col: TableColumn = { name: "yr", type: "integer", unit: null };
    expect(isYearColumn(col, [2023, 2024, null, 2025])).toBe(true);
    expect(isYearColumn(col, [1900, 2100])).toBe(true);
    expect(isYearColumn(col, [1899, 2024])).toBe(false);
    expect(isYearColumn(col, [2024, 2101])).toBe(false);
    expect(isYearColumn(col, [42, 2024])).toBe(false);
    expect(isYearColumn({ name: "v", type: "number", unit: null }, [2024, 2025])).toBe(false);
    expect(formatTableCell(2025, col, true)).toBe("2025");
    expect(formatTableCell(2025, col, false)).toBe("2,025");
  });

  it("formats dates verbatim, booleans as true/false, empty string as empty, and null as dash with accessible no value", () => {
    const data = makeTableData({
      columns: [
        { name: "year", type: "integer", unit: null },
        { name: "count", type: "integer", unit: null },
        { name: "big", type: "integer", unit: null },
        { name: "rate", type: "number", unit: "USD" },
        { name: "dt", type: "date", unit: null },
        { name: "ok", type: "boolean", unit: null },
        { name: "note", type: "text", unit: null },
      ],
      rows: [
        [2025, 2500000, "9007199254740993", 1234.5678912, "2026-06-30T14:30:00", true, ""],
        [2026, null, null, null, "0044-03-15", false, null],
      ],
      total: 2,
      shown: 2,
    });
    const w = mount(Table, { props: { data, title: "Types" } });
    const headers = w.findAll("thead th");
    expect(headers[3]!.text()).toContain("rate");
    expect(headers[3]!.text()).toContain("USD");
    expect(headers[3]!.attributes("data-align")).toBe("right");

    const r0 = w.findAll("tbody tr")[0]!.findAll("td");
    expect(r0[0]!.text()).toBe("2025");
    expect(r0[0]!.attributes("data-align")).toBe("right");
    expect(r0[1]!.text()).toBe("2,500,000");
    expect(r0[1]!.attributes("data-align")).toBe("right");
    expect(r0[2]!.text()).toBe("9,007,199,254,740,993");
    expect(r0[3]!.text()).toBe("1,234.567891");
    expect(r0[3]!.text()).not.toContain("USD"); // unit is in the header only
    expect(r0[4]!.text()).toBe("2026-06-30T14:30:00");
    expect(r0[5]!.text()).toBe("true");
    // Empty string is an empty cell, never "—".
    expect(r0[6]!.text()).toBe("");
    expect(r0[6]!.attributes("data-null")).toBeUndefined();

    const r1 = w.findAll("tbody tr")[1]!.findAll("td");
    expect(r1[1]!.attributes("data-null")).toBeDefined();
    expect(r1[1]!.find("[aria-hidden='true']").text()).toBe("—");
    expect(r1[1]!.find(".visually-hidden").text()).toBe("no value");
    expect(r1[4]!.text()).toBe("0044-03-15");
    expect(r1[5]!.text()).toBe("false");
    expect(r1[6]!.find("[aria-hidden='true']").text()).toBe("—");
    expect(r1[6]!.find(".visually-hidden").text()).toBe("no value");
  });
});

describe("security: text nodes only (point 2)", () => {
  it("renders hostile HTML and URLs in headers, units and cells strictly as text nodes", () => {
    const data = makeTableData({
      columns: [
        { name: '<img src=x onerror="window.__xss=1">', type: "text", unit: "<b>unit</b>" },
        { name: "link", type: "text", unit: null },
      ],
      rows: [
        ['<script>window.__xss=2</script><b>bold</b>', "https://example.com/a?b=1"],
      ],
      total: 1,
      shown: 1,
    });
    const w = mount(Table, { props: { data, title: "Hostile" } });
    expect(w.findAll("img")).toHaveLength(0);
    expect(w.findAll("script")).toHaveLength(0);
    expect(w.findAll("b")).toHaveLength(0);
    expect(w.findAll("tbody a")).toHaveLength(0);
    expect(w.find("thead th").text()).toContain('<img src=x onerror="window.__xss=1">');
    expect(w.find("thead th").text()).toContain("<b>unit</b>");
    const cells = w.findAll("tbody td");
    expect(cells[0]!.text()).toBe('<script>window.__xss=2</script><b>bold</b>');
    expect(cells[1]!.text()).toBe("https://example.com/a?b=1");
  });
});

describe("semantics, keyboard access and truncation (points 5 and 6)", () => {
  it("renders a real table with accessible name, aria-rowcount, aria-rowindex, keyboard scroll body, and title attributes", () => {
    const longName = "Northbound Express Distribution Terminal Building 42";
    const data = makeTableData({
      columns: [
        { name: "station", type: "text", unit: null },
        { name: "amount", type: "number", unit: "USD" },
      ],
      rows: [
        [longName, 2500000],
        ["Short", 12],
      ],
      total: 1200,
      shown: 1200,
    });
    const w = mount(Table, {
      props: { data, title: "Stations" },
    });
    const table = w.get("table");
    expect(table.attributes("aria-label")).toBe("Stations");
    expect(table.attributes("aria-rowcount")).toBe("1201");
    expect(w.get("thead tr").attributes("aria-rowindex")).toBe("1");
    expect(w.findAll("tbody tr")[0]!.attributes("aria-rowindex")).toBe("2");
    expect(w.findAll("tbody tr")[1]!.attributes("aria-rowindex")).toBe("3");

    // No aria-sort on any column when unsorted.
    for (const th of w.findAll("thead th")) {
      expect(th.attributes("aria-sort")).toBeUndefined();
      expect(th.find("button[type='button']").exists()).toBe(true);
    }

    // Scroll body is reachable by keyboard.
    const scroller = w.get(".tbl__scroll");
    expect(scroller.attributes("tabindex")).toBe("0");

    // Whole value is in title attribute; colgroup fixes column widths.
    const firstCell = w.findAll("tbody td")[0]!;
    expect(firstCell.attributes("title")).toBe(longName);
    expect(w.findAll("colgroup col")).toHaveLength(2);
    const widthsBefore = w.findAll("colgroup col").map((c) => c.attributes("style"));
    expect(widthsBefore.every((s) => s && /width:\s*\d+px/.test(s))).toBe(true);
  });

  it("handles 60 columns and 1 column cleanly", () => {
    const cols60: TableColumn[] = Array.from({ length: 60 }, (_, i) => ({
      name: `col_${i}`,
      type: i % 2 === 0 ? "text" : "integer",
      unit: null,
    }));
    const row60: TableCell[] = Array.from({ length: 60 }, (_, i) => (i % 2 === 0 ? `val_${i}` : i * 1000));
    const w60 = mount(Table, {
      props: { data: makeTableData({ columns: cols60, rows: [row60], total: 1, shown: 1 }), title: "Wide" },
    });
    expect(w60.findAll("thead th")).toHaveLength(60);
    expect(w60.findAll("tbody td")).toHaveLength(60);

    const w1 = mount(Table, {
      props: {
        data: makeTableData({
          columns: [{ name: "only", type: "text", unit: null }],
          rows: [["one"]],
          total: 1,
          shown: 1,
        }),
        title: "Single",
      },
    });
    expect(w1.findAll("thead th")).toHaveLength(1);
    expect(w1.findAll("tbody td")).toHaveLength(1);
    expect(w1.text()).toContain("1 row");
  });
});

describe("states: empty, 1 row, 1,000, 50,000 and capped (point 8)", () => {
  it("keeps the header and shows 'No rows' when a table has zero rows, even through ChartCard", async () => {
    const emptyData = makeTableData({ rows: [], total: 0, shown: 0 });
    const w = mount(ChartCard, { props: { payload: makeTablePayload(emptyData) } });
    await flushPromises();
    expect(w.attributes("data-state")).toBe("ready");
    expect(w.findAll("thead th")).toHaveLength(2);
    expect(w.find("tbody").text()).toContain("No rows");
  });

  it("shows 'first 50,000 of N rows' when capped and virtualizes 50,000 rows", () => {
    const rows = Array.from({ length: 50_000 }, (_, i) => [`row-${i}`, i]);
    const data = makeTableData({ rows, page: 0, page_size: 50_000, total: 125_432, shown: 50_000 });
    const w = mount(Table, { props: { data, title: "Capped" } });
    expect(w.text()).toContain("first 50,000 of 125,432 rows");
    expect(w.get("table").attributes("aria-rowcount")).toBe("50001");
    // Virtualized: only a tiny fraction of 50,000 rows are mounted in the DOM.
    expect(w.findAll("tbody tr.tbl__row").length).toBeGreaterThan(0);
    expect(w.findAll("tbody tr.tbl__row").length).toBeLessThan(60);
  });
});

describe("server-side sorting, aria-busy, errors, races and CSV link (point 4)", () => {
  it("cycles ascending -> descending -> original through the server, resets to page 0, sets aria-sort only on sorted column, and updates CSV link", async () => {
    const calls: string[] = [];
    const fetchMock = vi.fn(async (url: string) => {
      calls.push(url);
      const u = new URL(url);
      const sort = u.searchParams.get("sort");
      const desc = u.searchParams.get("desc") === "true";
      const rows =
        sort === "amount"
          ? desc
            ? [["beta", 20], ["alpha", 10.5]]
            : [["alpha", 10.5], ["beta", 20]]
          : [["orig", 15], ["beta", 20]];
      return jsonResponse(200, makeTablePayload(makeTableData({ rows })));
    });
    vi.stubGlobal("fetch", fetchMock);

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: [["orig", 15], ["beta", 20]] }),
        title: "Sortable",
        dataset: "demo",
        segment: "full",
        chartId: "c_1",
        apiUrl: "http://api.test",
      },
    });
    const csv = () => w.get("a.tbl__csv").attributes("href");
    const ths = () => w.findAll("thead th");
    expect(csv()).toBe("http://api.test/charts/demo/full/c_1/csv");

    // 1st click -> ascending
    await ths()[1]!.get("button").trigger("click");
    await flushPromises();
    expect(calls[0]).toBe("http://api.test/charts/demo/full/c_1?page=0&sort=amount&desc=false");
    expect(ths()[1]!.attributes("aria-sort")).toBe("ascending");
    expect(ths()[0]!.attributes("aria-sort")).toBeUndefined();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("alpha");
    expect(csv()).toBe("http://api.test/charts/demo/full/c_1/csv?sort=amount&desc=false");

    // 2nd click -> descending
    await ths()[1]!.get("button").trigger("click");
    await flushPromises();
    expect(calls[1]).toBe("http://api.test/charts/demo/full/c_1?page=0&sort=amount&desc=true");
    expect(ths()[1]!.attributes("aria-sort")).toBe("descending");
    expect(ths()[0]!.attributes("aria-sort")).toBeUndefined();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("beta");
    expect(csv()).toBe("http://api.test/charts/demo/full/c_1/csv?sort=amount&desc=true");

    // 3rd click -> original (drops sort and desc)
    await ths()[1]!.get("button").trigger("click");
    await flushPromises();
    expect(calls[2]).toBe("http://api.test/charts/demo/full/c_1?page=0");
    expect(ths()[1]!.attributes("aria-sort")).toBeUndefined();
    expect(ths()[0]!.attributes("aria-sort")).toBeUndefined();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("orig");
    expect(csv()).toBe("http://api.test/charts/demo/full/c_1/csv");
  });

  it("keeps current rows with aria-busy while sorting, and keeps old order + shows message if sort fails", async () => {
    const first = deferred<Response>();
    const second = deferred<Response>();
    let n = 0;
    vi.stubGlobal("fetch", vi.fn(() => (n++ === 0 ? first.promise : second.promise)));

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: [["first", 2], ["second", 1]] }),
        title: "Busy",
        dataset: "demo",
        segment: "full",
        chartId: "c_1",
        apiUrl: "http://api.test",
      },
    });
    const btn = w.findAll("thead th button")[1]!;
    await btn.trigger("click");
    // While in flight: aria-busy is true, old rows stay on screen.
    expect(w.get(".tbl__scroll").attributes("aria-busy")).toBe("true");
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("first");

    // Fail the sort -> old order and no aria-sort stay, message appears.
    first.resolve(jsonResponse(400, { error: "column 'amount' cannot be sorted", hint: "try another" }));
    await flushPromises();
    expect(w.get(".tbl__scroll").attributes("aria-busy")).toBeUndefined();
    expect(w.findAll("thead th")[1]!.attributes("aria-sort")).toBeUndefined();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("first");
    expect(w.get("[role='alert']").text()).toContain("column 'amount' cannot be sorted");
    expect(w.get("a.tbl__csv").attributes("href")).toBe("http://api.test/charts/demo/full/c_1/csv");

    // Next sort succeeds and clears the error.
    await btn.trigger("click");
    second.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["second", 1], ["first", 2]] }))));
    await flushPromises();
    expect(w.find("[role='alert']").exists()).toBe(false);
    expect(w.findAll("thead th")[1]!.attributes("aria-sort")).toBe("ascending");
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("second");
  });

  it("drops a late response for an older sort when answers arrive out of order", async () => {
    const req1 = deferred<Response>();
    const req2 = deferred<Response>();
    let n = 0;
    vi.stubGlobal("fetch", vi.fn(() => (n++ === 0 ? req1.promise : req2.promise)));

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: [["orig", 1]] }),
        title: "Race",
        dataset: "demo",
        segment: "full",
        chartId: "c_1",
        apiUrl: "http://api.test",
      },
    });
    const btns = w.findAll("thead th button");
    // Click column 0 (req1), then click column 1 (req2) before req1 resolves.
    await btns[0]!.trigger("click");
    await btns[1]!.trigger("click");

    // req2 resolves FIRST.
    req2.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["from-col1", 99]] }))));
    await flushPromises();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("from-col1");
    expect(w.findAll("thead th")[1]!.attributes("aria-sort")).toBe("ascending");

    // req1 resolves LATE -> must be ignored!
    req1.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["stale-col0", 1]] }))));
    await flushPromises();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("from-col1");
    expect(w.findAll("thead th")[1]!.attributes("aria-sort")).toBe("ascending");
    expect(w.findAll("thead th")[0]!.attributes("aria-sort")).toBeUndefined();
  });

  it("drops a late response belonging to another chart after props change", async () => {
    const reqOld = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn(() => reqOld.promise));

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: [["chart1", 1]] }),
        title: "Chart 1",
        dataset: "demo",
        segment: "full",
        chartId: "c_old",
        apiUrl: "http://api.test",
      },
    });
    await w.findAll("thead th button")[0]!.trigger("click");

    // Switch to another chart before reqOld resolves.
    await w.setProps({
      chartId: "c_new",
      title: "Chart 2",
      data: makeTableData({ rows: [["chart2", 2]] }),
    });
    await flushPromises();

    // Old chart's response arrives late -> must be dropped.
    reqOld.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["stale-from-old", 999]] }))));
    await flushPromises();
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("chart2");
    expect(w.findAll("thead th")[0]!.attributes("aria-sort")).toBeUndefined();
  });

  it("drops a late page response from an older sort after switching sort", async () => {
    const page1Old = deferred<Response>();
    const sortNew = deferred<Response>();
    let n = 0;
    vi.stubGlobal("fetch", vi.fn(() => (n++ === 0 ? page1Old.promise : sortNew.promise)));

    const page0 = Array.from({ length: 1000 }, (_, i) => [`orig-${i}`, i]);
    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: page0, page: 0, page_size: 1000, total: 2000, shown: 2000 }),
        title: "SortPageRace",
        dataset: "demo",
        segment: "full",
        chartId: "c_sp",
        apiUrl: "http://api.test",
      },
    });
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();

    // Before page 1 resolves, user sorts by amount.
    await w.findAll("thead th button")[1]!.trigger("click");
    sortNew.resolve(
      jsonResponse(
        200,
        makeTablePayload(makeTableData({ rows: [["sorted-0", 1]], page: 0, page_size: 1000, total: 2000, shown: 2000 })),
      ),
    );
    await flushPromises();
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(1);

    // Stale page 1 from old sort arrives late -> must be dropped!
    page1Old.resolve(
      jsonResponse(
        200,
        makeTablePayload(makeTableData({ rows: [["stale-p1", 999]], page: 1, page_size: 1000, total: 2000, shown: 2000 })),
      ),
    );
    await flushPromises();
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(1);
    expect(w.findAll("tbody tr.tbl__row")[0]!.text()).toContain("sorted-0");
  });
});

describe("paging, deduplication, and retry (point 3)", () => {
  function pageRows(page: number, count = 1000): TableCell[][] {
    return Array.from({ length: count }, (_, i) => [`p${page}-r${i}`, page * 1000 + i]);
  }

  it("fetches the next page once on scroll near end, never refetches a loaded page, and retries on failure", async () => {
    const reqPage1Fail = deferred<Response>();
    const reqPage1Ok = deferred<Response>();
    let calls = 0;
    const fetchMock = vi.fn((url: string) => {
      calls++;
      if (calls === 1) return reqPage1Fail.promise;
      if (calls === 2) return reqPage1Ok.promise;
      return Promise.resolve(
        jsonResponse(200, makeTablePayload(makeTableData({ rows: pageRows(2, 500), page: 2, total: 2500, shown: 2500 }))),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: pageRows(0, 1000), page: 0, page_size: 1000, total: 2500, shown: 2500 }),
        title: "Paged",
        dataset: "demo",
        segment: "full",
        chartId: "c_pg",
        apiUrl: "http://api.test",
      },
    });

    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    const widthsInitial = w.findAll("colgroup col").map((c) => c.attributes("style"));

    // Scroll to the bottom of page 0 (~1000 * 32 = 32000).
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    // Firing scroll again while in flight must NOT start a second concurrent fetch.
    scroller.scrollTop = 31_650;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0]![0])).toBe("http://api.test/charts/demo/full/c_pg?page=1");

    // Fail page 1: rows from page 0 stay, short error with "Try again" appears.
    reqPage1Fail.resolve(jsonResponse(500, { error: "disk busy", hint: "" }));
    await flushPromises();
    expect(w.text()).toContain("disk busy");
    expect(w.get("button.tbl__retry").text()).toBe("Try again");
    expect(w.findAll("tbody tr.tbl__row").length).toBeGreaterThan(0);

    // Click "Try again" -> retries page 1 once.
    await w.get("button.tbl__retry").trigger("click");
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const widePage1 = pageRows(1, 1000);
    widePage1[0] = ["Z".repeat(80), 999_999_999];
    reqPage1Ok.resolve(
      jsonResponse(200, makeTablePayload(makeTableData({ rows: widePage1, page: 1, total: 2500, shown: 2500 }))),
    );
    await flushPromises();
    expect(w.find("button.tbl__retry").exists()).toBe(false);
    const widthsAfterPage1 = w.findAll("colgroup col").map((c) => c.attributes("style"));
    // Widths may grow for longer page 1 values (C1), never shrink, and never change while scrolling loaded rows.
    for (let i = 0; i < widthsInitial.length; i++) {
      const beforePx = parseInt(widthsInitial[i]!.match(/(\d+)px/)![1]!, 10);
      const afterPx = parseInt(widthsAfterPage1[i]!.match(/(\d+)px/)![1]!, 10);
      expect(afterPx).toBeGreaterThanOrEqual(beforePx);
    }

    // Scrolling over loaded rows does not change column widths.
    scroller.scrollTop = 10_000;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(w.findAll("colgroup col").map((c) => c.attributes("style"))).toEqual(widthsAfterPage1);

    // Scrolling to the end of page 1 fetches page 2 (never refetching page 1), and once all
    // pages are loaded further scrolls near the end make no extra requests.
    scroller.scrollTop = 63_600;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(String(fetchMock.mock.calls[2]![0])).toBe("http://api.test/charts/demo/full/c_pg?page=2");

    scroller.scrollTop = 79_600;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});

describe("off-screen page eviction, CHART_MEMORY, and ChartCard width stability (points 3 and 9)", () => {
  type Cb = (entries: { isIntersecting: boolean; target?: Element }[]) => void;
  let observers: { cb: Cb; margin: string | undefined; targets: Element[] }[] = [];

  beforeEach(() => {
    observers = [];
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        o: { cb: Cb; margin: string | undefined; targets: Element[] };
        constructor(cb: Cb, opts?: { rootMargin?: string }) {
          this.o = { cb, margin: opts?.rootMargin, targets: [] };
          observers.push(this.o);
        }
        observe(t: Element) {
          this.o.targets.push(t);
        }
        unobserve(t: Element) {
          this.o.targets = this.o.targets.filter((x) => x !== t);
        }
        disconnect() {}
      },
    );
  });

  it("ChartCard does not refetch a table on width change and never freezes it", async () => {
    const roCbs: (() => void)[] = [];
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(cb: () => void) {
          roCbs.push(cb);
        }
        observe() {}
        disconnect() {}
      },
    );
    const payload = makeTablePayload(makeTableData());
    const fetchMock = vi.fn(async () => jsonResponse(200, payload));
    vi.stubGlobal("fetch", fetchMock);

    const w = mount(ChartCard, {
      props: { dataset: "demo", segment: "full", chartId: "c_tbl", apiUrl: "http://api.test" },
      attachTo: document.body,
    });
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(w.attributes("data-kind")).toBe("table");
    expect(w.attributes("data-drawn")).toBe("true");

    // Simulate container resizing across width buckets -> table must NOT refetch!
    Object.defineProperty(w.element, "clientWidth", { configurable: true, value: 920 });
    for (const cb of roCbs) cb();
    await flushPromises();
    Object.defineProperty(w.element, "clientWidth", { configurable: true, value: 480 });
    for (const cb of roCbs) cb();
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Scrolling off screen never freezes a table card.
    for (const o of observers) {
      if (o.targets.length) o.cb(o.targets.map((target) => ({ isIntersecting: false, target })));
    }
    await flushPromises();
    expect(w.attributes("data-frozen")).toBeUndefined();
    expect(w.find("table").exists()).toBe(true);
    w.unmount();
  });

  it("gives extra pages back when far off screen and keeps sort and scroll position in CHART_MEMORY", async () => {
    const pageRows = (p: number) => Array.from({ length: 1000 }, (_, i) => [`p${p}-${i}`, p * 1000 + i]);
    const fetchMock = vi.fn(async (url: string) => {
      const u = new URL(url);
      const page = Number(u.searchParams.get("page") ?? 0);
      return jsonResponse(
        200,
        makeTablePayload(makeTableData({ rows: pageRows(page), page, page_size: 1000, total: 3000, shown: 3000 })),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const memory = new Map<string, unknown>();
    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: pageRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }),
        title: "Evictable",
        dataset: "demo",
        segment: "full",
        chartId: "c_ev",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: memory } },
      attachTo: document.body,
    });

    // Sort by amount ascending -> page 0 sorted.
    await w.findAll("thead th button")[1]!.trigger("click");
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Scroll to end of page 0 -> loads page 1.
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    scroller.scrollTop = 31_600;
    scroller.scrollLeft = 45;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(2);

    // Card goes far off screen -> extra pages released, sort and scroll preserved in CHART_MEMORY.
    const tableObs = observers.find((o) => o.targets.includes(w.element))!;
    tableObs.cb([{ isIntersecting: false, target: w.element }]);
    await flushPromises();
    // A browser clamping scrollTop to 0 while evicted must not wipe saved scrollTop.
    scroller.scrollTop = 0;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(1);
    const saved = memory.get("table:state") as { sort: { column: string; desc: boolean } | null; scrollTop: number; scrollLeft: number };
    expect(saved.sort).toEqual({ column: "amount", desc: false });
    expect(saved.scrollTop).toBe(31_600);
    expect(saved.scrollLeft).toBe(45);

    // Remounting with the same CHART_MEMORY restores sort and scroll position.
    w.unmount();
    const w2 = mount(Table, {
      props: {
        data: makeTableData({ rows: pageRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }),
        title: "Evictable",
        dataset: "demo",
        segment: "full",
        chartId: "c_ev",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: memory } },
      attachTo: document.body,
    });
    await flushPromises();
    expect(w2.findAll("thead th")[1]!.attributes("aria-sort")).toBe("ascending");
    expect((w2.get(".tbl__scroll").element as HTMLElement).scrollLeft).toBe(45);
    w2.unmount();
  });
});

// --- Fix round 1 tests: C1, I1–I4, M1–M6 ---

function attachClampingScroller(el: HTMLElement, getTotalRows: () => number, clientHeight = 420) {
  let top = 0;
  const maxTop = () => Math.max(0, getTotalRows() * 32 - clientHeight);
  Object.defineProperty(el, "clientHeight", { configurable: true, get: () => clientHeight });
  Object.defineProperty(el, "scrollHeight", { configurable: true, get: () => getTotalRows() * 32 + 34 });
  Object.defineProperty(el, "scrollTop", {
    configurable: true,
    get: () => top,
    set: (v: number) => {
      top = Math.max(0, Math.min(Number(v) || 0, maxTop()));
    },
  });
  return {
    clampAfterShrink() {
      const m = maxTop();
      if (top > m) {
        top = m;
        el.dispatchEvent(new Event("scroll"));
      }
    },
  };
}

describe("fix round 1: C1 width scanning, grow-only, no numeric cap", () => {
  it("scans beyond row 60 on page 0 and grows widths on new pages and descending sorts without shrinking", async () => {
    const big38 = "99999999999999999999999999999999999999";
    const page0: TableCell[][] = Array.from({ length: 1000 }, (_, i) => [
      `r${i}`,
      i === 61 ? 2_500_000_000 : i,
    ]);
    const page1: TableCell[][] = Array.from({ length: 1000 }, (_, i) => [
      `r${1000 + i}`,
      i === 500 ? big38 : i,
    ]);
    const fetchMock = vi.fn(async (url: string) => {
      const u = new URL(url);
      if (u.searchParams.get("page") === "1") {
        return jsonResponse(
          200,
          makeTablePayload(
            makeTableData({
              columns: [
                { name: "id", type: "text", unit: null },
                { name: "n", type: "integer", unit: null },
              ],
              rows: page1,
              page: 1,
              page_size: 1000,
              total: 2000,
              shown: 2000,
            }),
          ),
        );
      }
      return jsonResponse(
        200,
        makeTablePayload(
          makeTableData({
            columns: [
              { name: "id", type: "text", unit: null },
              { name: "n", type: "integer", unit: null },
            ],
            rows: Array.from({ length: 1000 }, (_, i) => [`tiny${i}`, i]),
            page: 0,
            page_size: 1000,
            total: 2000,
            shown: 2000,
          }),
        ),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const w = mount(Table, {
      props: {
        data: makeTableData({
          columns: [
            { name: "id", type: "text", unit: null },
            { name: "n", type: "integer", unit: null },
          ],
          rows: page0,
          page: 0,
          page_size: 1000,
          total: 2000,
          shown: 2000,
        }),
        title: "Wide numbers",
        dataset: "demo",
        segment: "full",
        chartId: "c_c1",
        apiUrl: "http://api.test",
      },
    });

    const numWidth = () => parseInt(w.findAll("colgroup col")[1]!.attributes("style")!.match(/width:\s*(\d+)px/)![1]!, 10);
    // Row 61 has 2,500,000,000 (13 chars) -> must be much wider than 54 px!
    const wPage0 = numWidth();
    expect(wPage0).toBeGreaterThan(110);

    // Load page 1 containing a 38-digit integer (50 chars with commas) -> width grows past 320 px (no upper cap!).
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();
    const wPage1 = numWidth();
    expect(wPage1).toBeGreaterThan(360);

    // Sorting to a page with only small numbers never shrinks the column width.
    await w.findAll("thead th button")[1]!.trigger("click");
    await flushPromises();
    expect(numWidth()).toBe(wPage1);
  });
});

describe("fix round 1: I3 unrounded number title and consistent significant decimals", () => {
  it("puts the raw server value in title only when rounded, and uses 6 significant decimals consistently for |v| < 1", () => {
    const data = makeTableData({
      columns: [{ name: "v", type: "number", unit: null }],
      rows: [
        [1234.123456789],
        [2500000.5],
        [0.0000012345],
        [0.0000012345678],
        [0.0000009],
        [-1234567.89012345],
        ["99999999999999999999.12345678"],
      ],
      total: 7,
      shown: 7,
    });
    const w = mount(Table, { props: { data, title: "Precision" } });
    const tds = w.findAll("tbody tr.tbl__row td");
    expect(tds[0]!.text()).toBe("1,234.123457");
    expect(tds[0]!.attributes("title")).toBe("1234.123456789");

    expect(tds[1]!.text()).toBe("2,500,000.5");
    expect(tds[1]!.attributes("title")).toBe("2,500,000.5");

    expect(tds[2]!.text()).toBe("0.0000012345");
    expect(tds[2]!.attributes("title")).toBe("0.0000012345");

    expect(tds[3]!.text()).toBe("0.00000123457");
    expect(tds[3]!.attributes("title")).toBe("0.0000012345678");

    expect(tds[4]!.text()).toBe("0.0000009");
    expect(tds[4]!.attributes("title")).toBe("0.0000009");

    expect(tds[5]!.text()).toBe("-1,234,567.890123");
    expect(tds[5]!.attributes("title")).toBe("-1234567.89012345");

    expect(tds[6]!.text()).toBe("99,999,999,999,999,999,999.123457");
    expect(tds[6]!.attributes("title")).toBe("99999999999999999999.12345678");
  });
});

describe("fix round 1: I1 restore with real clamping, user-wins, failure, remount & I2 unstuck paging", () => {
  type Cb = (entries: { isIntersecting: boolean; target?: Element }[]) => void;
  let observers: { cb: Cb; targets: Element[] }[] = [];

  beforeEach(() => {
    observers = [];
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        o: { cb: Cb; targets: Element[] };
        constructor(cb: Cb) {
          this.o = { cb, targets: [] };
          observers.push(this.o);
        }
        observe(t: Element) {
          this.o.targets.push(t);
        }
        unobserve(t: Element) {
          this.o.targets = this.o.targets.filter((x) => x !== t);
        }
        disconnect() {}
      },
    );
  });

  const makePagedRows = (p: number) => Array.from({ length: 1000 }, (_, i) => [`r-${p * 1000 + i}`, p * 1000 + i]);

  it("I1: reloads evicted pages sequentially and restores deep scrollTop under real clamping, and remount restores saved sort + deep scroll", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      const u = new URL(url);
      const page = Number(u.searchParams.get("page") ?? 0);
      return jsonResponse(
        200,
        makeTablePayload(makeTableData({ rows: makePagedRows(page), page, page_size: 1000, total: 5000, shown: 5000 })),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const memory = new Map<string, unknown>();
    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 5000, shown: 5000 }),
        title: "Deep",
        dataset: "demo",
        segment: "full",
        chartId: "c_deep",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: memory } },
      attachTo: document.body,
    });
    const vm = w.vm as unknown as { loadedPageCount: () => number };
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    const clamp = attachClampingScroller(scroller, () => vm.loadedPageCount() * 1000);

    // Load pages 1, 2, 3 and scroll deep to row 2,990 (scrollTop = 95,610).
    for (const targetTop of [31_580, 63_580, 95_580]) {
      scroller.scrollTop = targetTop;
      scroller.dispatchEvent(new Event("scroll"));
      await flushPromises();
    }
    expect(vm.loadedPageCount()).toBe(4);
    scroller.scrollTop = 95_610;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect((memory.get("table:state") as { scrollTop: number }).scrollTop).toBe(95_610);

    // Evict off screen -> pages drop to 1 and browser clamps scrollTop to 31,580.
    const obs = observers.find((o) => o.targets.includes(w.element))!;
    obs.cb([{ isIntersecting: false, target: w.element }]);
    await flushPromises();
    clamp.clampAfterShrink();
    expect(vm.loadedPageCount()).toBe(1);
    expect(scroller.scrollTop).toBe(31_580);
    expect((memory.get("table:state") as { scrollTop: number }).scrollTop).toBe(95_610);

    // Return on screen -> reloads pages 1..3 sequentially and restores scrollTop to 95,610!
    obs.cb([{ isIntersecting: true, target: w.element }]);
    await flushPromises();
    expect(vm.loadedPageCount()).toBeGreaterThanOrEqual(4);
    expect(scroller.scrollTop).toBe(95_610);
    expect((memory.get("table:state") as { scrollTop: number }).scrollTop).toBe(95_610);

    // Remount with saved sort + deep scroll restores both.
    w.unmount();
    memory.set("table:state", { sort: { column: "amount", desc: true }, scrollTop: 95_610, scrollLeft: 30 });
    const w2 = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 5000, shown: 5000 }),
        title: "Deep",
        dataset: "demo",
        segment: "full",
        chartId: "c_deep",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: memory } },
      attachTo: document.body,
    });
    const vm2 = w2.vm as unknown as { loadedPageCount: () => number };
    const scroller2 = w2.get(".tbl__scroll").element as HTMLElement;
    attachClampingScroller(scroller2, () => vm2.loadedPageCount() * 1000);
    await flushPromises();
    expect(w2.findAll("thead th")[1]!.attributes("aria-sort")).toBe("descending");
    expect(vm2.loadedPageCount()).toBeGreaterThanOrEqual(4);
    expect(scroller2.scrollTop).toBe(95_610);
    expect(scroller2.scrollLeft).toBe(30);
    w2.unmount();
  });

  it("I1: user scrolling or sorting during restore stops restore and user wins; page failure ends restore with error", async () => {
    const p1 = deferred<Response>();
    let calls = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(() => {
        calls++;
        if (calls === 1) return p1.promise;
        return Promise.resolve(jsonResponse(500, { error: "page 2 failed", hint: "" }));
      }),
    );
    const memory = new Map<string, unknown>([["table:state", { sort: null, scrollTop: 95_610, scrollLeft: 0 }]]);
    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 5000, shown: 5000 }),
        title: "UserWins",
        dataset: "demo",
        segment: "full",
        chartId: "c_uw",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: memory } },
      attachTo: document.body,
    });
    const vm = w.vm as unknown as { loadedPageCount: () => number };
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    attachClampingScroller(scroller, () => vm.loadedPageCount() * 1000);

    // Page 1 is in flight for restore; user scrolls to 1200 -> restore stops!
    await nextTick();
    expect(calls).toBe(1);
    scroller.dispatchEvent(new Event("wheel"));
    scroller.scrollTop = 1200;
    scroller.dispatchEvent(new Event("scroll"));
    p1.resolve(
      jsonResponse(200, makeTablePayload(makeTableData({ rows: makePagedRows(1), page: 1, page_size: 1000, total: 5000, shown: 5000 }))),
    );
    await flushPromises();
    expect(calls).toBe(1); // did NOT continue fetching page 2..3
    expect(scroller.scrollTop).toBe(1200);
    w.unmount();

    // Failed page during restore stops with normal error + Try again.
    let calls2 = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls2++;
        const page = Number(new URL(url).searchParams.get("page") ?? 0);
        if (page === 2) return jsonResponse(500, { error: "disk timeout", hint: "" });
        return jsonResponse(
          200,
          makeTablePayload(makeTableData({ rows: makePagedRows(page), page, page_size: 1000, total: 5000, shown: 5000 })),
        );
      }),
    );
    const mem2 = new Map<string, unknown>([["table:state", { sort: null, scrollTop: 95_610, scrollLeft: 0 }]]);
    const wFail = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 5000, shown: 5000 }),
        title: "FailRestore",
        dataset: "demo",
        segment: "full",
        chartId: "c_fr",
        apiUrl: "http://api.test",
      },
      global: { provide: { [CHART_MEMORY as symbol]: mem2 } },
      attachTo: document.body,
    });
    await flushPromises();
    expect(calls2).toBe(2);
    expect(wFail.text()).toContain("disk timeout");
    expect(wFail.find("button.tbl__retry").exists()).toBe(true);
    wFail.unmount();
  });

  it("I2: cancelled page fetch on eviction or failed sort re-triggers automatically without a new scroll event", async () => {
    const firstP1 = deferred<Response>();
    let calls = 0;
    const fetchMock = vi.fn((url: string) => {
      calls++;
      if (calls === 1) return firstP1.promise;
      return Promise.resolve(
        jsonResponse(
          200,
          makeTablePayload(makeTableData({ rows: makePagedRows(1), page: 1, page_size: 1000, total: 3000, shown: 3000 })),
        ),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }),
        title: "Unstuck",
        dataset: "demo",
        segment: "full",
        chartId: "c_i2",
        apiUrl: "http://api.test",
      },
      attachTo: document.body,
    });
    const vm = w.vm as unknown as { loadedPageCount: () => number };
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    attachClampingScroller(scroller, () => vm.loadedPageCount() * 1000);
    await nextTick();
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(calls).toBe(1);

    // Evict while page 1 is still pending -> cancels request.
    const obs = observers.find((o) => o.targets.includes(w.element))!;
    obs.cb([{ isIntersecting: false, target: w.element }]);
    await nextTick();
    firstP1.resolve(
      jsonResponse(200, makeTablePayload(makeTableData({ rows: makePagedRows(1), page: 1, page_size: 1000, total: 3000, shown: 3000 }))),
    );
    await flushPromises();
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(1);

    // Return on screen without any new scroll event -> page 1 MUST be requested again automatically!
    obs.cb([{ isIntersecting: true, target: w.element }]);
    await flushPromises();
    expect(calls).toBe(2);
    expect((w.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(2);
    w.unmount();

    // Also: failed sort that cancelled a pending page fetch re-triggers paging without a new scroll.
    const pendingPage = deferred<Response>();
    let c2 = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        c2++;
        if (c2 === 1) return pendingPage.promise; // page 1
        if (c2 === 2) return Promise.resolve(jsonResponse(400, { error: "sort failed", hint: "" })); // sort
        return Promise.resolve(
          jsonResponse(
            200,
            makeTablePayload(makeTableData({ rows: makePagedRows(1), page: 1, page_size: 1000, total: 3000, shown: 3000 })),
          ),
        );
      }),
    );
    const w2 = mount(Table, {
      props: {
        data: makeTableData({ rows: makePagedRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }),
        title: "UnstuckSort",
        dataset: "demo",
        segment: "full",
        chartId: "c_i2s",
        apiUrl: "http://api.test",
      },
    });
    const vm2 = w2.vm as unknown as { loadedPageCount: () => number };
    const sc2 = w2.get(".tbl__scroll").element as HTMLElement;
    attachClampingScroller(sc2, () => vm2.loadedPageCount() * 1000);
    await nextTick();
    sc2.scrollTop = 31_600;
    sc2.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(c2).toBe(1);
    await w2.findAll("thead th button")[1]!.trigger("click");
    await flushPromises();
    expect(c2).toBe(3); // 1: cancelled page 1, 2: failed sort, 3: auto-retried page 1
    expect((w2.vm as unknown as { loadedPageCount: () => number }).loadedPageCount()).toBe(2);
  });
});

describe("fix round 1: I4 reviewer mutations + M1–M6", () => {
  it("I4: carries sort/desc into page fetches, resets scrollTop to 0 on sort, blocks paging while sorting, and drops page answer after unmount", async () => {
    const pageRows = (p: number) => Array.from({ length: 1000 }, (_, i) => [`p${p}-${i}`, p * 1000 + i]);
    const urls: string[] = [];
    let holdSort: ReturnType<typeof deferred<Response>> | null = null;
    let holdPage: ReturnType<typeof deferred<Response>> | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        urls.push(url);
        if (holdSort) {
          const p = holdSort.promise;
          holdSort = null;
          return p;
        }
        if (holdPage) {
          const p = holdPage.promise;
          holdPage = null;
          return p;
        }
        const page = Number(new URL(url).searchParams.get("page") ?? 0);
        return Promise.resolve(
          jsonResponse(
            200,
            makeTablePayload(makeTableData({ rows: pageRows(page), page, page_size: 1000, total: 3000, shown: 3000 })),
          ),
        );
      }),
    );

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: pageRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }),
        title: "MutGuards",
        dataset: "demo",
        segment: "full",
        chartId: "c_mg",
        apiUrl: "http://api.test",
      },
    });
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    scroller.scrollTop = 12_000;

    // Sort resets scrollTop to 0.
    await w.findAll("thead th button")[1]!.trigger("click");
    await flushPromises();
    expect(scroller.scrollTop).toBe(0);

    // Next page fetch carries sort & desc!
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();
    expect(urls.at(-1)).toBe("http://api.test/charts/demo/full/c_mg?page=1&sort=amount&desc=false");

    // While a sort is in flight, scrolling to the end must NOT fire a page fetch.
    const pendingSort = deferred<Response>();
    holdSort = pendingSort;
    const countBeforeSort = urls.length;
    await w.findAll("thead th button")[1]!.trigger("click");
    scroller.scrollTop = 63_600;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(urls.length).toBe(countBeforeSort + 1); // only the sort request, no page fetch!

    // Resolve sort, then start a pending page 1 fetch and unmount before it resolves.
    pendingSort.resolve(
      jsonResponse(200, makeTablePayload(makeTableData({ rows: pageRows(0), page: 0, page_size: 1000, total: 3000, shown: 3000 }))),
    );
    await flushPromises();
    const pendingPage = deferred<Response>();
    holdPage = pendingPage;
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    const vm = w.vm as unknown as { loadedPageCount: () => number };
    expect(vm.loadedPageCount()).toBe(1);
    w.unmount();
    pendingPage.resolve(
      jsonResponse(200, makeTablePayload(makeTableData({ rows: pageRows(1), page: 1, page_size: 1000, total: 3000, shown: 3000 }))),
    );
    await flushPromises();
    expect(vm.loadedPageCount()).toBe(1);
  });

  it("M1: rapid clicks follow the last click (3 quick clicks from original end in original; fast clicks after desc keep cycling)", async () => {
    const reqs: ReturnType<typeof deferred<Response>>[] = [];
    const urls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        urls.push(url);
        const d = deferred<Response>();
        reqs.push(d);
        return d.promise;
      }),
    );

    const w = mount(Table, {
      props: {
        data: makeTableData({ rows: [["orig", 1], ["b", 2]] }),
        title: "FastClicks",
        dataset: "demo",
        segment: "full",
        chartId: "c_fc",
        apiUrl: "http://api.test",
      },
    });
    const btn = w.findAll("thead th button")[1]!;

    // 3 quick clicks from original -> asc, desc, original!
    await btn.trigger("click");
    await btn.trigger("click");
    await btn.trigger("click");
    expect(urls).toEqual([
      "http://api.test/charts/demo/full/c_fc?page=0&sort=amount&desc=false",
      "http://api.test/charts/demo/full/c_fc?page=0&sort=amount&desc=true",
      "http://api.test/charts/demo/full/c_fc?page=0",
    ]);
    // A 4th quick click after original goes back to ascending, not stuck on original!
    await btn.trigger("click");
    expect(urls[3]).toBe("http://api.test/charts/demo/full/c_fc?page=0&sort=amount&desc=false");

    // Settle on descending, then 3 quick clicks -> original, asc, desc!
    reqs[3]!.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["a", 1], ["b", 2]] }))));
    await flushPromises();
    await btn.trigger("click"); // desc
    reqs[4]!.resolve(jsonResponse(200, makeTablePayload(makeTableData({ rows: [["b", 2], ["a", 1]] }))));
    await flushPromises();

    urls.length = 0;
    await btn.trigger("click"); // original
    await btn.trigger("click"); // asc
    await btn.trigger("click"); // desc
    expect(urls).toEqual([
      "http://api.test/charts/demo/full/c_fc?page=0",
      "http://api.test/charts/demo/full/c_fc?page=0&sort=amount&desc=false",
      "http://api.test/charts/demo/full/c_fc?page=0&sort=amount&desc=true",
    ]);
  });

  it("M2: re-judges year column when new rows arrive and updates separators across all rows at once", async () => {
    const page0: TableCell[][] = Array.from({ length: 1000 }, () => [2000]);
    const page1: TableCell[][] = Array.from({ length: 500 }, () => [2_500_000]);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse(
          200,
          makeTablePayload(
            makeTableData({
              columns: [{ name: "trips", type: "integer", unit: null }],
              rows: page1,
              page: 1,
              page_size: 1000,
              total: 1500,
              shown: 1500,
            }),
          ),
        ),
      ),
    );
    const w = mount(Table, {
      props: {
        data: makeTableData({
          columns: [{ name: "trips", type: "integer", unit: null }],
          rows: page0,
          page: 0,
          page_size: 1000,
          total: 1500,
          shown: 1500,
        }),
        title: "YearsToBig",
        dataset: "demo",
        segment: "full",
        chartId: "c_yr",
        apiUrl: "http://api.test",
      },
    });
    expect(w.findAll("tbody tr.tbl__row td")[0]!.text()).toBe("2000");

    // Scroll to end of page 0 to fetch page 1 with 2,500,000.
    const scroller = w.get(".tbl__scroll").element as HTMLElement;
    scroller.scrollTop = 31_600;
    scroller.dispatchEvent(new Event("scroll"));
    await flushPromises();

    // Now even row 0 (value 2000) shows "2,000" and page 1 rows show "2,500,000"!
    scroller.scrollTop = 0;
    scroller.dispatchEvent(new Event("scroll"));
    await nextTick();
    expect(w.findAll("tbody tr.tbl__row td")[0]!.text()).toBe("2,000");
  });

  it("M4, M5, M6: permanent status live region, empty aria-rowcount, Try again focus, dir=auto, and pageError cleared on sort start", async () => {
    // M4: empty table aria-rowcount=1 and empty row has no aria-rowindex=2
    const wEmpty = mount(Table, {
      props: { data: makeTableData({ rows: [], total: 0, shown: 0 }), title: "Empty" },
    });
    expect(wEmpty.get("table").attributes("aria-rowcount")).toBe("1");
    expect(wEmpty.get("tr.tbl__empty").attributes("aria-rowindex")).toBeUndefined();
    // Permanent role=status mounted even when idle.
    expect(wEmpty.find("[role='status']").exists()).toBe(true);
    expect(wEmpty.get("[role='status']").text()).toBe("");

    // M5: dir="auto" on header names and text cells, not on numeric cells.
    const wDir = mount(Table, {
      props: {
        data: makeTableData({
          columns: [
            { name: "label", type: "text", unit: null },
            { name: "val", type: "number", unit: null },
          ],
          rows: [["שלום עולם!", 42]],
          total: 1,
          shown: 1,
        }),
        title: "RTL",
      },
    });
    expect(wDir.findAll(".tbl__hname")[0]!.attributes("dir")).toBe("auto");
    expect(wDir.findAll("tbody td")[0]!.attributes("dir")).toBe("auto");
    expect(wDir.findAll("tbody td")[1]!.attributes("dir")).toBeUndefined();

    // M4 Try again focus + M6 sort clears pageError immediately
    let attempt = 0;
    const holdSort = deferred<Response>();
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        attempt++;
        if (attempt === 1) return Promise.resolve(jsonResponse(500, { error: "p1 fail", hint: "" }));
        if (url.includes("sort=")) return holdSort.promise;
        return Promise.resolve(jsonResponse(500, { error: "p1 fail again", hint: "" }));
      }),
    );
    const page0 = Array.from({ length: 1000 }, (_, i) => [`r${i}`, i]);
    const wErr = mount(Table, {
      props: {
        data: makeTableData({ rows: page0, page: 0, page_size: 1000, total: 2000, shown: 2000 }),
        title: "ErrFocus",
        dataset: "demo",
        segment: "full",
        chartId: "c_ef",
        apiUrl: "http://api.test",
      },
      attachTo: document.body,
    });
    const sc = wErr.get(".tbl__scroll").element as HTMLElement;
    sc.scrollTop = 31_600;
    sc.dispatchEvent(new Event("scroll"));
    await flushPromises();
    const retryBtn = wErr.get("button.tbl__retry");
    (retryBtn.element as HTMLButtonElement).focus();
    await retryBtn.trigger("click");
    // Focus moves to scrollEl rather than dropping to body!
    expect(document.activeElement).toBe(sc);
    await flushPromises();
    expect(wErr.find("button.tbl__retry").exists()).toBe(true);

    // Starting a sort clears pageError right away (while sort is still pending).
    await wErr.findAll("thead th button")[1]!.trigger("click");
    expect(wErr.find("button.tbl__retry").exists()).toBe(false);
    expect(wErr.get("[role='status']").text()).toContain("Sorting");
    wErr.unmount();
  });
});

describe("computeColumnWidths", () => {
  const col = { name: "v", type: "number" as const, unit: null };
  // Without a layout engine every character counts 9.6 px; one column has 16 px of padding.
  const need = (values: TableCell[]) =>
    Math.max(...values.map((v) => (formatTableCell(v, col, false) ?? "").length)) * 9.6 + 16;

  it.each([
    ["neither the longest as sent nor the largest", [0.12345678901234568, 5_000_000, 123_456.789123]],
    ["negative beside a larger positive", [-123_456.75, 9_999_999, 0.123456789012]],
    ["tiny beside large", [0.00000123456789, 1_250_000]],
    ["exact decimals sent as text", ["12345678.5", "0.12345678901234567890", "-98765432109.1234567"]],
    ["written with an exponent", [1.5e25, 12]],
    ["rounded up to one more digit", [999_999.99999999, 1]],
  ] as [string, TableCell[]][])("fits every number: %s", (_name, values) => {
    const [width] = computeColumnWidths([col], values.map((v) => [v]), [false], undefined, false);
    expect(width).toBeGreaterThanOrEqual(Math.floor(need(values)));
  });
});
