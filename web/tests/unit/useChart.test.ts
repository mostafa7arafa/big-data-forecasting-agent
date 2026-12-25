// useChart's fetch guard (final review, deferred T7): on a reload the thread's context
// (dataset) resolves after the answer cards mount. No request may go out with an empty
// path part (`/charts//full/…`), which flashed an error card; the chart stays loading
// until the parts are known.
import { flushPromises } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { effectScope, ref } from "vue";
import { useChart, type ChartSource } from "../../app/composables/useChart";
import { fixture } from "./helpers/fixtures";

let fetchMock: ReturnType<typeof vi.fn>;
beforeEach(() => {
  fetchMock = vi.fn(async () => new Response(JSON.stringify(fixture("line")), { status: 200, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

describe("useChart", () => {
  it("does not fetch until dataset, segment and id are all known", async () => {
    const src = ref<ChartSource>({ apiUrl: "http://api.test", dataset: "", segment: "full", id: "c_1", width: 640 });
    const scope = effectScope();
    const chart = scope.run(() => useChart(src))!;
    await flushPromises();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(chart.state.value).toBe("loading");
    expect(chart.error.value).toBeNull();

    src.value = { ...src.value, dataset: "demo" } as ChartSource;
    await flushPromises();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0]![0])).toContain("/charts/demo/full/c_1");
    expect(chart.state.value).not.toBe("error");
    scope.stop();
  });

  it("an empty chart id never fetches either", async () => {
    const scope = effectScope();
    scope.run(() => useChart({ apiUrl: "http://api.test", dataset: "demo", segment: "full", id: "", width: 640 }));
    await flushPromises();
    expect(fetchMock).not.toHaveBeenCalled();
    scope.stop();
  });
});
