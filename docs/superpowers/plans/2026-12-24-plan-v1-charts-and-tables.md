# V1: Charts the Agent Draws, and Tables — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The analyst draws its own Vega-Lite charts, looks at them and fixes them; charts have versions, undo, a type switch and PNG download; stored results show as real tables.

**Architecture:** A custom chart is a new kind in the existing `ChartStore`. The server validates the spec, binds rows from result handles, resolves role names to theme colours, and serves the result through the existing `/charts` route. The same resolved spec is rendered to PNG for the agent and by Vega in the browser. Versions are append-only items in the Agent Server Store, written by one middleware (agent) and one composable (user).

**Tech Stack:** Python 3.12, LangChain/deepagents middleware, FastAPI routes, `vl-convert-python`; Nuxt 4 + Vue 3, `vega`, `vega-lite`, `vega-interpreter`, TanStack Table and Virtual.

**Spec:** `docs/superpowers/specs/2026-12-24-v1-charts-and-tables-design.md`

**Starts after:** H1 Tasks 10–11 and the W3 slice (goals 1, 3, 4, 9, 10). It consumes `collect_artifacts` from H1 Task 10. Line numbers and web component shapes must be re-read at that point.

## Global Constraints

- Exact pins (lowered by Ruling V1-R1): `vega-lite` 6.4.1, `vega` 6.2.0, `vega-interpreter` 2.2.1, `vl-convert-python` 1.9.0.post1, `@tanstack/vue-table` 9.3.1, `@tanstack/vue-virtual` 3.13.59. Every added package is at least two weeks old. The Vega pins match what `vl-convert` bundles.
- `src/analyst/` and `web/app/` contain no dataset words; the existing tests enforce it.
- The engine's security boundary and the AST guard are not touched.
- Tool text is ≤ 4,096 characters. Tools return cards, ids and handles, never raw rows.
- `config/models.yaml`: never invent a value; unknown is `null`.
- Survey red means "predicted" and nothing else. Both themes, reduced motion, existing goldens and performance budgets keep passing.
- Limits: 5,000 rows per handle in a custom chart; 3 draws per chart per turn; pictures ≤ 1,024 px wide, 10 s to render; tables ≤ 50,000 rows in pages of 1,000.
- Delegates never commit. The "Commit" step is the controller's, after an independent review.
- Test commands: `uv run pytest <files> -v` and `cd web && npx --yes pnpm@11.28.10 exec vitest run <files>`. Run long suites as 3–4 groups of files at the same time.

## Review Focus

1. A null or NaN in a custom chart's data: a gap, never 0 (Task 3).
2. A column name with a dot, bracket or space, such as `avg(fare)`: it draws, or the error says to rename it. Vega-Lite would otherwise read it as a path and draw nothing (Task 2).
3. The user selects an old version while the agent is still drawing a new one: both versions survive, and the next edit starts from the last selection (Task 5).
4. A whole number above 2^53 in a table: shown exactly, not rounded by JavaScript (Task 4).
5. A chart made before V1, with no version records: it still renders and can be revised, starting at v1 (Task 5).

## File Map

| File | Responsibility |
|---|---|
| `src/analyst/charts/custom.py` | `CustomChart` model, allowlist validator |
| `src/analyst/charts/expressions.py` | tokenises and checks Vega expressions |
| `src/analyst/charts/theme.json`, `theme.py` | role colours and Vega config for both themes; role resolution |
| `src/analyst/charts/render.py`, `_render_worker.py` | PNG in a separate process |
| `src/analyst/charts/tables.py` | table spec, sort, page, units, CSV |
| `src/analyst/charts/switch.py` | valid type switches |
| `src/analyst/charts/versions.py` | version records in the Store |
| `src/analyst/middleware/chart_versions.py` | writes versions, draw limit, "charts in this thread" note |
| `src/analyst/middleware/chart_preview.py` | shows the newest picture to the model |
| `src/analyst/tools/draw_chart.py`, `make_table.py`, `select_chart_version.py` | the tools |
| `src/analyst/skills/design-chart/SKILL.md` | the workflow |
| `web/app/components/charts/renderers/Custom.vue`, `Table.vue` | new renderers |
| `web/app/components/charts/ChartActions.vue` | versions, undo, switch, download |
| `web/app/composables/useChartVersions.ts`, `web/app/lib/chartPng.ts` | version state; PNG composer |

---

### Task 1: Spike — can the agent see, and do both renderers agree?

**Files:**
- Create: `scripts/spike_v1_charts.py`, `docs/superpowers/plans/2026-12-24-v1-followups.md`
- Modify: `pyproject.toml`, `uv.lock` (add `vl-convert-python==1.9.0.post1`), `config/models.yaml`, `src/analyst/providers/catalog.py`
- Test: `tests/unit/test_model_catalog.py`

**Interfaces:**
- Produces: `ModelInfo.vision: bool | None = None`; Ruling V1-R1 with the Vega pins, the picture channel (`"tool_result"` or `"user_message"`) and the cost of one look.

- [ ] **Step 1:** Write failing `test_vision_flag`: an entry with `vision: true` loads as `True`; an entry without it loads as `None`.
- [ ] **Step 2:** Run it (FAIL), add the field, run it (PASS). Set `vision: true` for `openai:gpt-6-luna`, with a comment citing the model page ("Input modalities: text, image", read 2026-12-24).
- [ ] **Step 3:** In the spike, render 5 synthetic charts through `vl-convert`, each with one planted flaw: overlapping x labels; missing y-axis title; 12 series in one plot; a label cut off at the edge; an unreadable tick format. Add 2 clean charts.
- [ ] **Step 4:** Send each picture to the default model as image content in a tool result, then as a user message, 2 repetitions each, asking "List any legibility problems, or say none". Run the calls concurrently, at most 4 at a time. Record hits, false alarms on clean charts, tokens, cost and seconds.
- [ ] **Step 5:** Record which Vega-Lite and Vega versions `vl-convert` bundles. Render one layered spec there and in Chromium with the matching pins, and compare the two pictures side by side. Check whether Public Sans must be shipped as a TTF for `vl-convert`.
- [ ] **Step 6:** Measure the lazy Vega chunk with `nuxt build` (gzip size).
- [ ] **Step 7:** Write Ruling V1-R1. **Decision rule:** at least 4 of 5 flaws found → looking is on. Otherwise set `vision: false`, continue without looking, and tell the owner.
- [ ] **Step 8:** Commit `feat(v1): spike — chart pictures, renderer parity, vision flag`.

### Task 2: The custom chart spec and its validator

**Files:**
- Create: `src/analyst/charts/custom.py`, `src/analyst/charts/expressions.py`
- Modify: `src/analyst/charts/spec.py` (union, `chart_handles`), `src/analyst/charts/validate.py`, `src/analyst/charts/__init__.py`
- Test: `tests/unit/test_custom_chart.py`, `tests/unit/test_expressions.py`

**Interfaces:**
- Produces:
  - `class CustomChart(BaseModel)`: `kind: Literal["custom"]`, `title: str` (1–120), `data: dict[str, str]` (1–6 entries, names `[a-z][a-z0-9_]{0,31}`), `vega: dict[str, Any]`; compact JSON of `vega` ≤ 3,600 characters, so `describe` can return it whole.
  - `validate_custom(spec: CustomChart, store: ResultStore) -> list[str]`: returns warnings, raises `InvalidRequestError(message, hint=…)`.
  - `check_expression(text: str, *, columns: set[str], allow_numbers: Callable[[float], bool]) -> None`
  - `ROLES = ("measured", "predicted", "comparison", "range", "cat-1", …, "cat-6", "sequential")`
  - `CUSTOM_ROW_LIMIT = 5000`
- `chart_handles` returns `data.values()` for a custom chart, without duplicates and in order.

- [ ] **Step 1: Write the failing rejection test**, parametrized; each case raises and the hint names the fix:

```python
REJECTED = {
    "url": {"data": {"url": "https://x.test/a.csv"}},
    "nested_url": {"layer": [{"data": {"url": "//x.test"}, "mark": "line"}]},
    "inline_values": {"data": {"values": [{"a": 1}]}},
    "sequence": {"data": {"sequence": {"start": 0, "stop": 9}}},
    "image_mark": {"mark": "image"},
    "geoshape": {"mark": {"type": "geoshape"}},
    "href": {"encoding": {"href": {"field": "link"}}},
    "url_channel": {"encoding": {"url": {"field": "link"}}},
    "config": {"config": {"background": "red"}},
    "usermeta": {"usermeta": {"embedOptions": {}}},
    "raw_colour": {"mark": {"type": "line", "color": "#ff0000"}},
    "raw_scale_range": {"encoding": {"color": {"field": "c", "scale": {"range": ["red"]}}}},
    "unknown_data_name": {"data": {"name": "nope"}},
    "unknown_column": {"encoding": {"x": {"field": "nope"}}},
    "predicted_on_history": {"mark": {"type": "line", "color": "predicted"}},
    "untraced_text": {"mark": {"type": "text"}, "encoding": {"text": {"value": "Peak 99,999"}}},
    "untraced_rule": {"mark": "rule", "encoding": {"y": {"datum": 99999}}},
    "untraced_filter": {"transform": [{"filter": "datum.y > 99999"}]},
    "calculate_constant": {"transform": [{"calculate": "datum.y * 1.37", "as": "z"}]},
}
```

- [ ] **Step 2: Write the failing acceptance tests:**
  - `test_layered_rolling_average`: a bar layer plus a `window` transform line (`frame: [-2, 2]`) and a rule at a value in the handle → no error.
  - `test_predicted_allowed_on_forecast_handle`.
  - `test_transform_output_columns_usable`: a field named in `as` can be encoded later.
  - `test_layout_numbers_free`: `size: 60`, `opacity: 0.4`, `bin: {maxbins: 20}`, `scale: {domain: [0, 100]}` pass.
  - `test_bar_nonzero_baseline_warns`: returns one warning.
  - `test_removed_axis_title_warns` (added by Ruling V1-R1): a quantitative x or y whose title is null or empty returns one warning.
  - `test_years_in_title_pass`: "Trips in 2025" passes; the title "Up 37%" with no matching cell is rejected.
  - `test_row_limit`: 5,001 rows → error whose hint mentions aggregating.
  - `test_awkward_column_names`: columns `a.b`, `a[0]` and `avg(fare)` → an error telling the agent to rename the column with `run_sql` (Review Focus 2).
- [ ] **Step 3: Write failing expression tests:** allowed: `datum.y / datum.total * 100`, `datum['y'] > 0`, `format(datum.y, ',.0f')`. Rejected: an unknown function, member access on anything but `datum` or a declared param, assignment, `;`, a backtick, and a string literal containing an untraced number.
- [ ] **Step 4:** Run all (FAIL).
- [ ] **Step 5: Implement.**
  - Walk the spec with an allowlist of keys per node type; unknown keys are rejected by path. Track the data name in force and the columns added by transforms while descending.
  - A number traces when `analyst.verify.numbers.matches` accepts it against a numeric cell of a handle in `data`; text goes through `extract_numbers`. Import `analyst.verify` inside the function: it imports `analyst.charts`.
  - `calculate` constants: 0, 1, 100, 1,000, 1,000,000. `filter` constants: those, or traced.
  - Expression functions: `abs, ceil, floor, round, sqrt, log, exp, pow, min, max, isValid, isNumber, toNumber, toString, lower, upper, format, timeFormat, year, quarter, month, date, day, hours, if`.
- [ ] **Step 6:** Run (PASS), with `tests/unit/test_chart_spec.py` and `tests/unit/test_dataset_agnostic.py`.
- [ ] **Step 7:** Commit `feat(v1): custom chart spec and allowlist validator`.

### Task 3: Theme, payload and picture

**Files:**
- Create: `src/analyst/charts/theme.json`, `theme.py`, `render.py`, `_render_worker.py`; `web/tests/unit/chartTheme.test.ts`
- Modify: `src/analyst/charts/payload.py`
- Test: `tests/unit/test_chart_theme.py`, `tests/unit/test_chart_render.py`, `tests/unit/test_chart_payload.py`

**Interfaces:**
- Consumes: `CustomChart`, `ROLES` (Task 2).
- Produces:
  - `resolve_theme(vega: dict, theme: Literal["light", "night"]) -> dict`: role names replaced by colours, our `config` added.
  - Payload `data` for `custom`: `{"views": {"light": <spec>, "night": <spec>}, "datasets": {name: [row, …]}}`. The browser resolves nothing.
  - `render_png(stored: StoredChart, store: ResultStore, *, width: int = 1024) -> Path`: writes `charts/<chart_id>.png` next to the JSON, light theme; reuses an existing file; raises `InvalidRequestError` after 10 s or on a Vega error, with the first line of Vega's message.

- [ ] **Step 1: Write failing tests:**
  - `test_roles_resolve_in_both_themes`: no role name is left; light `predicted` is `#c8322b` and night is `#e0574b`.
  - `chartTheme.test.ts`: every colour in `theme.json` equals the one in `tokens.css` and `palette.ts`.
  - `test_custom_payload_nulls_stay_null`: None and NaN become `null`; a rendered line has a gap (Review Focus 1).
  - `test_custom_payload_dates_iso` and `test_custom_payload_respects_cutoff_segment`.
  - `test_png_renders_and_is_cached`: PNG signature, width ≤ 1,024; the second call starts no process.
  - `test_png_timeout_kills_process`: a worker that sleeps is killed and raises; no process remains.
  - `test_png_makes_no_request`: with a local listener on a free port, a hostile spec passed straight to the worker (skipping the validator) causes no connection.
- [ ] **Step 2:** Run (FAIL).
- [ ] **Step 3: Implement.** Ship Public Sans as TTF with its licence and register it in the worker (added by Ruling V1-R1). The worker is `python -I -m`-style: read the resolved spec on stdin, write PNG bytes to stdout, with an empty allowed-URL list for `vl-convert`. Start it in its own process group so a timeout kills everything.
- [ ] **Step 4:** Run (PASS). Commit `feat(v1): chart theme, custom payload and PNG render`.

### Task 4: Tables

**Files:**
- Create: `src/analyst/charts/tables.py`, `src/analyst/tools/make_table.py`
- Modify: `src/analyst/charts/spec.py`, `validate.py`, `payload.py`, `src/analyst/http/app.py`, `src/analyst/tools/__init__.py`, `src/analyst/prompts.py`
- Test: `tests/unit/test_tables.py`, `tests/unit/test_http_app.py`, `tests/unit/test_tools.py`

**Interfaces:**
- Produces:
  - `class TableChart(BaseModel)`: `kind: Literal["table"]`, `title`, `handle: str`, `columns: list[str] | None`.
  - Tool `make_table(handle: str, title: str, columns: list[str] | None = None)` → artifact `{"chart_id", "kind": "table", "handles"}`. Added to `DATA_TOOLS`.
  - `GET /charts/{dataset}/{segment}/{chart_id}?page=0&sort=<column>&desc=<bool>` → `data: {"columns": [{"name", "type": "number"|"integer"|"date"|"text"|"boolean", "unit": str | None}], "rows": [[…]], "page", "page_size": 1000, "total", "shown"}`.
  - `GET /charts/{dataset}/{segment}/{chart_id}/csv?sort=&desc=` → `text/csv` attachment.
  - `column_units(card: SummaryCard, service: DataService) -> dict[str, str]`: only for governed handles, from the semantic layer.

- [ ] **Step 1: Write failing tests:**
  - `test_sort_before_cap`: 50,001 rows with the largest value last; `desc=true` returns it first; `total == 50001`, `shown == 50000`.
  - `test_pages_partition_rows`: pages are disjoint and complete; equal keys keep a stable order.
  - `test_nulls_sort_last` in both directions.
  - `test_big_integers_exact`: `9007199254740993` arrives as the string `"9007199254740993"` in an `integer` column (Review Focus 4).
  - `test_units_only_from_governed`: `revenue` has its unit from `query_metrics`, none from `run_sql`.
  - `test_csv_matches_table`: same order and columns; the text `=1+1` becomes `'=1+1`; the number `-5` is unchanged.
  - `test_table_under_cutoff`: another segment's chart id returns 404 for the page and the CSV.
  - `test_unknown_sort_column`: 400 with the valid names.
- [ ] **Step 2:** Run (FAIL). Implement. Sort with pyarrow over the full stored table, then cap.
- [ ] **Step 3:** Prompt: add to `TOOL_POLICY`: "When the user wants to see rows, call `make_table` on the handle; never type a data table into the narrative." Update the prompt tests.
- [ ] **Step 4:** Run (PASS). Commit `feat(v1): tables from stored results, with sort, paging and CSV`.

### Task 5: Versions, undo and type switch (server)

**Files:**
- Create: `src/analyst/charts/versions.py`, `switch.py`, `src/analyst/middleware/chart_versions.py`, `src/analyst/tools/select_chart_version.py`
- Modify: `src/analyst/tools/make_chart.py`, `make_table.py`, `describe.py`, `src/analyst/verify/artifacts.py`, `src/analyst/http/app.py`, `payload.py`, `src/analyst/agent.py`
- Test: `tests/unit/test_chart_versions.py`, `tests/unit/test_chart_switch.py`, `tests/unit/test_artifacts.py`

**Interfaces:**
- Produces:
  - Store namespace `("charts", thread_id)`. Append-only version items, key `<root>:<created_at ISO>:<chart_id>`, value `{"root", "chart_id", "kind", "title", "segment", "created_at", "by": "agent" | "user"}`. Selection item, key `<root>:selected`, value `{"root", "chart_id"}`. Adding a version also selects it. The web reads and writes the same shapes.
  - `async add_version(store, thread_id, *, chart, revises: str | None, by) -> str` (the root); `async list_versions(store, thread_id) -> dict[str, Lineage]`; `Lineage(root: str, versions: list[VersionItem], selected: str)`.
  - `make_chart(spec, revises=None)` and `make_table(..., revises=None)`; artifacts gain `"revises"` and `"root"`.
  - Tool `select_chart_version(chart_id: str, version: int)`, async, artifact `{"chart_id", "root", "kind", "handles"}`.
  - `describe("c_…")` returns the stored spec as compact JSON.
  - `switch_options(spec, store) -> list[str]` from `line, area, bar, hbar, table`; `switch_spec(spec, to, store) -> ChartSpec`; payloads gain `"switch": [...]`; `POST /charts/{dataset}/{segment}/{chart_id}/switch` with `{"kind"}` → `{"chart_id"}`.
  - `ANALYST_TOOLS = [*DATA_TOOLS, select_chart_version]`, used by `build_analyst_agent` only. The background worker and helpers keep their lists.

- [ ] **Step 1: Write failing tests:**
  - `test_first_chart_is_v1`; `test_revision_is_v2_and_selected`; `test_revise_a_middle_version_keeps_later_ones`.
  - `test_pre_v1_chart_can_be_revised`: no records exist; the old id becomes v1 and the new one v2 (Review Focus 5).
  - `test_select_during_draw_keeps_both`: a user selection written between the draw's start and end loses no version; the later write is the selection (Review Focus 3).
  - `test_unknown_revises_is_an_error`.
  - `test_note_lists_selected_versions`: the model request holds one note with root, version number, selected id, kind and title for at most the 10 newest charts; the saved state has no such message; there is no note in a thread without charts.
  - `test_select_tool`: version 1 of 3 → selected; version 9 → error listing 1–3.
  - `test_artifacts_one_per_root`: draw, revise, revise → only the last; a selected older version → that one; two different charts → both, in first-made order.
  - `test_switch_options`: temporal line → `area, bar, table`; bar over text categories → `hbar, table`; fan, map, heatmap, box, histogram, KPI and small multiples → `table`; custom and table → none.
  - `test_switch_route`: valid → new id that renders; invalid → 400 with the options; other segment → 404.
- [ ] **Step 2:** Run (FAIL). Implement. Store writes happen in the middleware's `awrap_tool_call`, with the async store API as in `analyst.steer`, because the tools themselves are synchronous. The note is request-only, like `BudgetNotes`.
- [ ] **Step 3:** Run (PASS), with `test_dedupe.py`, `test_budget.py` and `test_graph.py`. Commit `feat(v1): chart versions, undo and type switch`.

### Task 6: `draw_chart` and looking

**Files:**
- Create: `src/analyst/tools/draw_chart.py`, `src/analyst/middleware/chart_preview.py`, `src/analyst/skills/design-chart/SKILL.md`
- Modify: `src/analyst/tools/__init__.py`, `src/analyst/agent.py`, `src/analyst/prompts.py`, `src/analyst/middleware/chart_versions.py`
- Test: `tests/unit/test_draw_chart.py`, `tests/unit/test_chart_preview.py`, `tests/unit/test_skills.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: tool `draw_chart(title: str, data: dict[str, str], spec: dict, revises: str | None = None)`, artifact `{"chart_id", "kind": "custom", "handles", "revises", "root", "png": bool}`; `MAX_DRAWS = 3`; `ChartPreview` middleware. `draw_chart` joins `ANALYST_TOOLS`.

- [ ] **Step 1: Write failing tests:**
  - `test_draw_returns_id_and_warnings`; `test_draw_error_has_hint` (an invalid spec returns an error message and stores nothing).
  - `test_cannot_revise_a_fan`: error telling the agent to make a separate chart.
  - `test_fourth_draw_refused`: per chart and per turn; validation errors don't count; a new question resets it; another chart has its own count.
  - `test_picture_shown_once`: the model call right after a draw has exactly one image; the next call has none; two draws in one step → only the last.
  - `test_no_image_in_state`: no base64 or image block in the saved messages or trace.
  - `test_no_vision_no_picture`: `vision` false or null → no image and no error.
  - `test_render_failure_still_returns_chart`: the PNG fails, the chart id is returned with a warning.
  - Scripted conversation `test_revise_keeps_lineage`: built-in bar → `draw_chart(revises=bar)` → "bigger label" → one root, three versions, and the answer lists only the last.
- [ ] **Step 2:** Run (FAIL). Implement. The preview reads the PNG off the event loop and uses the channel from Ruling V1-R1. Place `ChartPreview` just before `SteerInbox`.
- [ ] **Step 3: Skill and prompt.** `design-chart` covers, in order: prefer a built-in kind; put labels and marked values in handle columns; draw; check overlap, cut-off text, tick format, series count and units; revise or stop. It includes one layered example with a rolling average and a marked maximum. In `WORKFLOW_POLICY`, name the skill for "a custom or revised chart". Don't grow the cached prompt by more than 120 tokens.
- [ ] **Step 4:** Run (PASS). Live check with the default model, two threads at once: "average fare by hour, with a rolling average and the peak marked", and a revision of it. Record the calls, cost and pictures in the followups.
- [ ] **Step 5:** Commit `feat(v1): draw_chart with a look-and-fix loop`.

### Task 7: Custom charts in the browser

**Files:**
- Create: `web/app/components/charts/renderers/Custom.vue`
- Modify: `web/package.json`, `web/pnpm-lock.yaml`, `web/app/lib/payload.ts`, `web/app/components/charts/ChartCard.vue`, `web/app/pages/lab/charts.vue`
- Test: `web/tests/unit/Custom.test.ts`, `payload.test.ts`, `web/tests/e2e/gallery.spec.ts`, `perf.spec.ts`

**Interfaces:**
- Consumes: the `custom` payload (Task 3).
- Produces: `CustomData = { views: Record<Theme, object>; datasets: Record<string, Record<string, unknown>[]> }`; `Custom.vue` props `data`, emits `drawn`, exposes `toPng(scale: number): Promise<Blob>`.

- [ ] **Step 1: Write failing tests:**
  - The view is built with the AST interpreter and a loader whose every method rejects.
  - `<img onerror>` in a data value shows as text in the tooltip.
  - Unmounting finalises the view; a theme change redraws; reduced motion disables transitions.
  - A Vega error shows the card's error state and leaves the rest of the answer intact.
- [ ] **Step 2:** Run (FAIL). Implement with `import()` so Vega loads only when a custom chart mounts. Use the canvas renderer, so freezing works as it does today.
- [ ] **Step 3: E2E.** Three goldens (layered rolling average, faceted, scatter with a marked point) in both themes. With a CSP that forbids `unsafe-eval`, they still draw. The network log shows no Vega chunk on a page without custom charts. Existing goldens and budgets are unchanged.
- [ ] **Step 4:** Commit `feat(web): custom chart renderer`.

### Task 8: Tables in the browser

**Files:**
- Create: `web/app/components/charts/renderers/Table.vue`
- Modify: `web/package.json`, `web/pnpm-lock.yaml`, `web/app/lib/payload.ts`, `web/app/lib/api.ts`, `web/app/components/charts/ChartCard.vue`
- Test: `web/tests/unit/Table.test.ts`, `api.test.ts`, `web/tests/e2e/gallery.spec.ts`

**Interfaces:**
- Consumes: the routes in Task 4.
- Produces: `api().table(dataset, segment, id, { page, sort?, desc? })`, `api().csvUrl(dataset, segment, id, { sort?, desc? })`.

- [ ] **Step 1: Write failing tests:** a header click sorts through the server (ascending, descending, original) and resets to page 0; `aria-sort` is set and headers work from the keyboard; numbers align right with tabular figures and the unit sits in the header; null shows as "—"; big-integer strings are shown digit for digit; scrolling to the end fetches the next page once; a late response for an old sort is ignored; a capped table says "first 50,000 of N rows"; the CSV link carries the current sort.
- [ ] **Step 2:** Run (FAIL). Implement with TanStack Table (manual sorting) and Virtual. Fixed-height body of at most 420 px with a sticky header.
- [ ] **Step 3:** Goldens in both themes; a 50,000-row table scrolls within the existing scroll budget. Commit `feat(web): table renderer`.

### Task 9: Versions, undo, switch and download in the browser

**Files:**
- Create: `web/app/components/charts/ChartActions.vue`, `web/app/composables/useChartVersions.ts`, `web/app/lib/chartPng.ts`
- Modify: `web/app/components/chat/AnswerCard.vue`, `ChatColumn.vue`, `web/app/components/charts/ChartCard.vue`, `web/app/pages/index.vue`, `web/app/lib/api.ts`
- Test: `web/tests/unit/ChartActions.test.ts`, `useChartVersions.test.ts`, `chartPng.test.ts`, `AnswerCard.test.ts`

**Interfaces:**
- Consumes: the Store shapes and the switch route (Task 5), `toPng` (Task 7).
- Produces: `useChartVersions(client, threadId)` → `{ lineageOf(chartId), select(root, chartId), append(root, chart), refresh() }`; `composePng(card: HTMLElement, opts: { title, legend, source, theme, scale: 2 }): Promise<Blob>`.

**Behaviour:** the newest answer that holds a chart carries its live controls: `v3 ▾`, undo, type, download. Earlier answers keep showing the version they were given, with a plain `v1` tag.

- [ ] **Step 1: Write failing tests:**
  - Undo selects the previous version, updates the card and writes the selection; it is disabled at v1.
  - The version menu lists each version's title and who made it (agent or you).
  - The type menu shows only `payload.switch`; choosing one posts, appends a version by `user` and selects it; an error leaves the chart as it was and shows the server's hint.
  - A failed Store write shows "Couldn't save this version" and restores the previous one.
  - A reload shows the selected version; a finished run refreshes the list.
  - PNG: file name from the title; title, legend and source handle included; 2×; current theme and zoom; a frozen card thaws first.
- [ ] **Step 2:** Run (FAIL). Implement. Controls use existing tokens and are reachable by keyboard, with visible labels or `aria-label`.
- [ ] **Step 3:** `make web-test`, `make web-typecheck`, `make web-e2e`. Commit `feat(web): chart versions, undo, type switch and PNG download`.

### Task 10: Eval, acceptance and docs

**Files:**
- Create: `evals/datasets/agent_charts.jsonl` (8 rows, `v001`–`v008`)
- Modify: `evals/graders/agent.py`, `evals/target.py`, `scripts/eval_agent.py`, `README.md`, `DESIGN.md`, `CLAUDE.md`, the followups
- Test: `tests/unit/test_agent_graders.py`, `tests/unit/test_eval_runner.py`

**Interfaces:**
- Produces: checks `custom_layers(*marks)`, `chart_uses_column(name)`, `one_version_shown()`, `no_table_in_narrative()`; `scripts/eval_agent.py --dataset charts`.

- [ ] **Step 1:** Write failing grader tests, one pass and one fail per check. Implement.
- [ ] **Step 2: The 8 questions:** rolling average; marked maximum; two layered measures normalised to 100; a threshold line taken from data; small panels with a shared annotation; a forecast with an extra comparison chart beside it; "show me the rows"; a plain ranking that must stay a built-in chart.
- [ ] **Step 3:** Run the original eval and the chart eval at the same time, within the configured concurrency. **Acceptance:** no drop from the H1 result on the original rows; at least 6 of 8 chart rows; questions that draw no custom chart cost at most 5% more. Explain every changed row in one line.
- [ ] **Step 4: Live acceptance** in the dashboard under `./dev.sh`: "plot average fare by hour" → "add a rolling average and mark the peak hour" → "make the peak label bigger" → undo, once clicked and once typed → "show me the rows" → download the PNG and the CSV. Repeat the first two steps under a cutoff. Save screenshots.
- [ ] **Step 5:** Update the docs. Final whole-branch review (opus; Tasks 2, 3 and 7 are the security focus), one fix wave, clean re-review. Commit `feat(v1): chart eval, acceptance and docs`.

## Reviewers

Opus for Tasks 2, 3, 5 and 7 (security and concurrency); sonnet for the rest.
