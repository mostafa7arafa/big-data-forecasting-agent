# Agent charts eval set: owner review

Generated from `evals/datasets/agent_charts.jsonl` (8 rows, `v001`–`v008`). Gold numbers come from each row's `gold_sql` on the full data (`scripts/build_gold.py --set charts`), only where the question asks for a number (`v002`, `v003`, `v004`, `v008`), plus future actuals for the forecast row (`v006`, `forecast_skill` only).

| id | category | tier | question | expected tools | cutoff | gold_check |
|---|---|---|---|---|---|---|
| v001 | lookup | 2 | Plot monthly total trips from January 2023 through September 2026 as bars with a 3-month trailing rolling average line overlaid. | draw_chart | - | `chart_kind('custom')`, `charts_shown(1)`, `custom_layers('bar', 'line')`, `multi_series()`, `chart_uses_column('*trip*')`, `one_version_shown()` |
| v002 | lookup | 2 | Plot the average fare on valid trips by pickup hour of day in 2025, mark the peak hour on the chart, and state which hour had the highest average fare and what that average fare was. | draw_chart | - | `chart_kind('custom')`, `charts_shown(1)`, `custom_layers('line\|bar\|area')`, `marks_one()`, `chart_uses_column('*hour*', 'hr', '*_hr', 'hr_*')`, `chart_uses_column('*fare*')`, `one_version_shown()` |
| v003 | comparison | 3 | Compare monthly total trips and monthly valid-trip revenue from January 2023 through September 2026 on one chart, indexed to 100 in January 2023 with a baseline at 100, and give both indexed values in September 2026. | draw_chart | - | `chart_kind('custom')`, `charts_shown(1)`, `custom_layers('line', 'rule\|line')`, `indexed_y(1000)`, `multi_series()`, `one_version_shown()` |
| v004 | lookup | 2 | Plot monthly total trips in 2025 with a horizontal reference line at the 2025 monthly average, and state what that 2025 monthly average was. | draw_chart | - | `chart_kind('custom')`, `charts_shown(1)`, `custom_layers('bar\|line\|area', 'rule\|line')`, `chart_uses_column('*trip*')`, `one_version_shown()` |
| v005 | lookup | 3 | Plot monthly total trips from January 2024 through December 2025 in separate panels for Manhattan, Queens, and Brooklyn, with a shared vertical marker at January 2025 in every panel. | draw_chart | - | `chart_kind('custom')`, `charts_shown(1)`, `custom_panels(3, '*borough*\|*zone*')`, `panel_layers('line\|bar\|area', 'rule\|line\|point\|text')`, `chart_uses_column('*trip*', 'manhattan', 'queens', 'brooklyn')`, `one_version_shown()` |
| v006 | forecast | 3 | Forecast total daily trips for the next 14 days, and also show a separate chart comparing January 2026 daily trips with January 2025 daily trips. | query_metrics, forecast | 2026-01-31 | `forecast_shape('daily_trips', 'D', 14)`, `charts_shown(2)`, `chart_kind('forecast_fan')`, `chart_kind('line', 'bar', 'area', 'custom')`, `chart_uses_column('*date*', '*day*', '*period*', '*time*', 'dt', 'ds', 'dom')`, `one_version_shown()` |
| v007 | lookup | 1 | Show me a table of monthly total trips and average fare on valid trips for each month of 2025. | make_table | - | `chart_kind('table')`, `charts_shown(1)`, `chart_rows(12, 12)`, `no_table_in_narrative()`, `chart_uses_column('*trip*')`, `chart_uses_column('*fare*')`, `one_version_shown()` |
| v008 | lookup | 1 | Chart the top 10 pickup taxi zones by total trips in 2025, and name the top zone and its trip count. | make_chart | - | `chart_kind('bar')`, `charts_shown(1)`, `chart_rows(1, 10)`, `chart_uses_column('*zone*')`, `chart_uses_column('*trip*')`, `one_version_shown()` |

## Check syntax notes

- `chart_kind(*kinds)`: accepts any chart kind including `'custom'` and `'table'`, and multiple kinds as alternatives (passes if any answer chart, or the inner kind of a `small_multiples` chart, matches one of `kinds`).
- `charts_shown(n)`: requires `answer.charts` to list exactly `n` charts (stops a second draft drawn without `revises` from passing alongside v1).
- `custom_layers(*marks)`: checks that an answer custom chart's Vega-Lite spec contains all listed mark requirements across `layer`, `hconcat`, `vconcat`, `concat`, `facet`, and `repeat`-like `spec` nesting (reading string or object `mark.type`). Pipe-separated names (`'point|text'`, `'rule|line'`) allow valid alternatives; matching is one-to-one across mark occurrences so `('line', 'rule|line')` requires two layers rather than one lone line.
- `custom_panels(count[, facet_pattern])`: requires a custom chart split into panels via a facet (whose facet field matches the optional case-insensitive shell pattern, e.g. `'*borough*|*zone*'`) or `count` listed views (`concat`/`hconcat`/`vconcat`).
- `panel_layers(*marks)`: checks that every individual panel of a custom chart (each listed view under `concat`/`hconcat`/`vconcat`, or the `spec` inside a `facet`) satisfies all listed mark requirements.
- `marks_one()`: checks that a custom chart singles out a value via an encoding `condition` on a highlight channel (`color`, `fill`, `stroke`, `size`, `opacity`, `fillOpacity`, `strokeOpacity`, `text`), OR a second layer whose data is 1 row (`rows == 1`), filtered locally, aggregated, ranked by a window (`rank`/`dense_rank`/`row_number`/etc.), or positioned by a single `datum`. A second layer drawing a mark on every row fails.
- `indexed_y(limit)`: fails when every data-series `y` column (ignoring `rule`/`text` annotation layers) is a stored handle column (or fold of stored columns) whose card-statistic maximum exceeds `limit`; any column calculated in the chart passes.
- `multi_series()`: checks that a chart encodes 2+ data series (at least two distinct data `y` fields, or a `color`/`stroke`/`strokeDash`/`detail`/`series`/`facet` field).
- `chart_rows(min_rows, max_rows)`: checks that an answer chart's displayed row count (from the handle card's `rows`, capped by `bar.top_n` when set) falls in `[min_rows, max_rows]`.
- `chart_uses_column(*patterns)`: checks real encoded fields (`encoding.*.field`, `encoding.*.condition.field`, `facet`/`row`/`column` fields, built-in spec column fields, and table columns resolved from explicit `columns` or the bound handle's column list) against case-insensitive whole-name shell patterns (`*trip*`, `*fare*`, etc.). Strings in titles, axis labels, `datum`/`value`, or unencoded transforms never count; transform `"as"` outputs count only when encoded.
- `one_version_shown()`: checks `outputs["chart_roots"]` so no two charts in `answer.charts` belong to the same lineage (and no chart id repeats). Two separate charts pass; two versions of one chart fail.
- `no_table_in_narrative()`: fails on any GFM markdown table (header + matching delimiter row) outside fenced, indented, or inline code; stray pipes in prose or code pass.

## Row-by-row review

### v001 — Rolling average
- **Asked:** Monthly total trips (Jan 2023–Sep 2026) as bars with a 3-month trailing rolling average line overlaid.
- **Passes:** One custom chart (`charts_shown(1)`) with both `bar` and `line` marks, two distinct series (`multi_series()`), encoding a `*trip*` column (`trips`, `trip_count`, `monthly_trips`, etc.), one final version. Both Vega `window` transforms and SQL-computed rolling columns pass.
- **Fails:** A built-in chart, a chart missing either `bar` or `line`, plotting raw `trips` identically on both layers without a rolling column (`multi_series()`), plotting another measure (`avg_fare`), or showing two drafts drawn without `revises` (`charts_shown(1)`).
- **Why fair:** The question explicitly asks for bars plus an overlaid rolling average line; shell patterns accept any sensible SQL alias; rolling computation method and styling stay open.
- **Left open:** Exact rolling-window arithmetic (e.g. 3-month vs 6-month trailing window, mean vs median) is not verified structurally because it can live inside arbitrary SQL or Vega transforms; confirm visually on live runs.

### v002 — Marked maximum
- **Asked:** Average valid-trip fare by pickup hour in 2025 with the peak hour marked on the chart, plus the peak hour and its average fare in text ($26.02 at hour 5).
- **Passes:** One custom chart with a `line`, `bar`, or `area` mark that singles out the peak (`marks_one()`: encoding `condition` on colour/size/opacity/text, OR a 1-row/filtered/aggregated/ranked/datum marker layer), encoding an hour column (`*hour*`/`hr`) and a `*fare*` column, one final version, and stating $26.02.
- **Fails:** A plain single-layer chart without a condition, a line + points drawn on every hour without singling out a peak (`marks_one()`), a built-in chart, wrong columns, wrong peak fare, or multiple charts shown.
- **Why fair:** Accepts both a single bar/line chart with a highlighted peak (`encoding.color.condition`) and two-layer designs (`point`/`text`/`rule` via 1-row handle, filter, aggregate, or rank window), plus aliases like `hr` and `avg_fare_amount`.
- **Left open:** The peak hour integer (`5`) is not in `key_values` because `analyst.verify.numbers.extract_numbers` masks clock expressions (`5 AM`, `5:00 AM`), so keying `5` would falsely fail valid prose. Checking whether the narrative states the wrong hour alongside the right fare stays a visual/manual spot-check.

### v003 — Two layered measures normalised to 100
- **Asked:** Monthly total trips and monthly valid-trip revenue (Jan 2023–Sep 2026) on one chart indexed to Jan 2023 = 100 with a baseline at 100, plus both September 2026 indexed values (126.39 and 145.44).
- **Passes:** One custom chart with `line` plus a `rule` or second `line`, encoding both series (`multi_series()`: two `y` fields or a colour/series field from `fold`/SQL `UNION ALL`), with indexed `y` values (`indexed_y(1000)`: stored max ≤ 1,000 or calculated in chart), one final version, and both September 2026 indexed values.
- **Fails:** Raw un-indexed trips/revenue (> 1,000, fails `indexed_y(1000)`), a single raw series plus baseline rule (fails `multi_series()` and `indexed_y(1000)`), a single unlayered line with no baseline, a built-in chart, wrong indexed values, or multiple charts shown.
- **Why fair:** Allows two separate layers, `fold`, or SQL `UNION ALL`, and either SQL pre-indexing or Vega `calculate` transforms without prescribing column names, while proving both measures are plotted on an indexed scale and verifying the normalization math via the September 2026 key values.
- **Left open:** Exact base-month indexing formula for intermediate months (Jan 2023 = 100 vs another base month) is checked at September 2026 in prose and bounded by `<= 1,000` on the plotted scale; intermediate curve shape is verified visually.

### v004 — Threshold line taken from data
- **Asked:** Monthly total trips in 2025 with a horizontal reference line at the 2025 monthly average, plus that average (4,060,215.33).
- **Passes:** One custom chart pairing `bar`, `line`, or `area` with a `rule` or `line` threshold layer, encoding a `*trip*` column (`trips`, `num_trips`, etc.), one final version, and stating the 2025 monthly average.
- **Fails:** A single-layer chart with no threshold line, a built-in chart, wrong measure, wrong average, or multiple charts shown.
- **Why fair:** Accepts bars, lines, or area for the monthly series, either `rule` or constant `line` for the threshold, and any sensible trip-count column alias.
- **Left open:** Checking that the threshold line's plotted value specifically equals the mean (rather than the max or median) across arbitrary SQL handles or Vega transforms is not enforced structurally (though `answer_values` gates the stated mean); confirm visually on live runs.

### v005 — Small panels with a shared annotation
- **Asked:** Monthly total trips (Jan 2024–Dec 2025) in separate panels for Manhattan, Queens, and Brooklyn, with a shared vertical marker at January 2025 in every panel.
- **Passes:** One custom chart split into panels (`custom_panels(3, '*borough*|*zone*')`: faceted by a borough/zone column OR 3 listed concat views), with a data mark (`line`/`bar`/`area`) and an annotation mark (`rule`/`line`/`point`/`text`) in **every** panel (`panel_layers`), encoding either a `*trip*` column or wide borough columns (`manhattan`, `queens`, `brooklyn`), and one final version.
- **Fails:** A single un-paneled chart with 3 coloured lines (`custom_panels`), a chart faceted by `year` instead of borough (`custom_panels` facet pattern), 3 concat panels with the marker in only one panel (`panel_layers`), a built-in `small_multiples` chart, or multiple charts shown.
- **Why fair:** Both `facet` + `layer` and 3-panel `hconcat`/`vconcat`/`concat` (long or wide borough columns) pass, while rejecting wrong facet dimensions and partially annotated concat panels.
- **Left open:** Whether the facet handle contains exactly those 3 boroughs (not 5) and whether the vertical marker is placed specifically at `2025-01-01` (rather than another date) are checked visually on live runs.

### v006 — Forecast with an extra comparison chart beside it
- **Asked:** Under cutoff `2026-01-31`, forecast total daily trips for the next 14 days (`2026-02-01`..`2026-02-14`) and show a separate chart comparing January 2026 daily trips with January 2025 daily trips.
- **Passes:** Exactly 2 charts (`charts_shown(2)`): a valid `daily_trips` 14-day forecast (`forecast_shape`) rendered as `forecast_fan`, plus a separate `line`, `bar`, `area`, or `custom` comparison chart encoding a time/day column (`*date*`/`*day*`/`*period*`/`*time*`/`dt`/`ds`/`dom`), in two separate lineages (`one_version_shown()`).
- **Fails:** Returning only the forecast fan or 3 charts (`charts_shown(2)`), dropping the fan, comparing borough totals instead of daily trips (`chart_uses_column`), showing two versions of one lineage, or missing the 14-day forecast grid.
- **Why fair:** Allows any reasonable chart form (`line`, `bar`, `area`, or `custom`) and any natural date/day-of-month column name for the second chart while ensuring it is actually a time-based daily comparison beside the fan.
- **Left open:** Confirming that the comparison chart specifically spans January 2026 vs January 2025 (rather than another date window) stays a visual check on live runs.

### v007 — "Show me the rows"
- **Asked:** A table of monthly total trips and valid-trip average fare for each month of 2025.
- **Passes:** One `table` chart (`charts_shown(1)`) with exactly 12 rows (`chart_rows(12, 12)`) whose displayed columns (explicit or inherited from the handle) match `*trip*` and `*fare*`, with no markdown table in the narrative and one version shown.
- **Fails:** Typing a markdown table in the narrative, returning all 45 months instead of 12 (`chart_rows(12, 12)`), returning a plot instead of a table, dropping either measure, or showing multiple charts.
- **Why fair:** Does not require prose key values (which would nudge the model toward typing numbers into a markdown table), accepts any sensible SQL aliases (`trip_count`, `monthly_trips`, `mean_fare`), and supports `columns=None` via the handle's column list.
- **Left open:** Confirming the 12 rows are specifically the 12 months of 2025 (rather than another 12-month window) is checked visually on live runs.

### v008 — Plain ranking that must stay a built-in chart
- **Asked:** Chart the top 10 pickup taxi zones by total trips in 2025, and name the top zone and its trip count (Upper East Side South, 2,125,560).
- **Passes:** One built-in `bar` chart (`charts_shown(1)`, `orientation` vertical or horizontal) showing at most 10 bars (`chart_rows(1, 10)`: either `top_n <= 10` or a handle with `<= 10` rows), encoding a `*zone*` column and a `*trip*` column, one version shown, and stating 2,125,560.
- **Fails:** Drawing a `custom` chart instead of the built-in `bar`, plotting all 260 zones without `top_n` (`chart_rows(1, 10)`), returning a table or non-bar chart, missing the top zone's count, or showing multiple charts.
- **Why fair:** Both vertical and horizontal built-in bars have `kind == 'bar'`, both `LIMIT 10` in SQL and `top_n=10` on a larger handle pass `chart_rows(1, 10)`, and aliases like `zone_name` and `trip_count` pass.
- **Left open:** Sort order (descending vs alphabetical) of the remaining 9 bars is not enforced structurally and is checked visually on live runs.
