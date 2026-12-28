# V1 charts and tables: rulings, measurements and open items

Plan: `2026-12-24-plan-v1-charts-and-tables.md`. Spec: `../specs/2026-12-24-v1-charts-and-tables-design.md`.

## Ruling V1-R1: looking is on, through the tool result (2026-12-26)

`scripts/spike_v1_charts.py` drew seven synthetic charts: five with one planted flaw each, two clean. Every model saw each chart twice per channel and was asked "List any legibility problems in this chart, or say none." A flaw counts only if it was found both times.

| Model | Picture in the tool result: flaws found | Remarks on clean charts | Picture in a user message: flaws found | Remarks on clean charts | Seconds per look | Cost per look |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna (default) | 4/5 | 0/4 | 5/5 | 2/4 | 5.0 | $0.00013 |
| GPT-6 Luna, OpenRouter, low | 4/5 | 0/4 | 5/5 | 1/4 | 3.3 | $0.00010 |
| DeepSeek V4.1 Flash, low | 4/5 | 1/4 | 4/5 | 0/4 | 5.9 | $0.00018 |
| Claude Haiku 5.5, low | 4/5 | 4/4 | 5/5 | 4/4 | 4.3 | $0.00021 |

Seconds and cost are for the tool result. One look with the default model is about 770 tokens in and 100 out. An earlier round with Luna found 4/5 on both channels. Its times are not comparable, because the timer included the wait for a free slot.

- **Decision:** at least 4 of 5, so looking is on. The picture goes in the tool result (`"tool_result"`). It meets the bar on every model, Luna raised no false alarm there, and no extra user message has to be kept from counting as a question.
- **What that costs:** the tool result is worse at noticing something that is absent. Over all five rounds the missing y-axis title was found in 2 of 10 looks there and in 7 of 10 in a user message. The two channels also word the request slightly differently, so this is not a clean comparison.
- **The flaw missed is always the missing y-axis title.** The validator can see that without a picture, so Task 2 gains a warning for it. Vega-Lite names an axis after its field by default, so the warning is for a title that was removed or left empty.
- **"Remarks" is a keyword count.** Two of Haiku's four say the chart is fine and then add a small point. A remark that the rolling average has no legend is fair. The skill (Task 6) must say when to stop.
- **Pins:** `vl-convert-python` 1.9.0.post1 bundles Vega 6.2.0 and Vega-Lite 6.4.1. The browser uses exactly those, with `vega-interpreter` 2.2.1, in place of 6.4.0, 6.5.0 and 2.3.2.
- **Same picture on both sides:** the layered chart drawn by `vl-convert` and by Chromium has the same layout and text; the widths differ by 2 px in 1,050. Chromium drew it with the expression interpreter under a content policy without `unsafe-eval`.
- **Font:** `vl-convert` needs Public Sans as TTF; without it, it falls back to another font. The npm package has only WOFF and WOFF2. Converted files work once their family name is set to "Public Sans". Task 3 ships them with their licence.
- **Bundle:** Vega, Vega-Lite and the interpreter add 314 kB gzip (905 kB raw), measured with esbuild outside the app. Task 7 measures the real lazy chunk with `nuxt build`.

## Ruling V1-R2: the eval baseline

Task 10 compares with 51 and 52 of 55 by the corrected rules (`docs/results/agent-baseline.md`), not with the H1 scores, which used the old rules.

## Rulings from Task 2: what a custom chart may contain

The first version checked which keys a spec used, but not their values. My probe got 34 of 37 bad specs accepted, and an independent review ran injected code through a date object. The validator was rebuilt over four fix rounds and four reviews.

- **V1-R3: every allowed key has a value checker.** A test sweeps bad values through the rule tables, and removing any refusal from the code fails a test.
- **V1-R4: a smaller surface than the spec allows.** `repeat` is refused, and so are the transforms `pivot`, `flatten`, `impute`, `quantile`, `loess`, `sample` and `stack`. Layers, concat, facets and `run_sql` cover them. **For the owner to confirm.**
- **V1-R5: no pan or zoom bound to scales** in custom charts. Selections by click, hover or brush stay. **For the owner to confirm.**
- **V1-R6: one place per setting.** A view has exactly one of mark, layer, concat or facet, and a channel is set on a parent or on its child, never both. Vega-Lite has its own merge rules, and reading them differently let history be drawn in red.
- **V1-R7: `predicted` in a colour scale** only when the whole chart uses forecast data. Otherwise the colour is set on the forecast layer.
- **V1-R8: numbers a text may state without a trace:** durations up to 366 with a unit, "Top N" up to 50, Q1 to Q4, H1, H2, and years. "80% interval" passes only if a bound forecast has that level.
- **V1-R9: size limits:** 4,000 x 4,000 px, 60 panels, 12 views, 50,000 estimated rows.
- **V1-R10: a second check in Task 3.** The compiled chart, its laid-out size and the renderer's memory limit must all pass before a chart is stored or sent to the browser. A check of the input alone cannot fully mirror Vega-Lite.
- **Question for the owner:** may a filter or formula use whole numbers up to 100, such as "before 12 is AM" or "top 30"? The spec says only traced numbers and five constants, so today the agent does this in SQL.

**Known limits:**

- Text: a year used as an amount ("Total 2099 trips", "€2025"), numbers in words, "N% confidence" in any sentence when that level is bound, and column names such as `rev_2099`.
- A formula can combine the allowed constants with a column into a new number.
- On a time axis shared by layers, a number format on a layer typed as a category can be printed literally (`.1%`).
- A zero line on a time axis stretches it back to 1970.
- Repeated joining of date columns can grow long text. The renderer's memory limit has to stop it.
- A text filter inside a channel that has a time unit is refused, although it would be safe.

## Rulings from Task 3: drawing a custom chart

- **V1-R11: one spec, one set of rows.** The picture the agent sees and the browser are built from the same resolved Vega-Lite spec and rows. Nothing is patched after compiling.
- **V1-R12: the compiled check is an allowlist** of keys, transform types, functions and event members, and it must hold without the first check. After layout, every colour in the picture must come from the theme, and red needs a bound forecast.
- **V1-R13: a picture belongs to its chart.** `ChartStore.save` takes a `RenderedChart` and refuses it when its hash is not the hash of the chart being saved.
- **V1-R14: a chart that draws nothing is an error.** Points without a position, or outside the clipped area, give a warning with the count.
- **V1-R15: dates.** Times go out as local wall-clock text and a time zone in the data is dropped, not converted. Date text inside expressions is refused; the field filter is the way, and a bound without a time means the whole day. UTC scales and units are removed.
- **V1-R16: refused with a hint instead of guessed:** a plain number (a year, for example) used as a date, and a text date that was changed inside the chart and then used as a date.
- **V1-R18: a filter by time unit** takes year, month, yearmonth, quarter, date and day. Other units are refused with a hint to use a date range.
- **V1-R19: ordered colours** are spread by the number of values, and more groups than colours gives a warning.
- **V1-R20: impossible dates are refused when a result is stored.** Infinity and years outside 1 to 9999 (for times with a zone, one day less at each end) give an error that names the column and says to filter or cast, as intervals already do. Showing them produced wrong dates that looked real.
- **V1-R21: a chart that comes back is selected, not added twice.** Ids follow from the content, so drawing the same chart again selects that version. The switch route stores the chart; the browser records the version.
- **V1-R22: a scatter plot can switch only to a table.** Its points would become hundreds of bars.
- **V1-R23: a thread that changes its cutoff keeps one numbering per chart.** The agent is told only about versions of the current cutoff.
- **V1-R24: the note about chart versions is sent only where the user may have changed something**: at a run's start (also one woken by a background result), after a steer, a retry or an answered question, not after every tool result. At the end of every request it would probably defeat the prompt cache of Claude models (reasoned, not measured).
- **V1-R25: a line or area offers bars only up to 200 rows.**
- **V1-R17: joins on a date** use a hidden text copy of the key on both sides.

### Known limits from Task 3

- On a day when the clocks change in the viewer's time zone, two hourly points can share one position in the browser. The cure is to send all times as UTC and rewrite every scale, unit and format.
- A background worker may pass `revises`, but its chart stays a separate chart: versions are recorded only for the main agent.
- A run stopped between the two writes of a new version keeps the version but leaves the older one selected.
- Bars keep the order of the rows, so a ranking stays a ranking. A line over unordered dates that is switched to bars shows them unordered.
- A chat with 5,000 or more version records ignores the newest; the limit is there for junk written by a browser.
- Looks only: weekday names appear twice on a time axis, and box plot whisker ends span the whole band.
- The render worker runs as the same user. Its limits are memory, CPU, time, output size and a clean environment; it is not a sandbox.

## Rulings from Task 6: draw_chart and looking

- **V1-R26: a chart that cannot be drawn is not stored.** The plan's test wanted the chart back when its picture fails; V1-R13 stores a custom chart only with its checked picture, and that wins. The agent gets the reason. Only when a stored picture cannot be read back later does the chart stay, without a look.
- **V1-R27: three draws per chart and question, counted by the distinct charts drawn.** Refused and repeated draws do not count. First there was no rule over different charts; then a live run, refused its fourth draw, drew the same data as a "new" chart, and the answer showed two charts. So a chart over the same results as one at its limit is refused too, and one question can draw at most six charts.
- **V1-R28: at most two charts are drawn at a time in one server process**, because each may use 1 GB.
- **V1-R29: the picture goes to the model once, on the outgoing request only.** It is never in the state, a checkpoint or the run trace.

### Live check of Task 6 (2026-12-27)

`openai:gpt-6-luna`, two threads at once, tracing off, on a copy of the code with the skill's example already corrected. A separate offline check showed that this model's outgoing request carries exactly one picture.

| Turn | Draw calls (refused) | Time | Cost |
|---|---|---|---|
| A1 average fare by hour, 3-hour rolling average, peak marked | 2 (1) | 38 s | $0.0030 |
| A2 bigger peak label, rename the rolling line | 1 | 11 s | $0.0010 |
| B1 the same question as A1 | 1 | 46 s | $0.0036 |
| B2 shade 16 to 19 | 1 | 20 s | $0.0018 |
| B3 undo | 0 | 8 s | $0.0007 |

Both threads found the same peak ($26.02 at hour 5), the changes kept the rest of the chart, and undo chose version 1. The refused call used `axis.tickMinStep`; the shaded band was too faint. Both went into the fix round.

A second run asked for two crowded charts on purpose (25 bars with full labels in 420 px; 168 labelled points). The model looked and drew again: 3 draws, 107 s, $0.0090, and 2 draws, 51 s, $0.0045. The labels got better, not perfect: it cannot make 168 labels fit. The pictures showed two flaws the validator now warns about: layers with different sorts lose all sorting, and two roles with the same colour.

Two more runs, each with the 25-bar chart and "the 12 busiest zones as horizontal bars, largest on top". The first ($0.0095 and $0.0122) showed that the sort warning was wrong in both directions and that the draw limit could be walked around. On the final code ($0.0156 and $0.0037) the 12-zone chart was right after 2 draws in 46 s. In the 25-bar chart the agent got the sort warning, fixed the order, made it worse on the third draw and went back with `select_chart_version`. All live checks together cost about 7 cents.

- **V1-R30: whether a sort order was dropped is read from the compiled chart,** not guessed from the spec (`domain.sort` is `true` on the shared axis). Compared with the drawn order of 75 combinations.
- **V1-R31: every data tool answers a wrong argument with at most three short errors and a hint,** for the chart kind the caller named, and never repeats the input.

### Known limits from Task 6

- A run stopped while a chart is being drawn may leave a stored chart that belongs to no version list. It is never shown.
- LangSmith records what is sent to the model, so with tracing on the picture probably goes there too (not checked).

### Closed in Task 6b (2026-12-27)

- **V1-R32: an empty label is hidden by a condition on the text, never by dropping its row.** Dropping rows made Vega-Lite forget the sort order of the bars and changed counted labels.
- **V1-R33: colours are counted after the chart's own filters,** where the filter can be judged exactly as Vega does; otherwise all values count. The count may be too high, never too low.
- **V1-R34: the engine's session runs in UTC.** Plain timestamps, such as the dataset's own, are not affected.
- After going back to an earlier custom version, the agent sees that version's picture.
- A date copied without a type draws; `tickCount` takes interval names on a time axis; sorting by a count needs no field; `width: "container"` is refused at once.
- An untraced claim value that is a count from the question gets a message that says so. What the check accepts is unchanged.

## Rulings from Task 7: custom charts in the browser

- **V1-R35: the browser trusts no stored chart.** The server validates every spec, and the renderer still draws through Vega's expression interpreter (no `unsafe-eval` needed), with a loader that refuses every request, tooltips as text, and a refusal of any compiled spec that binds an input or names a page element. The review found that such a binding could replace part of the page outside the card.
- **V1-R36: an error after the first draw, such as in a hover handler, becomes the card's error state,** once. A theme change tries again; a second failure does not loop.
- **V1-R37: Vega loads only when a custom chart is on the page.** 841 kB raw, 287 kB gzip in five lazy chunks. A page without one fetches none of them (tested).
- **V1-R38: the agent is warned when a number axis prints the same label twice in a row,** read from the drawn chart, not guessed from the format.
- **V1-R39: `Custom.vue` takes the title (the canvas's accessible name) and emits `error`;** the plan named only `data` and `drawn`. Reduced motion needs no more than CSS, because the allowed specs have no timed changes.

- **V1-R40: a custom chart's canvas switches the page's equal-width digits off.** Vega measures text on a canvas outside the page, so the drawn numbers came out wider than planned (61 px for 52) and ran into the axis title. Found by asking a real question in the dashboard; the made-up fixtures have no long numbers.

### Live check of Task 7 (2026-12-27)

"Draw monthly trips in 2025 as bars with a 3-month rolling average line on top, and mark the peak month" in the dashboard: verified answer, chart drawn in both themes, no console errors, 40 s, $0.004. Two `draw_chart` calls were refused before the third drew.

### Known limits from Task 7

- The largest allowed chart (4,000 x 4,000) at pixel ratio 2 takes about 256 MB for one canvas; freezing it blocked the page for 239 ms. Browsers with a smaller canvas limit were not tested.
- A chart wider than its card scrolls sideways inside the card.

## Rulings from Task 8: tables in the browser

- **V1-R41: a number, a date or a boolean is never cut; only text may end in an ellipsis.** A cut "2,…" is a wrong value to the reader. A column is as wide as its widest value among all loaded rows, may grow when rows arrive, and never shrinks. The width comes from the shape of every value (digits, decimals, sign); picking a few likely candidates missed the widest one in 342 of 4,000 random columns.
- **V1-R42: a number shown rounded (more than 6 decimals) has the value as sent in its title.** The CSV always holds every digit.
- **V1-R43: a table far off screen keeps only its first page and loads back up to the remembered row.** The user's own scroll or sort stops that.
- **V1-R44: the table code is part of the card's chunk** (24 kB gzip, under the 25 kB limit set for it).
- `custom-night.png` was renewed: only its top pixel row differed, a light line caught by the scroll position.

### Live check of Task 8 (2026-12-27)

"Show me a table of daily trips and average total amount for every day since January 2023": 1,369 rows, sorted over both pages, no cut number, no sideways page scroll, CSV in the same order with the same rows, no console errors, $0.005. The answer was marked "not verified" for a true number: see V1-R45.

- **V1-R45: the answer check always knows the lowest and highest value of every column.** It reads at most 2,000 cells of a result, the first and last rows; the card names min and max of all rows, so a true "36.48" from row 751 was called untraced. Those two cells are now among the 2,000. Other cells from the middle of a long result are still not found.

### Known limits from Task 8

- Sixty columns by 50,000 rows: longest frame 27 ms while scrolling; a new page of 1,000 rows costs about 50 ms for the widths (2 to 5 columns: a few ms).
- The fan's pan-and-zoom budget (50 fps) fails while the laptop runs on battery at about 1.4 GHz, equally with and without the tables (three runs each). On mains power all eight speed tests pass, the fan at 60 fps.

## Rulings from Task 9: versions, undo, switch and download

- **V1-R46: the agent is told the selected version for the whole turn.** The spec wants the agent to change the version the user selected. V1-R24's note was sent only with a turn's first model call and was gone when the model drew. The note now stays behind the same message with the same text for all calls of the turn, on the request only, never in the state. It names the version's place ("version 1 of 3 (the user went back to it)"), its id and a custom chart's marks. This replaces the part of V1-R24 that sent no note after tool results; the fixed place should also suit the prompt cache (reasoned, not measured).
- **V1-R47: a chart over the data of a chart the user sees, sent without `revises`, is asked back.** Models leave the field out and the user gets a second chart. Both can be meant, so the repeated call passes. Only charts that stood there at the turn's first model call count. A table of a chart, a chart of a table and a custom chart beside a fan are not asked about. A required field was tried first: one replay repeated the same mistake until it gave up.
- **V1-R48: the newest answer with a chart shows the selected version; earlier answers keep theirs** with a plain tag and the download.
- **V1-R49: writes to one chart's history go out one at a time, in order.** A click overtaken before it was sent is skipped; after a failure the card shows what the Store holds. While the list is unknown (first read, or a failed read) version, undo and type are off and "Try again" is offered, because a switch would start a second history.
- **V1-R50: the PNG is composed from the card**: title, handle, plot, legend, notes, at 2x, in the current theme and zoom, at most 8,000 px a side and 32 million pixels.
- **V1-R51: counts of chart parts in a question are its wording, not results**: "25 bars", "6 panels", "168 labelled points" may be repeated in the answer. "Points" alone stay checked, because "rose 5 points" is a measured change.

### Live check of Task 9 (2026-12-27)

A line chart, revised to bars by the agent, switched to a table, two quick undos, a pick from the menu, a reload: the card and the Store agreed after each step that was compared. The PNG was right and the controls were off during a run. Then "Mark the peak hour with a label" with version 1 selected changed the newest version instead: V1-R46 and V1-R47. The same follow-up replayed with GPT-6 Luna:

| | ends as a new version of the selected chart | keeps the line form |
|---|---|---|
| before | 0 of 4 | 0 of 4 |
| note for the whole turn, ask-back, marks | 14 of 14 | 12 of 14 |
| final wording (after the review) | 8 of 8 | 7 of 8 |

Asked for a separate second chart, it made one in 4 of 4 with the final wording. "Show me the rows" gave a table in 4 of 4, in 3 of them as the chart's next version. These are small samples of one model and one conversation.

### Known limits from Task 9

- Line, area, forecast and scatter charts are enlarged, not redrawn, in the PNG on a screen with a pixel ratio below 2: uPlot offers no supported way to draw at another ratio.
- A server restart in the middle of a turn loses the note until the user writes again.
- Zoomed in, a forecast can leave the plot at the top: the height seems to follow the points in view (from reading the code; sparse data shows it most). Older than V1.
- A heatmap with 24 columns has overlapping labels along the bottom. Older than V1.

## Rulings from Task 10: the chart eval

- **V1-R52: a table made from a chart of the same turn stands beside it.** With `revises` it replaced a chart the user never saw; the eval's a041 lost its forecast that way. A chart from an earlier turn can still become a table.
- **V1-R53: a figure in a shown table counts in the eval**, but only for a key value that names its row, and only on that row. A single figure must be in the text. The strict score doesn't read tables.
- **V1-R54: the eight chart rows check structure, not looks**: marks, encoded columns, panels, number of charts and versions. What they can't see is in `evals/datasets/agent_charts_review.md`; the pictures were looked at by hand.

### Eval (2026-12-28, GPT-6 Luna, dry runs)

| 55 original questions | Correct | Correct by the text alone | Cost per question | Change |
|---|---:|---:|---:|---:|
| before V1 (`3d385d3`), same day | 51 | 51 | $0.00152 | |
| V1, round 1 | 50 | 50 | $0.00159 | +4.6% |
| V1, round 2 (with R52 and R53) | 53 | 51 | $0.00153 | +0.7% |
| V1, round 3 (with the first round of final fixes) | 51 | 49 | $0.00158 | +3.8% |
| V1, round 4 (with both rounds of final fixes) | 51 | 50 | $0.00164 | +7.4% |

Without the questions answered with a custom chart (a008 in rounds 1, 3 and 4, a038 in rounds 3 and 4) the cost is +4.2%, +0.7%, +1.2% and +3.5%, together +2.4%.

These are single rounds, so a difference of one or two rows is noise. No answer of round 2 has a custom chart. Rows that changed against the version before V1:

- a006: the 96 figures now stand in a table (`make_table`), not in the text; R53 counts them there.
- a014 (round 2): the same, passes by R53.
- a041 (round 1): the bug behind R52; 3 of 3 since.
- a019 (round 1): leaves out the labels that are no boroughs; it also failed on 2026-12-25 and 2026-12-26. 2 of 3 on a repeat.
- a044 (round 2): doesn't cite the known gap; 2 of 4 on both versions.
- a047: often leaves out the percentage; 2 of 8 on both versions. a048: says "0" while declining; 3 of 3 on a repeat. a053 passed in both V1 rounds, a008 in the first.

- a031 (round 3): explained its method with "because"; 4 of 4 on a repeat. a038 (round 3): a right forecast drawn as a custom chart, not the fan; 3 of 4 on a repeat.

- Round 4 missed a008, a019, a038, a044, and did not ask on the vague a060 and a061.

**Chart questions: 7 of 8, then 8 of 8 twice** with the final fixes. In the first run v003 fails because the agent drew the two indexed measures and the baseline as a built-in line chart. The picture is right; the row demands a custom chart. The score stays as it is, because the row was fixed before the run. The five custom pictures show what was asked. In v001 the rolling average has no legend: only the title names it.

### Live acceptance (2026-12-28, in the dashboard, GPT-6 Luna)

| Step | Result |
|---|---|
| "plot average fare by hour" | bars, verified |
| "add a rolling average and mark the peak hour" | asked for the window first; then bars, a 3-hour line, the peak marked, as a new version |
| "make the peak label bigger" | a new version, only the label changed |
| undo, clicked | one version back |
| undo, typed right after it | **failed**: picked the version already shown and said "Undone". Fixed (V1-R55), then one step back |
| "show me the rows" | a separate table of 24 rows; the chart stayed |
| CSV and PNG | read from the buttons without saving a file: 24 rows in the sorted order; the whole card at 1440 x 966 |
| the first two steps with data through 2024-06-30 | peak $27.69 at 05:00 (all data: $27.06); both equal a direct query of the raw files |

- **V1-R55: "undo" is one step before the selected version.** The note names that version number, and picking the version already shown says that nothing changed.

## Final review (2026-12-28)

An opus review of the whole branch: nothing critical, no way past the cutoff, 13 unsafe specs refused. Three important findings and five minor ones, fixed in two rounds with one re-review between them. The second round had its own review and live round (round 4 above); that review led to V1-R60.

- **V1-R56: a table never takes the place of a chart made or brought back in the same answer**, also when the same table was a version of that chart before. Two cards of one chart show their own versions, without live controls.
- **V1-R57: forecast values never look measured.** `draw_chart` refuses the colour `measured` on a forecast handle and warns when `predicted` is missing. Every chart or table with a forecast handle, except the fan, says "Forecast values, not measured." or "Includes forecast values, not measured."
- **V1-R58: figures in the titles of tables and built-in charts are checked** like those of custom charts: against the rows, the query's own dates and filter values, and the usual wording (dates, years, "Top 10", "7-day"). Above the custom row limit only the card is read. All 62 titles of the saved runs pass.
- **V1-R59: window work behind a brush is capped** at 150,000 (rows x ops x frame), about 100 ms in Node.
- **V1-R60: a title names only days that have data.** `query_metrics` and `run_sql` store the first and last visible day (`data_range`); dates from the query's range, filters or SQL are moved into it. Before, "January 1 to December 31, 2024" passed with data to January 20. Results saved before this change are not limited. With a cutoff before all data, `run_sql` now always gives a clear error.
- **V1-R61: `draw_chart` tells the agent to show a forecast with `forecast_fan`.** a038 was drawn as a custom chart in 3 of 8 tries before, 0 of 8 after. Repeats of chart questions after the change: v001 3 of 3, v006 2 of 3 (one answer added a table to the two right charts).

Known limits: a title is refused for clock times ("5 pm to 8 pm"), a day range without a year and "80–95%"; figures in words are not checked; forecast values copied through `run_python` count as computed values; a chart over a hand-written `run_sql` query doesn't say so on the card. An invented percentage passes when a number in the query's filter happens to match it; the same evidence also counts for text, rules and filters inside a custom chart. SQL numbers written as `1e5`, `.5` or `100_000` are misread, and nested SQL comments count as SQL.

## Open items

- For the owner's review: undo steps through every version, also the agent's own drafts of one answer. A draft can look the same as the final chart, so an undo seems to do nothing.

- For the owner's review: averages in a table show up to six decimals, a different number in each row (30.58519 above 30.914222).
- From the live check of Task 7, for the owner's review: monthly bars on a time axis come out very thin (a time unit with a band would widen them), and a custom chart has a hover box only when the agent asks for one.
- Five or six ordered values are hard to tell apart as lines. For the owner's review.
