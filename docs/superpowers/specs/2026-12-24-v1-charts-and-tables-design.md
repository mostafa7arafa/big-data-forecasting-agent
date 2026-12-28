# V1: charts the agent draws, and tables — design

Status: approved by the owner · 2026-12-24 · branch `feat/web`
Builds on H1 (`2026-11-17-h1-agentic-harness-design.md`) and W3 (`2026-11-17-w3-dashboard-iteration-design.md`). It takes over W3 goal 2 (tables). The rest of W3 stands.
**[owner]** marks a decision the owner made on 2026-12-24. **[call]** marks a design call the owner can overturn.

**Order [call]:** H1 Tasks 10–11 (the H1 eval result is this spec's baseline) → the W3 parts needed to judge the agent (goals 1, 3, 4, 9, 10: formatted answers, tags, Continue, question cards, live plan) → V1 → the owner's review → V2. V1 assumes those are in place. The W3 Artifacts tab (goal 5) comes after V1.

## Intent

The owner wants an agent you steer the way you steer Claude Code, including on visuals: ask for a chart, say "add a rolling average and mark the peak", and watch the same chart improve. Today the agent can only fill in 11 fixed chart types, and tables don't render at all.

Three things should be true after V1:

1. The agent can draw a chart nobody built a template for, look at the result, and fix it before showing it.
2. A chart is something you keep working on: it has versions, undo, a type switch and a download.
3. Data can be read as a real table, with every value taken from the stored result.

Dashboards are equally important to the owner **[owner]**. They are the next spec (V2), because a dashboard is an arrangement of the charts and tables defined here. "What V2 needs" below keeps the door open.

## Goals

1. **`draw_chart` tool.** The agent writes a Vega-Lite spec over named result handles **[owner: Vega-Lite]**. The 11 built-in kinds stay and remain the first choice for common charts and for every forecast fan.
2. **The agent sees its custom charts.** After each `draw_chart` it gets the rendered PNG and may revise, up to 3 draws per chart per turn. Built-in charts are tested templates and get no picture **[call]**.
3. **Versions and undo** **[owner]**. A revision is a new version of the same chart. The card shows `v3`, with earlier versions one click away. The version the user selects is the one the agent edits next.
4. **One-click type switch** **[owner]** on built-in charts, with no model call. Only types that fit the data are offered.
5. **PNG download** **[owner]** on every chart, and CSV download on every table.
6. **Tables** **[owner]**. `make_table(handle, columns?, title)` shows a stored result: sortable, formatted, every value from the store.
7. **One look.** Custom charts use the Survey Sheet theme in light and night, and red still means "predicted" only.

## Non-goals

- Dashboards, pinning and layout (V2).
- Replacing the built-in renderers or their performance budgets.
- Type switch on custom charts: ask the agent instead.
- Charts written as Python or JavaScript code.

## Anti-goals

- A chart whose numbers were typed by the model.
- A chart that can run code, load a URL or inject HTML in the browser.
- A custom chart that uses red for something that isn't a prediction.
- Images piling up in the conversation state or the bill.
- A run that never ends because the agent keeps polishing.

## Approaches

| Approach | Gains | Costs | Verdict |
|---|---|---|---|
| **Vega-Lite spec (JSON)** | Layers, annotations, transforms; data, not code; renders to PNG with no browser; one theme object | Plainer until themed | **Chosen by the owner** |
| ECharts option (JSON) | Most polished defaults, animation | Needs Node plus image conversion for the agent to see it; tooltips can inject HTML | Rejected |
| Plotly code in the sandbox | Most freedom | Heavy browser bundle; needs an image renderer in the sandbox; hard to keep on style | Rejected |
| ApexCharts (the owner's earlier app) | Familiar | Revenue-based licence, awkward in a public repo; no layered grammar | Rejected |

## How it works

### Drawing

```
draw_chart(
  title: str,
  data: {"hourly": "r_5cfa4e305c", "peak": "r_475c32f915"},   # name → handle
  spec: { ...Vega-Lite 6, layers refer to {"data": {"name": "hourly"}} ... },
  revises: "c_69fd94f36f" | null
) → chart id, version, warnings, and the picture
```

- The server puts the rows in. The model never writes data values.
- **Row limit** **[call]**: 5,000 rows per handle. Above that the tool returns an error with a hint to aggregate first or use a built-in kind, which downsamples.
- Chart ids stay `c_…` in the existing `ChartStore`, as a new spec kind `custom`. The existing `/charts` route serves it, so cutoff and dataset scoping apply unchanged.

### What a spec may contain

The validator works from an allowlist **[call]**:

- Allowed: marks except `image` and `geoshape`; `layer`, `facet`, `hconcat`, `vconcat`, `repeat`; encodings, scales, axes, legends; `transform`; selection parameters for hover and zoom.
- Rejected, each with a hint: `data.url`, inline `data.values`, `href`, `url` channels, `config`, `usermeta`, raw colour values, unknown data names, columns not in the handle.
- Colours are role names from `palette.ts` (`measured`, `predicted`, `comparison`, `range`, `cat-1`…`cat-6`, `sequential`). `predicted` is accepted only on a layer whose data is a forecast handle. That is how the red rule is enforced.
- The browser renders with Vega's expression interpreter (no `eval`), a loader that refuses every request, and text-only tooltips.

### Numbers inside a chart

- Rolling averages, sums and similar may be computed by Vega-Lite transforms. They are drawn, not claimed.
- **Must trace** **[call]**: numbers in literal text, in `datum` or `value` on a position or text channel, and in `filter` comparisons. Each must match a cell of a handle bound to this chart, by the verifier's rounding rule, with no derivation. If one doesn't, the tool returns an error naming the number, and the agent puts the value in a handle first.
- **Constants in `calculate`** **[call]**: only 0, 1, 100, 1,000 and 1,000,000 (percentages and units). Expression functions come from an allowlist. `sequence` and other data generators are rejected.
- **Free**: numbers that only affect layout, such as sizes, opacity, bin counts, window frames and scale domains. A bar chart whose axis doesn't start at zero returns a warning.
- **Known limit:** a small number such as 18 can match a cell by coincidence. The check stops invented figures, not every wrong label.
- A number the answer states still needs a handle, as today.

### Looking at the picture

- `vl-convert-python` renders the PNG in a separate process with a 10 s limit **[call]**. The validator has already removed anything that could load from the network, and a test proves no request is made.
- The PNG is stored on disk beside the chart. The conversation state keeps only the chart id.
- Middleware attaches **only the latest** picture to the next model call, at most 1,024 px wide **[call]**.
- The model page says GPT-6 Luna accepts image input. It does not say whether a tool result may carry an image for this model. Task 1 tests this; if it fails, the picture goes in as a user-role message tagged `source: "chart_preview"`, which `analyst.turns` must not treat as a new question.
- `config/models.yaml` gains `vision: true | false | null`. Without vision the tool still works and returns only the validator's warnings.
- After 3 draws the tool says the budget is used, and the agent answers with the best version. Draws count against the normal tool budget.

### Versions

- `make_chart` and `draw_chart` both take `revises`, and a revision may change kind **[call]**. So a built-in bar can become a custom chart with a rolling average. There is no automatic translation: the agent gets the current version's spec and writes the new one over the same handles.
- **Forecast fans are the exception** **[call]**: a custom chart can't revise a fan, because it would lose the reveal, the scorecard and zoom detail. The agent makes a separate chart instead and says so.
- `revises` links a new chart to the one it improves. The first id names the chart; each revision is the next version.
- The history lives in the Agent Server Store under `("charts", thread_id)`: ordered version ids and the selected one. Chart files stay immutable.
- **Undo** selects an earlier version, by a click or by asking: a `select_chart_version(chart, version)` tool covers typed "undo" **[call]**. Typed "make it a bar chart" goes through `make_chart(revises=…)`.
- A new edit starts from the selected version, and later versions are kept.
- At the start of each run the agent is told the selected version of the charts in the thread, so "make the label bigger" edits what the user is looking at.
- An answer shows the last version of each chart made in that turn, not every attempt. `collect_artifacts` (H1 Task 10) gains this rule.

### Type switch

- The card offers line, area, bar (vertical or horizontal) and table, limited to those valid for the chart's handle and columns.
- The server builds and validates the switched spec and records it as a version, so undo works and the agent sees it. No model call.
- Forecast fans, maps, heatmaps, box plots, histograms, KPIs and small multiples offer only "table" **[call]**.

### PNG download

- **Custom charts:** the Vega view exports its own PNG.
- **Built-in charts** **[call]**: the browser composes the picture from the renderer's canvas or SVG plus the title, legend and source handle, at 2×, in the current theme and zoom. No capture library.

### Tables

These W3 decisions carry over: at most 50,000 rows, served in pages of 1,000; units only from the semantic layer; the source handle shown; "first 50,000 of N rows" when capped.

- `make_table` is its own tool, stored as kind `table` in `ChartStore` **[call]**.
- Sorting happens on the server over the **whole** stored result; the 50,000-row cap applies after the sort **[call]**. The CSV follows the sort on screen.
- CSV download gives the same rows and column order as the table, up to the cap. Cells that start with `=`, `+`, `-` or `@` are escaped unless they are numbers.
- The prompt changes: when the user wants to see rows, use a table; don't write one in the narrative. A short markdown table in an answer still renders (W3 goal 1).

### Skill

A new dataset-agnostic skill, `design-chart`: pick the form, prefer a built-in kind, draw, look, and check for overlap, unreadable ticks, too many series and a missing unit. Then fix or stop. It replaces the chart lines in the workflow prompt only where they overlap.

## Reused vs built

Versions are the newest at least two weeks old on 2026-12-24, from the npm and PyPI registries. Chart code already in the repo was read, not assumed. The new packages are not installed yet; the plan's first task confirms them.

| Need | Reused (exact) | Built by us |
|---|---|---|
| Chart grammar | `vega-lite` 6.4.1, `vega` 6.2.0 (lowered by Ruling V1-R1) | allowlist validator, handle binding |
| Safe expressions | `vega-interpreter` 2.2.1 | refusing loader |
| Picture for the agent | `vl-convert-python` 1.9.0.post1 | process wrapper, latest-picture middleware |
| Table logic | `@tanstack/vue-table` 9.3.1 | Survey Sheet table component |
| Long tables | `@tanstack/vue-virtual` 3.13.59 | paging |
| Storage and serving | our `ChartStore`, `ResultStore`, `/charts` route | `custom` and `table` kinds, sort and CSV |
| Version history | Agent Server Store | version records, undo |
| PNG of built-in charts | browser canvas and SVG APIs | the composer |
| Theme | `palette.ts`, `tokens.css` | Vega config generated from them |

The browser and `vl-convert` must render the same Vega-Lite 6 minor version. Task 1 checks which versions `vl-convert` bundles and pins the browser to match.

## Task 1 is a spike

It answers these with evidence before anything else is built:

1. Does GPT-6 Luna accept an image in a tool result, and does it notice a planted flaw (overlapping labels, a missing axis title) in at least 4 of 5 test charts?
2. Do `vl-convert` and the browser draw the same spec the same way?
3. What does one look cost in tokens and seconds?
4. How much does the browser bundle grow? Vega must load only when a custom chart is on screen.

**Decision rule:** if the model misses the flaws, `draw_chart` still ships, but the looking step is off for that model and the owner is told. This also informs the stronger-model comparison.

## Tests

- **Validator:** every rejected item above, including a URL hidden in a nested layer; `predicted` on a non-forecast handle; an untraced literal; a disallowed constant in `calculate`; a value that does trace.
- **Security:** no network request and no `eval` when rendering hostile specs, on the server and in the browser; HTML in data shows as text.
- **Cutoff:** a chart or table made under a cutoff can't show later rows, including through sort, paging and CSV.
- **Looking:** only the latest picture reaches the model; no image bytes in saved state; the 3-draw limit holds.
- **Versions:** revise, undo (clicked and typed), revise again; a built-in revised into a custom chart; a fan refuses it; the agent edits the selected version; an answer shows one version per chart.
- **Switch, PNG and CSV:** valid types only; the PNG matches what is on screen.
- **Visual goldens:** three custom charts and a table, in light and night. Existing goldens and performance budgets don't change.
- **Eval:** 8 chart questions with deterministic checks (right handles, required layers, valid spec, one final version), and a cost report per question.

## Acceptance

- In the dashboard, this conversation works end to end: "plot average fare by hour" → "add a rolling average and mark the peak hour" → "make the peak label bigger" → undo → "show me the rows" → download both.
- The original 55-question eval does not drop below its H1 result.
- Questions that need no custom chart cost no more than 5% extra.

## What V2 (dashboards) needs from this

- Every chart and table is addressable by dataset, segment and id, without its thread.
- Each keeps its handles' query recipe, so a dashboard can refresh it later.
- Cards render outside the chat, at any size.

## Left to the builder

Skill wording, card layout and icons within `DESIGN.md`, the validator's internal structure, how the Vega theme is generated, the process wrapper, and exact error texts.
