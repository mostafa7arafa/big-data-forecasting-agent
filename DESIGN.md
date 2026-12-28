---
name: Analyst — Survey Sheet
description: The analyst dashboard drawn as a USGS survey sheet, where uncertainty is terrain.
colors:
  survey-paper: "#f7f6f1"
  black-ink: "#1d1d1b"
  second-ink: "#55544f"
  contour-brown: "#9a5b2a"
  water-blue: "#2f6fa8"
  water-tint: "#d6e5f1"
  woodland-tint: "#dce8cc"
  survey-red: "#c8322b"
  sheet-rule: "#cfccc2"
  night-ground: "#10151c"
  night-ink: "#ece5d6"
  night-second-ink: "#a9a293"
  night-contour: "#cf9a62"
  night-water: "#6ea6d8"
  night-water-tint: "#1b2b3b"
  night-woodland: "#1d2a22"
  night-red: "#e0574b"
  night-rule: "#2e3540"
  cat-1: "#2f6fa8"
  cat-2: "#663c19"
  cat-3: "#467328"
  cat-4: "#543a78"
  cat-5: "#aa881d"
  cat-6: "#3d929e"
  night-cat-1: "#74a9de"
  night-cat-2: "#90561c"
  night-cat-3: "#8fb96a"
  night-cat-4: "#8a6fb6"
  night-cat-5: "#e6cc80"
  night-cat-6: "#a3d0cf"
  seq-0: "#e7f4db"
  seq-4: "#b59551"
  seq-8: "#713e1e"
  night-seq-0: "#112621"
  night-seq-4: "#767739"
  night-seq-8: "#f7c790"
typography:
  headline:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "22px"
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: "-0.01em"
  narrative:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "15.5px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "tnum"
  figure:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "20px"
    fontWeight: 600
    lineHeight: 1.2
    fontFeature: "tnum"
  body:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "tnum"
  meta:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "tnum"
  mark:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 600
    lineHeight: 1.33
    letterSpacing: "0.06em"
  panel-label:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 600
    lineHeight: 1.45
    letterSpacing: "0.08em"
  chart-tick:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 400
    fontFeature: "tnum"
  index-label:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "10px"
    fontWeight: 600
rounded:
  control: "6px"
  card: "8px"
  input: "10px"
  bubble: "12px"
spacing:
  module: "48px"
  rail: "240px"
  trace: "420px"
  measure: "760px"
  gutter: "36px"
  panel: "20px"
  group: "24px"
components:
  button-primary:
    backgroundColor: "{colors.black-ink}"
    textColor: "{colors.survey-paper}"
    rounded: "{rounded.control}"
    padding: "4px 11px"
  button-secondary:
    textColor: "{colors.black-ink}"
    rounded: "{rounded.control}"
    padding: "4px 11px"
  button-secondary-hover:
    backgroundColor: "{colors.water-tint}"
  button-quiet:
    textColor: "{colors.second-ink}"
    rounded: "{rounded.control}"
    padding: "2px 7px"
  thread-item-active:
    backgroundColor: "{colors.woodland-tint}"
    textColor: "{colors.black-ink}"
    rounded: "{rounded.control}"
    padding: "7px 10px"
  question-bubble:
    backgroundColor: "{colors.water-tint}"
    textColor: "{colors.black-ink}"
    rounded: "{rounded.bubble}"
    padding: "10px 14px"
  composer:
    backgroundColor: "{colors.survey-paper}"
    textColor: "{colors.black-ink}"
    rounded: "{rounded.input}"
    padding: "10px 10px 10px 14px"
  tray-card:
    textColor: "{colors.black-ink}"
    rounded: "{rounded.card}"
    padding: "10px"
---

# Design System: Analyst — Survey Sheet

## Overview

**Creative North Star: "Uncertainty is terrain"**

The dashboard is a USGS quadrangle sheet, not an AI console. Every range the agent reports is drawn the way a map draws elevation: contour hairlines with index labels, a woodland tint between them, a benchmark at the point the forecast leaves measured ground. The run itself reads as a surveyed profile: counters, a context budget, one bar per step with its duration, ticks where events happened. The sheet refuses the category default of a dark neon dashboard with glowing cards.

It is dense and quiet. One typeface, black ink on survey paper, hairline rules instead of boxes, and colour used only where it carries a role. Precision and restraint are the expression; delight lives in the swarm character and in moments such as the reveal. Night is the same sheet read under a red-safe map light: deep blue-black ground, warm paper-white ink, contours lifted to a lit brown, red still reserved for predictions.

**Key Characteristics:**
- Survey paper ground, black ink, hairline rules of one device pixel.
- Colour is a role, never decoration: ink measured, red predicted, water compared, brown ranges.
- Verification states are printed survey marks (the benchmark triangle), never pills.
- Graticule ticks on panel edges; one visible module grid (48px).
- Tabular figures everywhere; unknown is "—" or "cost n/a", never 0.
- Light and night are both first-class; charts redraw on a theme change.

## Colors

A topographic sheet's palette: paper, ink, contour brown, water blue, woodland green, and one survey red that means "the agent predicts this".

### Primary
- **Black Ink** (light `black-ink`, night `night-ink`): history and actuals, body text, the top bar's rule, the primary button. Everything measured is in ink.
- **Survey Red** (light `survey-red`, night `night-red`): the forecast line and the predicted values in the narrative, set in 600 weight. Nothing else.

### Secondary
- **Contour Brown** (light `contour-brown`, night `night-contour`): 80% and 95% range edges as hairlines with "80"/"95" index chips; background-task cards and survey-tick events in the run profile.
- **Water Blue** (light `water-blue`, night `night-water`): comparisons and last year (dashed), tool steps in the run profile, links, the focus ring.

### Tertiary
- **Woodland Tint** (light `woodland-tint`, night `night-woodland`): the band between the 80% contours; the active thread; pressed toggles.
- **Water Tint** (light `water-tint`, night `night-water-tint`): the question bubble, hover on quiet controls, the text selection, the zoom selection.

### Neutral
- **Survey Paper** (light `survey-paper`, night `night-ground`): the page and every panel. There is no second surface colour.
- **Second Ink** (light `second-ink`, night `night-second-ink`): metadata, panel labels, axis ticks, reasoning text, disabled text.
- **Sheet Rule** (light `sheet-rule`, night `night-rule`): gridlines, dividers, disabled borders, the thin scrollbar.

### Chart palettes
- **Categorical** (`cat-1`…`cat-6`, night `night-cat-*`): six colour-blind-checked hues for series without a role. `web/app/lib/palette.ts` is the source; `tokens.css` mirrors it and a unit test fails on drift.
- **Sequential** (`seq-0`…`seq-8`, nine steps; ends and midpoint listed above): hypsometric tints for heatmaps and maps, green lowland to brown highland; at night the ramp runs from a dark ground to a lit summit.

### Named Rules
**The One Red Rule.** Survey red marks what the agent predicts and nothing else: not errors, not alerts, not the caret, not a "stop" button. A reader can trust that anything red is a prediction.

**The Form Before Colour Rule.** Contour brown and survey red are close under deuteranopia (Ruling R-W8), so roles are also separated by form: forecasts are thick solid lines (≥ 2px), ranges are 1-device-pixel hairlines with index labels, comparisons are dashed.

**The Honest Unknown Rule.** An unknown figure is "—" and an unknown cost is "cost n/a". Never 0, never a guess.

## Typography

**Display Font:** Public Sans (self-hosted via `@fontsource/public-sans`, fallback system-ui)
**Body Font:** Public Sans
**Label/Mono Font:** none; SQL in the query details uses the platform monospace for code only.

**Character:** One civic sans, the US government's own, set like a printed map legend: plain, exact, with tabular figures so every column of numbers aligns.

### Hierarchy
- **Headline** (600, 22px, 1.25, -0.01em): the start screen's one question ("Ask a question about the data.").
- **Narrative** (400, 15.5px, 1.5, max 68ch): the answer's prose; predicted values in red at 600.
- **Figure** (600, 20px, 1.2): the backtest scorecard's numbers.
- **Body** (400, 14px, 1.45): the base size; questions, thread titles at 13px.
- **Meta** (400, 12.5–13px): captions, picker values, reasons under the mark, feedback.
- **Mark** (600, 12px, 0.06em, uppercase): verification text beside the triangle; "interrupted".
- **Panel label** (600, 11px, 0.08em, uppercase, second ink): Threads, Run trace, Context budget, Profile of the run, Reasoning, Background, Legend. Separated from body by case, weight and tracking, not by size.
- **Chart tick** (400, 11px) and **index label** (600, 10px): drawn on the canvas from the same tokens.

### Named Rules
**The Tabular Rule.** `font-variant-numeric: tabular-nums` is set on the body; numbers use compact units (3.93M, 12.4K) and axis ticks fall on round values.

## Layout

The first viewport is fixed: a 48px top bar (name, dataset and cutoff, model, theme), a 240px thread rail with the background tray at its foot, the chat in the centre (question right, answer left) with the composer pinned at the bottom, and a 420px trace panel. The 48px module sets the top bar height and the graticule step on the trace panel's edge.

The conversation keeps one measure: answers, questions and the composer all end at 760px, so on wide centre columns the question bubble lines up with the answer it asked for. The chat pads 22px × 36px (16px below 720px); panels pad 16–20px; groups inside the trace sit 24px apart.

Below 1100px the rail and the trace become drawers opened from the top bar ("Threads", "Trace"), one at a time, closed with Escape, focus returned to their button. Below 860px the drawer buttons go icon-only (names kept for assistive tech); below 720px the model picker hides. No page-level horizontal scroll at any width.

## Elevation & Depth

Flat. The sheet has no shadows: depth is a printed map's, made of rules and tints. Panels are separated by 1-device-pixel rules (`--hair`: 1px at 1x, 0.5px at 2x); the top bar sits on an ink rule, everything else on the sheet rule. Drawers below 1100px slide over a scrim and still carry only a rule on their open edge.

### Named Rules
**The Printed Sheet Rule.** If a surface needs to stand out, give it a rule or a tint, never a shadow or a glow.

## Shapes

Small, quiet radii on interactive things only: 6px on buttons, toggles and list items; 8px on the tray's task cards; 10px on the composer; 12px on the question bubble. Figures, panels and the chart frame are square, ruled top (ink) and bottom (sheet rule). Marks are geometric: the benchmark triangle filled, hollow with a dot, or dashed and broken; survey ticks are small open triangles on a hairline.

## Components

### Buttons
- **Shape:** gently rounded (6px), hairline border in ink.
- **Primary:** ink fill, paper text (Send, Stop, Send feedback), 4px × 11px, 12.5px text.
- **Secondary:** transparent with an ink hairline (Steer, Queue); hover fills with water tint.
- **Quiet:** borderless second-ink text (New thread, trace); hover lifts to ink on water tint; the trace button shows an ink border while pressed.
- **Rating (Right / Wrong):** ink text in a sheet-rule hairline; hover ink border on water tint; the chosen one woodland.
- **Disabled:** rule border, second-ink text, no fill.
- **Focus:** a 2px water-blue outline, 2px offset; inset on segmented controls and scroll regions.

### Theme toggle
- A segmented pair (Light / Night) in an ink hairline, 6px radius; the pressed half is ink with paper text.

### Navigation (thread rail)
- Panel label "Threads" with a quiet "New thread" action; each thread a full-width button with a title of up to two lines (full title on hover) and a meta line ("latest data" or "through YYYY-MM-DD" · model). Hover water tint, current thread woodland tint with `aria-current="page"`.

### Inputs / Fields
- **Composer:** a 10px-radius ink hairline box, auto-growing textarea (max 160px), ink caret, focus shown as a water ring on the whole box. While a run streams it offers Steer, Queue and Stop; Enter steers, and a line under the box says so.
- **Pickers:** underlined selects in the top bar (rule underline, ink on hover); the cutoff reads "latest data" or "data through…" plus an ISO-bounded date.

### Formatted text
- Answers and reasoning summaries keep the size, colour and measure of the text around them; formatting adds weight, rules and indents, never a new size step or a fill.
- **Headings:** body size at 600; the first two levels in ink, deeper ones in second ink.
- **Tables:** an ink rule on top and sheet rules under each row; 14px cells, 12.5px second-ink heads at 600, columns aligned as written. A wide table scrolls in its own box, which is a tab stop only while it overflows.
- **Code:** the platform monospace; inline code has no fill, a block sits in a sheet-rule hairline with a 6px radius, as the SQL details do.
- **Quotes:** second ink behind a hairline.
- **Links:** water blue, underlined, http(s) only, opening in a new tab. When the link's text looks like another address, its real host follows in second ink.
- **Red:** predicted values only, at 600, in any of these except code blocks. Bold is weight, never colour.

### Answer card
- **Plan:** a hairline box under the working line, "Plan" with done / total, one row per step: a tick, a water ring or an empty ring, the step in progress at 600. It never scrolls inside; it goes when the answer arrives.
- **Question card:** a hairline box with 600 titles 6px above their options. One choice is a row of ink-hairline buttons, several are checkboxes, free text is an input. One question with one choice sends on the click. Skip is secondary. Once answered it stays, read-only, as question and answer.
- **Partial answer:** "Still to do" behind a contour hairline, then a primary Continue button, on the last answer only and only while nothing runs.
- **Continued answer:** the parts stay in one card under a "continued" rule, each with its own mark, reason, charts and SQL. The trace panel shows the same rule between runs; one unknown run makes the total unknown.
- **Steers and queued questions:** a bubble with a small second-ink tag under it (steer pending, steered, queued); the outline is dashed while it is pending or queued.

### Verification mark (signature)
- The benchmark triangle: filled with a paper dot for Verified, hollow with an ink dot for Verified · off-model, dashed and broken for Not verified (second ink). Uppercase mark text beside it; the reason is its accessible name and is printed beneath.

### Forecast fan (signature)
- History in ink continues into a thick red forecast at an origin marked by a dotted vertical rule, its ISO date, and a benchmark triangle on the x axis. 80% and 95% edges are brown hairlines with "80"/"95" chips (woodland chip inside the band, paper outside); a revealed actual moves a chip to the lower contour rather than hiding it. Last year is water blue and dashed; the seasonal-naive baseline is a toggle. The default window shows up to 24 periods of history plus the horizon; ctrl+wheel and double-click reach the full history. The backtest scorecard (MASE vs the baseline, windows used, coverage of the 80% range) sits directly under it.

### Chart frame
- An ink rule on top, a caption line (title left; model and result handle right, in second ink), an optional controls row directly beneath the caption, the plot, notes and "downsampled from N points", then a sheet rule. Every chart has its own loading skeleton in its own shape, empty, error (server error and hint) and downsampled states.

### Custom charts
- Drawn on canvas with Vega-Lite 6.4.1, Vega 6.2.0 and `vega-interpreter` 2.2.1, loaded lazily via dynamic `import()` only when a custom chart mounts, with a loader that refuses every request and no `unsafe-eval` or DOM bindings.
- Role colours (`measured`, `predicted`, `comparison`, `range`, `cat-1`…`cat-6`, `sequential`) are resolved on the server from `src/analyst/charts/theme.json` into separate light and night views using the Survey Sheet palette (`predicted` is accepted only on forecast handles). The canvas turns page `tabular-nums` off (`font-variant-numeric: normal`) so drawn text matches Vega's canvas measurements.
- Tooltips render as plain text nodes in a Survey Paper box with a 1-device-pixel ink rule, up to 12 rows and 200 characters per value. Charts wider than the card scroll horizontally inside the card; off-screen cards freeze like built-in charts, and theme changes redraw.

### Tables
- Built with `@tanstack/vue-table` (manual server-side sorting) and `@tanstack/vue-virtual` inside a fixed-height scroll region (max 420px, 32px rows) with a sticky header ruled in ink below and 1-device-pixel sheet rules under each row.
- Header clicks cycle ascending, descending and original order on the server over the whole stored result (nulls last, stable order), then cap at 50,000 rows served in pages of 1,000. The footer shows the row count (`first 50,000 of N rows` when capped), status or retryable errors, and a CSV link when card actions are hidden; CSV download carries the active sort and escapes formula prefixes (`=`, `+`, `-`, `@`, tab, CR) on non-numeric strings.
- Numeric columns right-align with tabular figures and display semantic units (governed handles only) in the header; nulls render as `—` (with accessible "no value"); integers above 2^53 arrive as strings and keep every digit with thousands grouping (4-digit year columns in 1900–2100 omit commas); numbers with `|v| >= 1` keep up to 6 fractional digits while values with `|v| < 1` keep up to 6 significant digits from the first non-zero fractional digit, and whenever a number is rounded its `title` holds the exact server value.
- Column widths grow only per chart: numbers, dates and booleans have no upper cap and are never truncated; only text columns cap (`176px`) and end in an ellipsis. Extra pages release when far off screen (> 800px) while sort and scroll position stay in card memory and reload on return.

### Chart card controls
- Placed directly under the caption line inside `ChartFrame`.
- **Newest answer for a lineage (live):** `vN ▾` version menu (listing version number, title and author `agent` or `you`, with the selected version filled in woodland tint), `Undo` (disabled at v1), `Type ▾` (shown only when `payload.switch` is non-empty: Line, Area, Bar, Horizontal bar, Table; line/area offer Bar only up to 200 rows; custom charts and tables offer none), and download (`PNG` for charts, `CSV` link carrying the active sort for tables).
- **Earlier answers (static):** a plain `vN` tag plus `PNG` or `CSV` download, with no mutating controls.
- While a run is active, or while the version list is loading or failed to load, version, undo and type controls are disabled (with an inline error and `Try again` on load failure), while download stays enabled. Menus teleport to `<body>` with viewport clamping, a 6px radius and ink hairline border, and keyboard navigation (Arrow keys, Home/End, Escape, Tab).
- Writes for one lineage serialize in order against the Agent Server Store (`["charts", threadId]`), skipping overtaken selections and reverting with `"Couldn't save this version"` on failure.
- **PNG download:** composes the top ink hairline, title and source handle, plot (custom charts via Vega's `toCanvas`, built-in charts from their canvases, SVGs and annotations, thawing frozen cards first), legend, notes/cutoff and closing sheet rule at 2× in the current theme and zoom, clamped to 8,000 px per side and 32,000,000 pixels total, named from the title.

### Trace panel
- Graticule ticks on its left edge every 48px. Counters with right-aligned tabular values; a context budget bar (ink outline, contour fill, a tick at the compaction trigger, dashed outline when unknown); the run profile, one 8px bar per step (model steps ink, tool steps water, graph nodes second ink, failures as dashed outlines) with right-aligned durations; reasoning summaries in italic second ink under bold titles.

### Background tray
- Running tasks as 8px cards ruled in contour brown: agent, title, a progress hairline with a slow brown sweep (still under reduced motion; no fake percentage), status and elapsed time. Recent tasks as a quiet list; a finished one opens its result turn.

### Swarm character
- A few hundred ink dots. Idle, a loose creature with two eyes; working, the dots take the task's shape (swirl, funnel, rising fan, bars, grid); done, smiling eyes. One static pose per state under reduced motion.

## Do's and Don'ts

### Do:
- **Do** use survey red only for agent-predicted marks and values (`survey-red` / `night-red`).
- **Do** give every token a night value and redraw charts on a theme change.
- **Do** draw ranges as 1-device-pixel contour hairlines with "80" and "95" index labels and a woodland tint between them.
- **Do** mark every forecast's origin with a vertical rule, its date, and a benchmark triangle on the x axis.
- **Do** show unknowns as "—" and unknown cost as "cost n/a".
- **Do** keep answers, questions and the composer on the 760px measure.
- **Do** honour `prefers-reduced-motion`: no easing, a still tray rule, one swarm pose per state.

### Don't:
- **Don't** use pills or badges for verification; use the benchmark triangle.
- **Don't** add shadows, glows, gradients or glass; separate with rules and tints.
- **Don't** colour a caret, an error or a destructive button red.
- **Don't** rely on colour alone to tell a forecast from a range; keep the line weights and labels.
- **Don't** hard-code dataset names, columns or geometry in the app; they come from `/meta` and the payloads.
- **Don't** show a number the server did not send, and label fixture renders "illustrative data".
