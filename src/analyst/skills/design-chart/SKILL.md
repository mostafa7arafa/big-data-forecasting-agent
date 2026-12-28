---
name: design-chart
description: Draw a custom or revised chart, look at the picture, and fix or stop.
---

# Design a chart

Use `draw_chart` only when no built-in kind fits or the user asks to change a chart.

1. **Prefer a built-in kind.** Check the `make_chart` kinds first: tested, fast, switchable. Use `draw_chart` for layers, annotations, rolling averages, marked values or revised charts.
2. **Labels and marked values in handle columns.** Never type data values into the spec. Put labels, peaks or reference numbers in a handle (e.g. one-row `peak`) and bind columns by name; save derived columns in `run_sql` first. Keep specs small: allowed keys only, under 3,600 compact JSON characters.
   - Never put `axis: null` in a layer: it removes the shared axis.
   - Name lines with a colour encoding by `datum`, fixed domain, role range and a legend on top.
   - Set width and height (`640` by `320`).
   - For a shaded band use a `rect` with role `range`, leave the opacity out, put it first in `layer`, and take its limits from a one-row handle.
   - Layers sharing a discrete x or y need the same column name and the same sort list in every layer, or omit x/y from the label layer. In a sort list, the first entry is on top (y) or left (x).
3. **Draw.** Call `draw_chart(title, data, spec, revises)`. `data` maps 1-6 names to handle ids; refer to handles as `{"data":{"name":"daily"}}`. The server inserts rows, validates, renders and returns id and warnings.
4. **Look.** A vision model gets the picture in the tool result after a draw. Check overlap, cut-off or missing text, wrong tick format, too many series, missing units/axis titles; read warnings.
5. **Revise or stop.** Fix what you saw and draw again with `revises` set to the current chart id (at most 3 draws per chart per turn). If the new picture is clean, stop: a picture without a flaw is finished; small taste points are no reason to redraw. At the draw limit, answer with the best version.

## Refused most

- **Colours are role names**, not raw colours: `measured`, `predicted`, `comparison`, `range`, `cat-1` to `cat-6`. `sequential` only in a colour scale `range`, never a mark or value colour. `predicted` only for forecast handles.
- **Heatmap:** put a quantitative field on `color` and set no scale.
- **No numbers typed into text or filters.** Literal text, `datum`/`value` and filter comparisons must match a cell in a bound handle; else add it to a handle.
- **No data in the spec.** No `data.url`, `data.values`, `href`/URL channels, `config`, `usermeta`, `image`, `geoshape`, `sequence`, raw expressions or unknown keys.
- **One place per channel:** a channel set on a parent view is not set again on a layer.
- **Date filters by range:** use a date range with ISO dates on the date column; both dates must lie within the data's first and last date. Never a date string in an expression or a number in a filter without a bound handle cell.
- **No `repeat`:** use `layer`, `concat` or `facet` instead.

## Example

Layered line, rolling average, marked maximum; `peak` has one row.

```json
{
 "title": "Daily average with rolling average and peak",
 "data": {"daily": "r_daily_handle", "peak": "r_peak_handle"},
 "spec": {"width": 640, "height": 320, "data": {"name": "daily"},
  "layer": [
   {"mark": {"type": "line"}, "encoding": {"x": {"field": "day", "type": "temporal", "title": "Day"}, "y": {"field": "avg_value", "type": "quantitative", "title": "Average value", "scale": {"zero": false}}, "color": {"datum": "Daily", "type": "nominal", "scale": {"domain": ["Daily", "7-day average"], "range": ["measured", "comparison"]}, "legend": {"title": "Series", "orient": "top"}}}},
   {"transform": [{"window": [{"op": "mean", "field": "avg_value", "as": "rolling"}], "frame": [-6, 0], "sort": [{"field": "day", "order": "ascending"}]}], "mark": {"type": "line"}, "encoding": {"x": {"field": "day", "type": "temporal", "title": "Day"}, "y": {"field": "rolling", "type": "quantitative", "title": "Average value", "scale": {"zero": false}}, "color": {"datum": "7-day average", "type": "nominal", "scale": {"domain": ["Daily", "7-day average"], "range": ["measured", "comparison"]}, "legend": {"title": "Series", "orient": "top"}}}},
   {"data": {"name": "peak"}, "mark": {"type": "point", "filled": true, "color": "comparison", "size": 90}, "encoding": {"x": {"field": "peak_day", "type": "temporal", "title": "Day"}, "y": {"field": "peak_value", "type": "quantitative", "title": "Average value", "scale": {"zero": false}}}},
   {"data": {"name": "peak"}, "mark": {"type": "text", "color": "comparison", "dy": -10}, "encoding": {"x": {"field": "peak_day", "type": "temporal", "title": "Day"}, "y": {"field": "peak_value", "type": "quantitative", "title": "Average value", "scale": {"zero": false}}, "text": {"field": "peak_label"}}}
  ]
 }
}
```
