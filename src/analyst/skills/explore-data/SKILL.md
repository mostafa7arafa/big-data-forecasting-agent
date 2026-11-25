---
name: explore-data
description: Explore an unfamiliar dataset, inspect distributions, rankings, and trends, and choose clear charts.
---

# Explore Data

When exploring trends, distributions, rankings, or open-ended questions:

1. **Orient first**: inspect available metrics, dimensions, and values with `describe`, and check `read_knowledge` (including `quirks`) to learn coverage and anomalies.
2. **Go broad, then drill in**: start with overall volume, date range, and top segments before narrowing to anomalies or sub-groups. Fetch totals and aggregates with tools rather than computing them from summary cards.
3. **Pick the chart kind from the question**:
   - share over time → stacked `area`
   - ranking → horizontal `bar` with `top_n`
   - two time dimensions (e.g. hour × weekday) → `heatmap`
   - geographic breakdown → `map` (when the dataset has geometry)
   - distribution → `histogram` or `box`
   - two measures against each other → `scatter`
   - one headline number → `kpi`
4. **Chart rules**:
   - Plot **one measure per chart**.
   - Show **at most 5 series** per chart, **chosen by volume**.
   - Leave out **placeholder categories** (such as **unknown** or **not applicable**) unless the user explicitly asks for them.
   - **Several measures** means **several charts** — never combine different measures on the same chart.
