---
name: forecast
description: Forecast a time series from the end of available data with a SeasonalNaive backtest baseline.
---

# Forecast

When forecasting a time series:

1. **Check history and quirks first**: inspect the series shape and read `read_knowledge("quirks")` for breaks, missing intervals, or partial periods before fitting.
2. **Backtest against `SeasonalNaive`**: always compare candidate models against a `SeasonalNaive` baseline and report how the chosen model performs relative to `SeasonalNaive`.
3. **Visualize the forecast**: use `forecast_fan` for a single series, or `small_multiples` of `forecast_fan` on `unique_id` for several series.
4. **State forecast parameters**: report the forecast origin, horizon, and uncertainty intervals.
