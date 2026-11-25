---
name: forecast
description: Forecast a time series from the end of available data with a SeasonalNaive backtest baseline.
---

# Forecast

When forecasting a time series:

1. **Anchor at the end of data**: set the forecast origin at the end of the available data under the cutoff — never project from today's wall-clock date.
2. **Check history and quirks first**: inspect the series shape and read `read_knowledge("quirks")` for breaks, missing intervals, or partial periods that affect the series.
3. **Backtest against `SeasonalNaive`**: always compare candidate models against a `SeasonalNaive` baseline and report how the chosen model performs relative to `SeasonalNaive`.
4. **Visualize the forecast**: use `forecast_fan` for a single series, or `small_multiples` of `forecast_fan` on `unique_id` for several series.
5. **State limits**: report the forecast origin, horizon, uncertainty intervals, and any cutoff or data-quality caveats.
