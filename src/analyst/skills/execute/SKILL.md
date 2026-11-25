---
name: execute
description: Run data queries efficiently with parallel tool calls, knowledge checks, and helpers for independent sub-questions.
---

# Execute

Gather evidence cleanly and without wasted turns:

1. **Batch independent calls**: send independent lookups in one turn as parallel tool calls; only wait for a result when the next call depends on it.
2. **Inspect before assuming**: use `describe` for metric/dimension names and valid values, and `read_knowledge("quirks")` before trusting an odd period or boundary.
3. **Delegate independent sub-questions**: when a question splits into independent sub-questions, use helpers when available (and background tasks when enabled for long multi-step work or uncached daily/multi-series forecasts).
4. **Workspace discipline**: store intermediate notes under `/scratch/` if needed; `/skills/` and `/conversation_history/` are read-only.
