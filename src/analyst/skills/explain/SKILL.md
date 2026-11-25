---
name: explain
description: Investigate why a metric changed using decomposition and documented context facts or quirks without inventing causes.
---

# Explain

When asked why a metric moved, spiked, dropped, or differed:

1. **Quantify and localize first**: decompose the change by time grain and key dimensions to pinpoint where and when it occurred.
2. **Check documented drivers**: read `read_knowledge("context_facts")` and `read_knowledge("quirks")` for external events or data issues overlapping the period.
3. **Never invent causes**: observational data does not prove causation. Any causal statement must use hedged wording ("coincides with", "may reflect", "consistent with") and cite a context fact id or quirk id in `fact_ids`.
4. **Stop at evidence**: if no documented context fact or quirk covers the change, describe what happened and which segments drove the shift without speculating why.
