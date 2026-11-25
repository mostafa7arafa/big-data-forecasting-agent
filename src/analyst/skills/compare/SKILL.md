---
name: compare
description: Compare periods, segments, or cohorts fairly with aligned windows, absolute and relative changes, and clean charts.
---

# Compare

When comparing periods, segments, or cohorts:

1. **Align both sides**: match grains, filters, and window lengths so the comparison is apples-to-apples (flag any partial boundary period).
2. **Check quirks**: read `read_knowledge("quirks")` for gaps, reporting shifts, or anomalies affecting either side and note them in the answer.
3. **Report levels and changes**: give both the absolute values and the difference or percentage change, fetching totals and aggregates from tools rather than summing cards by hand.
4. **Chart rules**:
   - Plot **one measure per chart**.
   - Show **at most 5 series** per chart, **chosen by volume**.
   - Leave out **placeholder categories** (such as **unknown** or **not applicable**) unless explicitly asked.
   - **Several measures** means **several charts** — build separate charts rather than mixing measures.
