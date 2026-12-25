# Plan: Verified checks table rows

Status: built 2026-12-25, approved by the owner in chat. Results: `docs/results/agent-baseline.md`. Branch `feat/web`.

## Problem
The verifier checks that each number exists in the cited results, not that it sits beside the right label. A table that gives January the February revenue is labelled "Verified, every number traced".

## Rule
Second version. The first judged too much: the review found seven kinds of correct table it rejected. A correct answer that loses its label is worse than a missed mistake, so the check speaks only on strong evidence.

For every Markdown table in the narrative:

1. **Row label:** the cells that match a date or text key column of a result handle, or a whole-number column of years. The handle's rows with the same keys are the table row's **own rows**. A date label may be a day, a month, a quarter or a year; without a year it matches every year. A label that covers several dates of one year in that result ("Q1 2025" over monthly rows) has no own rows there, because its figure is a total or an average. For the same reason a column is not judged when a label without a date covers several rows, such as a category over monthly rows. Other whole-number columns (hour, rank, id) are never keys.
2. **Column of figures:** the first number of each cell in a table column, the second number of each cell, and so on. So the two ends of an interval are two columns.
3. **Judged** against a handle column only when at least two rows have own rows there, every figure matches some cell of that handle column, and either at least half of the figures match their own row, or the figures are the listed rows' own figures in another order.
4. **Problem:** a figure of a judged column that matches no own row of it.

It stays silent about a column or a figure when:
- the figure matches its own row in any column of any result of the turn;
- another column of the table already gives every listed row its own figure from the same handle column, so this one is a reference ("Previous month", "January level", "Record so far");
- a result in which none of the table's labels can be read has a column that holds all the figures;
- the column is a rank (whole numbers 1 to n, each once);
- a result has more than 2,000 rows, or anything cannot be read.

A problem makes the answer `not_verified` and goes through the existing single verify retry. It names the row, the column and the figure, so the model can correct it.

## Reused vs built
| Need | Choice |
|---|---|
| Reading Markdown tables | `markdown-it-py` 4.3.0, already in `uv.lock`; becomes a direct dependency. No table regex. |
| Number parsing and rounding | `analyst.verify.numbers` (`extract_numbers`, `matches`) |
| Result rows | `ResultStore.load`, as `load_handle_info` does |
| The row rule | ours: `src/analyst/verify/rows.py` |

## Tasks
1. `verify/rows.py` and its call in `verify_answer`, test first.
2. Measure: run the verifier's new check over the saved eval answers. Target: no correct answer loses its label. Then one live eval round.

## Not covered
- Lists and sentences ("January had 88.21M").
- Tables keyed by hour, rank or id.
- A whole column shifted by one period.
- A reference column ("Record so far", "From") with no complete plain column beside it can still be rejected, because it looks the same as a figure copied from the row above.
- Two years swapped in a table with one column per year.
- A swap in a column of derived figures.
