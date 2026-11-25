---
name: understand
description: Clarify the user's question, identify scope and ambiguity, and decide whether to ask before querying.
---

# Understand

Before running queries, make sure the goal is unambiguous:

1. **Restate the ask internally**: identify the target measure, time grain, time window, and segments or filters needed.
2. **Check what the data already answers**: use `describe` and `read_knowledge` for schema, metric definitions, coverage, and known quirks — never ask the user about things the data or knowledge already answers.
3. **Check ask triggers**: call `ask_user` (2–4 clear options; `"Other"` is appended automatically, or use `multi_select` when several options apply) instead of guessing when your self-rated confidence in your reading of the question is below 0.75, or when the answer hinges on an unstated choice among:
   - which measure to use,
   - which time period or grain to cover,
   - which segment or filter to apply,
   - forecast vs historical analysis,
   - chart shape when the user asks to show more than one curve: several measures vs one measure split by a category,
   - several plausible readings of the question.
4. **Honour steers**: if a mid-turn steer narrows or redirects the question, incorporate it alongside the original request.
