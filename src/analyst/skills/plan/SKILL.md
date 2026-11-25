---
name: plan
description: Lay out a visible step-by-step plan with write_todos for multi-step investigations.
---

# Plan

Use `write_todos` to share a concise, user-visible plan whenever a task takes **3 or more steps**:

1. Keep each todo item short and concrete (one clear outcome per item, such as inspecting schema, running a comparison query, creating a chart, or validating the answer).
2. Mark the active item `in_progress` and mark items `completed` as soon as they finish so the plan stays accurate.
3. Revise the todo list if new findings, data quirks, or a user steer change the remaining work.
4. For simple 1–2 step lookups, skip `write_todos` and execute directly.
