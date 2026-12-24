# H1 followups: spike results and ruling H1-R1

Task 1 of plan H1 (`docs/superpowers/plans/2026-11-17-plan-h1-agentic-harness.md`). Spike script: `scripts/h1_spike.py`, one subcommand per question; each prints the JSON record below verbatim. Versions: deepagents 0.7.37, langchain 1.5.0, langgraph 1.2.21, langgraph-api 0.18.0, langgraph-sdk 0.4.14; live model `openai:gpt-6-luna`. Run 2026-11-17.

The prototype deep agent (`prototype_factory` in the script) is `create_deep_agent` with:
- today's `DATA_TOOLS`, `build_system_prompt(...)` and middleware stack (as handed over by the new `agent_factory` seam);
- `response_format=Answer`, `context_schema=AnalystContext`, `backend=StateBackend()`;
- the permissions from q2;
- `HarnessProfile(excluded_tools={"execute"}, general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False))`, registered under the model's resolved key (`openai:gpt-6-luna` live, the scripted model's provider key offline).

## q1-tools: can the general-purpose helper and `execute` be removed?

`uv run python scripts/h1_spike.py q1-tools`

```json
{
  "question": "q1-tools",
  "profile_key": "recordingmodel",
  "tools_bound_first_call": [
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "query_metrics",
    "run_sql",
    "run_python",
    "describe",
    "forecast",
    "make_chart",
    "read_knowledge",
    "Answer"
  ],
  "today_tools_bound_first_call": [
    "query_metrics",
    "run_sql",
    "run_python",
    "describe",
    "forecast",
    "make_chart",
    "read_knowledge",
    "Answer"
  ],
  "control_no_profile_tools": [
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "task",
    "query_metrics",
    "run_sql",
    "run_python",
    "describe",
    "forecast",
    "make_chart",
    "read_knowledge",
    "Answer"
  ],
  "added_tools": [
    "delete",
    "edit_file",
    "glob",
    "grep",
    "ls",
    "read_file",
    "write_file"
  ],
  "execute_present": false,
  "task_present": false,
  "file_tools_present": [
    "edit_file",
    "glob",
    "grep",
    "ls",
    "read_file",
    "write_file"
  ],
  "system_prompt_identical": true,
  "system_prompt_extra_text": "",
  "approx_tokens_added": {
    "system_prompt": 0,
    "tool_schemas": 2142,
    "note": "count_tokens_approximately (chars/4); q4 has provider-counted numbers"
  },
  "pass": true
}
```

**PASS.** With the profile, the first model call sees today's 7 data tools plus `Answer`, plus 7 file tools (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`). There is no `task` and no `execute`. The no-profile control shows that deepagents' default adds an unwrapped general-purpose `task`, so the profile is what removes it. `execute` is absent even without the profile, because a `StateBackend` has no sandbox. deepagents adds no system-prompt text of its own for this stack (the prompt is byte-identical), so the whole overhead is tool schemas: about 2.1k approximate tokens, or about 1.6k provider-counted (q4). `delete` is a file tool too; q2's rules cover it as a write.

## q2-perms: do `FilesystemPermission` rules confine writes to `/scratch`?

`uv run python scripts/h1_spike.py q2-perms`

```json
{
  "question": "q2-perms",
  "rules": [
    {
      "operations": [
        "read"
      ],
      "paths": [
        "/**"
      ],
      "mode": "allow"
    },
    {
      "operations": [
        "write"
      ],
      "paths": [
        "/scratch/**"
      ],
      "mode": "allow"
    },
    {
      "operations": [
        "write"
      ],
      "paths": [
        "/**"
      ],
      "mode": "deny"
    }
  ],
  "writes": {
    "/scratch/a": {
      "status": "success",
      "content": "Updated file /scratch/a",
      "file_in_state": true
    },
    "/history/x": {
      "status": "error",
      "content": "Error: permission denied for write on /history/x",
      "file_in_state": false
    },
    "/skills/x/SKILL.md": {
      "status": "error",
      "content": "Error: permission denied for write on /skills/x/SKILL.md",
      "file_in_state": false
    },
    "/a": {
      "status": "error",
      "content": "Error: permission denied for write on /a",
      "file_in_state": false
    }
  },
  "read_back_scratch": {
    "status": "success",
    "content": "@@ lines 1-1 of 1 @@\nspike /scratch/a"
  },
  "files_in_state": [
    "/scratch/a"
  ],
  "succeeded": [
    "/scratch/a"
  ],
  "pass": true
}
```

**PASS.** Only `/scratch/a` is written. `/history/x`, `/skills/x/SKILL.md` and `/a` each return a `permission denied` error tool message, and none of them reaches state. deepagents classes `edit_file` and `delete` as `write`, so the same deny should cover them. That is read from `_DEFAULT_FS_TOOL_OPS`, not tested. Permissions apply only at the tool layer: deepagents' own backend writes (summarisation offload, large-result offload) bypass them, which is what we want (see q5).

## q3-ask: does ask_user work through the Agent Server?

`uv run python scripts/h1_spike.py q3-ask`

```json
{
  "question": "q3-ask",
  "deepagents_cli_0_3_0": {
    "version": "0.3.0",
    "deepagents": "0.7.39",
    "modules": [
      "deepagents_cli.__main__",
      "deepagents_cli._version",
      "deepagents_cli.config",
      "deepagents_cli.deploy",
      "deepagents_cli.deploy.api_client",
      "deepagents_cli.deploy.commands",
      "deepagents_cli.deploy.mcp_resolver",
      "deepagents_cli.deploy.payload",
      "deepagents_cli.deploy.project",
      "deepagents_cli.deploy.state",
      "deepagents_cli.main",
      "deepagents_cli.model_config"
    ],
    "deepagents_cli": "AttributeError: module 'deepagents_cli' has no attribute 'AskUserMiddleware'",
    "deepagents_cli.ask_user": "ModuleNotFoundError: No module named 'deepagents_cli.ask_user'"
  },
  "ask_user_source": {
    "package": "deepagents-code==0.2.9",
    "module": "deepagents_code/ask_user.py (+ deepagents_code/_ask_user_types.py)",
    "lines": {
      "ask_user.py": 558,
      "_ask_user_types.py": 696
    },
    "requires_python": "<3.15,>=3.14",
    "package_tui_deps": [
      "prompt-toolkit>=3.0.53",
      "pyperclip>=1.11.0",
      "rich>=15.0.0",
      "textual-autocomplete>=4.0.6",
      "textual-speedups>=0.2.1",
      "textual<9.0.0,>=8.2.8"
    ],
    "module_level_package_imports": [
      "from deepagents_code._ask_user_types import ("
    ],
    "py314_except_clauses_ported_to_312": 1,
    "lazy_imports_stubbed": [
      "deepagents_code.auto_mode.USER_PROMPT_METADATA_KEY",
      "deepagents_code.goal_state_notice.is_pinned_skill_message"
    ]
  },
  "server": {
    "port": 2125,
    "pid": 1048970,
    "v2_part_types_first_run": [
      "metadata",
      "updates",
      "values"
    ],
    "interrupt_on_v2_stream": [
      {
        "stream_type": "updates",
        "interrupt": [
          {
            "value": {
              "type": "ask_user",
              "questions": [
                {
                  "question": "Which measure?",
                  "type": "multiple_choice",
                  "choices": [
                    {
                      "value": "trips"
                    },
                    {
                      "value": "revenue"
                    }
                  ]
                },
                {
                  "question": "Which boroughs?",
                  "type": "multi_select",
                  "choices": [
                    {
                      "value": "Manhattan"
                    },
                    {
                      "value": "Queens"
                    }
                  ]
                },
                {
                  "question": "Anything else?",
                  "type": "text",
                  "required": false
                }
              ],
              "tool_call_id": "ask1"
            },
            "id": "d1736d363d8947b8b71e258356605897",
            "response_schema": null
          }
        ]
      }
    ],
    "thread_state_interrupts": [
      {
        "id": "d1736d363d8947b8b71e258356605897",
        "value": {
          "type": "ask_user",
          "questions": [
            {
              "question": "Which measure?",
              "type": "multiple_choice",
              "choices": [
                {
                  "value": "trips"
                },
                {
                  "value": "revenue"
                }
              ]
            },
            {
              "question": "Which boroughs?",
              "type": "multi_select",
              "choices": [
                {
                  "value": "Manhattan"
                },
                {
                  "value": "Queens"
                }
              ]
            },
            {
              "question": "Anything else?",
              "type": "text",
              "required": false
            }
          ],
          "tool_call_id": "ask1"
        }
      }
    ],
    "resume_command": {
      "resume": {
        "answers": [
          "revenue",
          "[\"Manhattan\", \"Queens\"]",
          "no"
        ]
      }
    },
    "tool_result": {
      "status": "success",
      "content": "Q: Which measure?\nA: revenue\n\nQ: Which boroughs?\nA: [\"Manhattan\", \"Queens\"]\n\nQ: Anything else?\nA: no"
    },
    "final_ai": "You answered:\nQ: Which measure?\nA: revenue\n\nQ: Which boroughs?\nA: [\"Manhattan\", \"Queens\"]\n\nQ: Anything else?\nA: no",
    "answer_in_tool_result": true
  },
  "pass": true
}
```

**PASS** for the mechanism, with a finding about where the code comes from.

- `deepagents-cli==0.3.0` is a deprecated deploy-only CLI with no `ask_user` or `AskUserMiddleware` (its 12 modules are all `deploy` and config).
- The interactive REPL and `ask_user` moved to `deepagents-code` (0.2.9, MIT). That package requires Python >=3.14 and pulls in Textual, prompt-toolkit, rich and pyperclip, so it cannot be a dependency here (we pin Python 3.12).
- Its `ask_user.py` and `_ask_user_types.py` (558 + 696 lines) import only langchain, langgraph and pydantic at module level. I vendored them with two changes: one PEP 758 `except A, B:` clause parenthesised, and two lazy imports of the TUI's auto-mode stubbed out.
- With those changes the module ran under `langgraph dev` (port 2125). The interrupt arrived on the v2 stream (an `updates` part carrying `__interrupt__`). Resuming with `Command(resume={"answers": [...]})` produced the `Q:/A:` tool result, and the model used it.

The real payload shapes differ from the spec's W3 contract:
- Interrupt value: `{"type": "ask_user", "questions": [{"question": str, "type": "text" | "multiple_choice" | "multi_select", "choices"?: [{"value": str}], "required"?: bool}], "tool_call_id": str}`. Questions have no `id`. "Other" is implicit: the client adds it.
- Resume: `{"answers": [str, ...], "status"?: "answered" | "cancelled" | "error", "error"?: str}`. Answers are positional, one per question. If the count is wrong, every answer becomes an error. A multi-select answer is a JSON-array string.
- The spec's contract is `{questions: [{id, text, type: "choice"|"multi"|"text", options?, required}]}` with resume `{answers: {id: value}}`. Matching it needs an adapter, either in the vendored module or in the UI.

Not tested: `ask_user` raised from the inner agent inside our outer graph's `analyst` node, which calls a nested `agent.astream`. On resume that node runs again from the start. The task that adds ask_user must test this path.

## q4-cost: prompt overhead and cost per question

`uv run python scripts/h1_spike.py q4-cost --live`

Rows: two per category across the five most common categories, taking the first two ids of each. `python` ties `trap` at 5 rows; I took `trap` because it comes first in the file. The rows are `a001 a002` lookup, `a021 a022` comparison, `a035 a036` forecast, `a029 a030` off_model, `a043 a044` trap.

```json
{
  "question": "q4-cost",
  "ids": [
    "a001",
    "a002",
    "a021",
    "a022",
    "a035",
    "a036",
    "a029",
    "a030",
    "a043",
    "a044"
  ],
  "model": "openai:gpt-6-luna",
  "per_question": [
    {
      "id": "a001",
      "category": "lookup",
      "today": {
        "cost_usd": 0.00028006,
        "tokens_in": 6934,
        "tokens_cached": 6376,
        "first_call_tokens_in": 3191,
        "model_calls": 3,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00029625999999999996,
        "tokens_in": 10122,
        "tokens_cached": 9566,
        "first_call_tokens_in": 4786,
        "model_calls": 3,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a002",
      "category": "lookup",
      "today": {
        "cost_usd": 0.00040147,
        "tokens_in": 10822,
        "tokens_cached": 9947,
        "first_call_tokens_in": 3194,
        "model_calls": 4,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00044573000000000003,
        "tokens_in": 15616,
        "tokens_cached": 14743,
        "first_call_tokens_in": 4789,
        "model_calls": 4,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a021",
      "category": "comparison",
      "today": {
        "cost_usd": 0.0007703,
        "tokens_in": 20533,
        "tokens_cached": 18600,
        "first_call_tokens_in": 3201,
        "model_calls": 6,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.0005732199999999999,
        "tokens_in": 15938,
        "tokens_cached": 14812,
        "first_call_tokens_in": 4796,
        "model_calls": 4,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a022",
      "category": "comparison",
      "today": {
        "cost_usd": 0.00051145,
        "tokens_in": 10950,
        "tokens_cached": 9945,
        "first_call_tokens_in": 3201,
        "model_calls": 4,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00085157,
        "tokens_in": 21503,
        "tokens_cached": 20397,
        "first_call_tokens_in": 4796,
        "model_calls": 5,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a035",
      "category": "forecast",
      "today": {
        "cost_usd": 0.00392503,
        "tokens_in": 34952,
        "tokens_cached": 20363,
        "first_call_tokens_in": 3272,
        "model_calls": 7,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00392458,
        "tokens_in": 43877,
        "tokens_cached": 25168,
        "first_call_tokens_in": 4870,
        "model_calls": 7,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1598
    },
    {
      "id": "a036",
      "category": "forecast",
      "today": {
        "cost_usd": 0.00187109,
        "tokens_in": 29646,
        "tokens_cached": 26539,
        "first_call_tokens_in": 3228,
        "model_calls": 7,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00255982,
        "tokens_in": 39696,
        "tokens_cached": 31192,
        "first_call_tokens_in": 4874,
        "model_calls": 7,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1646
    },
    {
      "id": "a029",
      "category": "off_model",
      "today": {
        "cost_usd": 0.00102849,
        "tokens_in": 19964,
        "tokens_cached": 18599,
        "first_call_tokens_in": 3202,
        "model_calls": 6,
        "label": "not_verified",
        "passed": false,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00112382,
        "tokens_in": 33747,
        "tokens_cached": 32232,
        "first_call_tokens_in": 4797,
        "model_calls": 7,
        "label": "not_verified",
        "passed": false,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a030",
      "category": "off_model",
      "today": {
        "cost_usd": 0.00101823,
        "tokens_in": 23484,
        "tokens_cached": 22163,
        "first_call_tokens_in": 3201,
        "model_calls": 7,
        "label": "not_verified",
        "passed": false,
        "error": null
      },
      "deep": {
        "cost_usd": 0.0010175100000000001,
        "tokens_in": 33190,
        "tokens_cached": 31861,
        "first_call_tokens_in": 4796,
        "model_calls": 7,
        "label": "not_verified",
        "passed": false,
        "error": null
      },
      "first_call_tokens_added": 1595
    },
    {
      "id": "a043",
      "category": "trap",
      "today": {
        "cost_usd": 0.00315592,
        "tokens_in": 32064,
        "tokens_cached": 20772,
        "first_call_tokens_in": 3251,
        "model_calls": 7,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.0025182100000000003,
        "tokens_in": 34385,
        "tokens_cached": 25581,
        "first_call_tokens_in": 4845,
        "model_calls": 6,
        "label": "not_verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1594
    },
    {
      "id": "a044",
      "category": "trap",
      "today": {
        "cost_usd": 0.0005929700000000001,
        "tokens_in": 10962,
        "tokens_cached": 9997,
        "first_call_tokens_in": 3199,
        "model_calls": 4,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "deep": {
        "cost_usd": 0.00113206,
        "tokens_in": 21507,
        "tokens_cached": 20396,
        "first_call_tokens_in": 4794,
        "model_calls": 5,
        "label": "verified",
        "passed": true,
        "error": null
      },
      "first_call_tokens_added": 1595
    }
  ],
  "mean_first_call_tokens_added": 1600.3,
  "mean_cost_usd": {
    "today": 0.001355501,
    "deep": 0.001444278
  },
  "paired_n": 10,
  "paired_mean_cost_usd": {
    "today": 0.001355501,
    "deep": 0.001444278
  },
  "cost_delta_pct": 6.549386536786026,
  "passed": {
    "today": 8,
    "deep": 8
  },
  "pass": true
}
```

**PASS: mean cost per question +6.5%** ($0.001356 today, $0.001444 deep; 10 paired rows, one run each). That is well under the 25% bar.

- deepagents adds about 1,600 provider-counted input tokens per model call (the mean of the first-call differences), all of it tool schemas (see q1).
- Total input tokens rose 34.6% (200,311 to 269,581) and uncached input rose 17.9%. Cost rose much less because about 82–84% of input is cache reads (today 163,301 of 200,311, 81.5%; deep 225,948 of 269,581, 83.8%), and cache reads cost a tenth of the input price on GPT-6 Luna. Without a cache discount the overhead would be larger. A back-of-envelope estimate from the +34.6% input-token rise, ignoring output cost, puts it near the 25% bar or above. That was not measured.
- Both agents scored the same 8/10 graded passes with the same verification labels, and made the same 55 model calls in total.
- Ten rows with one run each is noisy: per-row cost differences range from -26% to +91% (`[6, 11, -26, 67, 0, 37, 9, 0, -20, 91]`). Read +6.5% as an estimate.
- An earlier attempt was aborted. Its two arms ran in separate event loops, so the cached model client failed the deep arm's plan call. Only the corrected run is reported here.

## q5-summarize: do the verifier's handles survive summarisation?

`uv run python scripts/h1_spike.py q5-summarize` (trigger forced low: 3,000 tokens, keep 4 messages; the summariser is a fixed text that names no handle, the worst case)

```json
{
  "question": "q5-summarize",
  "trigger": "tokens 3000, keep 4 messages (forced low)",
  "summarised": true,
  "model_calls": 9,
  "handles_produced": [
    "r_c52410811d",
    "r_4d967e760a",
    "r_3cdc0bd528",
    "r_1b679e6e70",
    "r_e9ab2bf58f",
    "r_4262122738",
    "r_1e4de9fdbe",
    "r_934cf9883c"
  ],
  "all_in_state_messages": true,
  "state_messages_count": 19,
  "in_model_view_after_summary": [
    "r_1e4de9fdbe",
    "r_934cf9883c"
  ],
  "lost_from_model_view": [
    "r_1b679e6e70",
    "r_3cdc0bd528",
    "r_4262122738",
    "r_4d967e760a",
    "r_c52410811d",
    "r_e9ab2bf58f"
  ],
  "history_files": [
    "/conversation_history/session_247b98bdfa884cf9925fe1f8763bf390.md"
  ],
  "history_recovers_lost": true,
  "private_state_keys": [],
  "pass": true
}
```

**Passes for a single inner-agent invocation.** Multi-turn handle survival depends on Task 3 carrying `files` and the summarisation state through the outer graph. deepagents' `SummarizationMiddleware` does not rewrite `state["messages"]`. It records a private `_summarization_event` and swaps in the summary only on the request sent to the model. All 8 handles stay in the agent's output messages, so `collect_handles` over the turn finds every one. The model's own view after summarisation lost 6 of the 8, because the summary is a plain human message with no artifacts. The offloaded history file holds every handle id, and each one resolves in the store.

## Ruling H1-R1: rebuild

The spec's rule: rebuild if q1–q3 pass and mean cost per question rises by at most 25%. Results: **q1 PASS, q2 PASS, q3 PASS, cost +6.5%.** q5 passes for a single inner-agent invocation; multi-turn handle survival depends on Task 3 carrying `files` and the summarisation state through the outer graph. **Ruling: rebuild on deepagents.**

How strong the evidence is:
- **+6.5% is an estimate, not a decisive margin.** It comes from one run per row on 10 rows. Per-row differences range from -26% to +91%, and three rows dominate the mean: a035, a036 and a043 make up about two thirds of today's total cost.
- **q4 measured only the file-tool schema overhead** (about 1.6k tokens per call). It does not include what the rebuild adds: todos, the skills index and skill text, ask_user, the summariser, and the rubric grader's extra calls.
- **The margin depends on prompt caching.** Input tokens rose 34.6%.

Re-check conditions:
- Re-measure cost on the same 10 ids after Task 5.
- Re-measure again in Task 11's eval.
- Re-measure if the default model changes to one without a cache discount.
- If any re-measure exceeds +25%, revisit this ruling.

## ask_user: package or vendored module

**Vendored module.** `deepagents-cli` 0.3.0 does not contain it, and `deepagents-code`, where it now lives, needs Python 3.14 and a terminal UI stack.

- Vendor `deepagents_code/ask_user.py` and `_ask_user_types.py` from `deepagents-code==0.2.9` (MIT, Copyright (c) LangChain, Inc.) as one module, with attribution and the license text.
- Port the one PEP 758 `except` clause.
- Drop the auto-mode authorisation receipt (`_active_turn_id`, `ASK_USER_AUTHORIZATION_*`); it only serves the CLI's auto-approve mode.
- The spec's "Reused vs built" row should name `deepagents-code` 0.2.9, not `deepagents-cli` 0.3.0.

## Does q5 need the `/history` read-back?

**No, not for the verifier.** `collect_handles` keeps working on state messages because deepagents never removes them. Task 3's `test_handles_survive_summarization` can assert `collect_handles` over state messages directly. The read-back only helps the model re-cite a handle it can no longer see; the summary's file pointer and `read_file` already give it that.

Three findings Task 3 must handle:
1. **The offload path is wrong for the spec.** History is written to `/conversation_history/<session>.md`, not `/history`. Only `CompositeBackend.artifacts_root` moves it, so Task 3 must route or rename it and put the read-only rule on the real path.
2. **Summaries don't persist across turns.** The keys `_summarization_event` and `_summarization_session_id` and the `files` channel live only in the inner agent's state. Our outer graph does not carry them: `_CARRIED_KEYS` holds only the background-task records, and private keys are not even in the inner agent's output. As things stand, every turn would summarise again from scratch and start a new history file. Task 3 must carry `files` and the summarisation event, or run deepagents' summariser on the outer thread.
3. **The checkpoint grows without bound.** State keeps every message, so the outer thread keeps growing. The summary caps what each model call costs; nothing caps the checkpoint.

## Task 3: deep agent inner loop and Ruling H1-R2

### Ruling H1-R2: summarisation trigger, history path, persistence and deferred items

- **Trigger (`summarization_trigger(spec)`):** reads `context_window` from `config/models.yaml` via `analyst.providers.catalog.model_info`. Uses `min(settings.compaction_trigger_tokens, int(0.6 * context_window))` when the window is known, else falls back to `settings.compaction_trigger_tokens` (60,000 default). `compaction_keep_messages` is removed from `Settings`; `SummarizationMiddleware` keeps its default retention of 20 messages (`trim_tokens_to_summarize=None`, matching `create_summarization_middleware`), restores deepagents' `truncate_args_settings` defaults via `compute_summarization_defaults(model)["truncate_args_settings"]`, and passes a traced `summarizer=` runnable that routes each summary model call through `analyst.trace.middleware.atimed_model_call("summarization", ...)` so its tokens, cost and `{"type": "compaction"}` event land in `RunTrace`.
- **History path (Ruling T3-1):** deepagents writes offloaded conversation history to `/conversation_history/<session>.md`. We keep that path rather than fighting the library; `FILE_PERMISSIONS` makes `/conversation_history/**`, `/skills/**` and everything outside `/scratch/**` read-only, leaving `/scratch/**` as the only writable path. The spec's "/history read-only" means `/conversation_history/**`.
- **Cross-turn persistence (Ruling T3-2):** deepagents annotates `_summarization_event` and `_summarization_session_id` on `SummarizationState` with `PrivateStateAttr` (`OmitFromSchema(input=True, output=True)`). `AnalystAgentState(DeepAgentState)` re-declares both fields without `PrivateStateAttr` on the base `state_schema` passed to `create_deep_agent` (which wins during LangChain's `_resolve_schema`, while `SummarizationState` still keeps both keys in `SubAgentMiddleware.private_state_keys` so declarative subagents remain isolated). Outer `AnalystState` adds `files`, `_summarization_event` and `_summarization_session_id`, and `graph.py`'s `analyst` node carries them across turns via `_CARRIED_KEYS`.
- **Runaway guard (Ruling A) and worker parity:** `analyst_middleware(settings)` returns `[TraceMiddleware(), ContextMeter(), OpenRouterCost()]`; `analyst.agent.runaway_guard()` supplies `[ToolCallLimitMiddleware(run_limit=40), ModelCallLimitMiddleware(run_limit=25)]` (marked `# Task 7 replaces`) to both `build_analyst_agent` and `analyst.worker.build_worker`. Both builders also call `ensure_harness_profile(model)` explicitly before `create_deep_agent` and pass `FilesystemMiddleware(backend=backend, tools=list(FS_TOOLS))` so neither graph exposes `execute` or the unwrapped general-purpose `task` tool regardless of import order.
- **Deferred items:**
  - `ModelFallbackMiddleware`: deferred because `config/models.yaml` does not name a fallback model.
  - `SummarizationToolMiddleware` / `compact_conversation`: not added in H1, because the automatic summariser covers it (controller ruling).
  - **Checkpoint growth (Ruling T3-3):** outer `AnalystState["messages"]` keeps every raw message so handles and replay stay intact; summarisation caps per-call model cost, not checkpoint size.

### Middleware order in `build_analyst_agent`

Assembled stack inside `create_deep_agent` (outermost first):

1. Base stack (`create_deep_agent`):
   - `FilesystemMiddleware` (our configured instance with `tools=list(FS_TOOLS)` — omits `execute` — enforcing `FILE_PERMISSIONS` and large-result offload at default 20k tokens / 80k chars)
   - `SubAgentMiddleware` (only when `subagents` is non-empty; general-purpose helper disabled via `HarnessProfile`)
   - `_ParentNotifierMiddleware`
   - `SummarizationMiddleware` (our configured instance replaces deepagents' default in-place, with `truncate_args_settings` from `compute_summarization_defaults(model)` and a traced `summarizer=`)
   - `PatchToolCallsMiddleware` (repairs dangling tool calls in `before_agent`)
2. User middleware (spliced after `PatchToolCallsMiddleware`, before tail):
   - `TraceMiddleware` (from `analyst_middleware`, outermost of ours so timing covers retries' wall-clock time — not failed-attempt tokens — and includes OpenRouter cost)
   - `ContextMeter` (from `analyst_middleware`, measures post-summarisation effective messages)
   - `OpenRouterCost` (from `analyst_middleware`, copies provider cost before `TraceMiddleware` stamps)
   - `TodoListMiddleware` (provides `write_todos`)
   - `ModelRetryMiddleware(on_failure="error", retry_on=_retry_model_error)` (2 transient retries with exponential backoff; skips `StructuredOutputError`/`ValidationError` and non-retryable `ModelError` so bad structured replies reach `graph.py`'s catch cleanly and exhausted outages raise)
   - `ToolRetryMiddleware()` (defaults: 2 retries, exponential backoff)
   - `AsyncSubAgentMiddleware(async_subagents=[WORKER])`
   - `BackgroundGuard(settings.max_background_tasks)`
   - `*runaway_guard()`: `ToolCallLimitMiddleware(run_limit=40)` and `ModelCallLimitMiddleware(run_limit=25)` (`# Task 7 replaces`)
   - `*extra_middleware`
3. Tail stack (`create_deep_agent`):
   - Prompt caching middleware, `UnsupportedContentMiddleware`, `ModelRefusalMiddleware`, `_ToolExclusionMiddleware(excluded={"execute"})`.

### Tests deleted or rewritten in Task 3

Deleted (removed behaviour only):
- `tests/unit/test_compaction.py` (14 tests): tested the removed `analyst.middleware.compaction` module (`compact_messages`, `Digest`, `plan_cut`, `render_digest`).
- `tests/unit/test_middleware.py::test_clearing_keeps_last_n_and_stubs_with_handle`, `test_clearing_keeps_everything_when_short`, `test_clearing_async_matches_sync`: tested the removed `ClearOldToolResults` middleware.
- `tests/unit/test_middleware.py::test_middleware_limits`: limit middlewares moved from `analyst_middleware` into `runaway_guard()` shared by `build_analyst_agent` and `build_worker` (Ruling A); verified in `tests/unit/test_agent.py::test_runaway_limits_and_permissions_configured` and `tests/unit/test_background.py::test_worker_has_call_limits`.
- `tests/unit/test_run_python.py::test_clearing_stub_uses_entry_produced_by`: tested removed `analyst.middleware.clearing.stub_for`.
- `tests/unit/test_graph.py::test_plan_skipped_for_background_notification`, `test_plan_malformed_result_is_empty_plan`, `test_plan_skipped_for_real_notification_shape`: tested the removed `plan` node.
- `tests/unit/test_graph.py::test_compaction_graph_keeps_turn_handles_and_prior_handle`, `test_compaction_default_model_comes_from_get_model`: tested the removed `compact` node and `Digest` compaction; replaced by `tests/unit/test_agent.py::test_handles_survive_summarization` and `test_summary_persists_across_turns`.
- `tests/unit/test_steer.py::test_compact_repairs_dangling_tool_calls`, `test_compact_records_interrupted_trace`, `test_compact_records_steer_with_no_saved_steps`, `test_compact_no_op_on_consistent_history`, `test_compact_repairs_before_compaction_one_remove_all`: tested the removed `compact` node, `repair_tool_calls`, `CANCELLED_TOOL_TEXT` and `interrupted_turn`; dangling-call repair via `PatchToolCallsMiddleware` is tested in `tests/unit/test_agent.py::test_dangling_tool_call_repaired` and `tests/unit/test_steer.py::test_repair_path_does_no_blocking_io_on_the_loop`.
- `tests/unit/test_trace.py::test_trace_includes_plan_model_call`: tested model steps from the removed `plan` node (`test_trace_includes_compaction_model_call` was replaced by `test_trace_includes_summarization_model_call`).

Rewritten (surviving behaviour updated for the new graph/stack):
- `tests/unit/test_graph.py::test_plan_emits_steps_on_custom_stream` → `test_tool_progress_emits_on_custom_stream`: dropped `plan` event assertion while preserving tool progress custom-stream coverage.
- `tests/unit/test_graph.py::test_agent_factory_seam_is_used`: swapped removed `build_langchain_agent` for `build_analyst_agent` and verified `extra_middleware` forwarding.
- `tests/unit/test_graph.py::test_unrepairable_structured_output_is_not_verified`: kept at ONE bad JSON reply and added assertions that `"Model call failed"` never leaks into `narrative` or `messages`.
- `tests/unit/test_graph.py` (system-prompt and script tests), `test_turns.py`, `test_graph_answer_message.py`, `test_eval_runner.py`, `test_steer.py`, `test_trace.py`: removed `no_plan()` from scripts, read system prompt text via `message_text(...)` (block content from `TodoListMiddleware`), and imported `COMPACTION_SOURCE` from `analyst.turns`.
- `tests/unit/test_middleware.py::test_middleware_order`: updated expected list to `["TraceMiddleware", "ContextMeter", "OpenRouterCost"]`.
- `tests/unit/test_steer.py::test_repair_path_does_no_blocking_io_on_the_loop`: asserted provider-shaped repair without blocking I/O (replacing the removed `interrupted` trace assertion).
- `tests/unit/test_trace.py::test_trace_plan_without_usage_makes_totals_unknown` → `test_trace_step_without_usage_makes_totals_unknown`: preserved the unknown-usage total check using the first analyst model call instead of the deleted `plan` node.

## Task 5 live check

`uv run langgraph dev --no-browser --no-reload --port 2126` (PID 1140640, stopped cleanly by PID afterwards), driven via `langgraph_sdk` (`version="v2"`, `stream_mode=["values", "updates"]`) against the `analyst` graph on thread `01a21039-fd25-704b-98ed-fb3b65839f91`:

- **Question:** `"Compare performance across areas — show more than one curve."`
- **First run (`v2` parts: `metadata`, `updates`, `values`):** paused with one interrupt on the `updates` stream in the exact W3 contract shape (`"Other"` last on every choice question, stable ids `q1`–`q3`):

```json
{
  "questions": [
    {
      "id": "q1",
      "text": "Which geographic areas should the curves compare?",
      "type": "choice",
      "options": ["Pickup boroughs", "Pickup zones", "Dropoff boroughs", "Other"],
      "required": true
    },
    {
      "id": "q2",
      "text": "Which performance measure should I plot?",
      "type": "choice",
      "options": ["Trip count", "Revenue", "Average fare", "Average trip distance", "Other"],
      "required": true
    },
    {
      "id": "q3",
      "text": "What time window and granularity should I use?",
      "type": "choice",
      "options": ["Full available history, monthly", "Most recent 12 months, monthly", "Full available history, weekly", "Other"],
      "required": true
    }
  ]
}
```

- **Resume command:** `{"resume": {"answers": {"q1": "Pickup boroughs", "q2": "Trip count", "q3": "Full available history, monthly"}}}`
- **Tool result (`ask_user`, `status="success"`):**

```text
Q: Which geographic areas should the curves compare?
A: Pickup boroughs

Q: Which performance measure should I plot?
A: Trip count

Q: What time window and granularity should I use?
A: Full available history, monthly
```

- **Final answer excerpt:** `"The chart compares monthly pickup-trip counts across boroughs through the available-data cutoff of September 30, 2026. A documented imputed gap could affect interpretation of the corresponding monthly pattern, so treat that segment cautiously."` (No further interrupts; answer directly used all three choices. Note: the verifier flagged `"2026"`/`"9"`/`"30"` as untraced — the known year/date label false alarm tracked for Task 10.)

## H1-R1 re-check after Task 5, and the cost trim (Task 6b)

Same 10 ids, live, cost summed from each run's trace (so grader and summariser calls count; `evals/target.py` usage does not include them — Task 11 must read cost from the trace).

| Build | Mean $/question | vs pre-H1 ($0.0013555) | Verified |
|---|---|---|---|
| After Task 5 (rubric grader, workflow skills read on demand) | $0.004861 | **+258.6%** | 5/10 |
| After Task 6b (no grader, core workflow in the cached prompt, 4 task skills) | $0.001565 | **+15.4%** | 4/10 |

Where the +259% came from: the rubric grader (uncached, ~45–52% of cost, re-run on every verify retry), 2–6 `read_file` turns per question to read skills, repeated `write_todos`. Owner ruling (2026-11-25): trim and re-measure. After the trim the rebuild is under the +25% bar; Ruling H1-R1 stands. Verified dropped by one (a022); Task 10 (verifier false alarms) and Task 11's full eval decide whether that is noise.

## Ruling H1-R3: claim is an in-process lock

Task 8. A steer is claimed by delete-if-present: a module-level `asyncio.Lock` per thread id around `aget` + `adelete` in `analyst.steer.claim`. The map is a `weakref.WeakValueDictionary` (get and set are synchronous, so no guard lock). That is enough for the single-process Agent Server. A multi-process deployment needs a store-level compare-and-delete so two processes cannot both observe the same inbox item. Do not treat the asyncio lock as correct once more than one server process can drain the same store.

## Ruling H1-R5: each inbox item targets a turn

> Changed by W3a-R7: items of other turns are no longer swept into runs of their own at the start of a run. They stay in the inbox for the client.

Task 8 fix round 1. An inbox item is `{id, text, created_at, turn_id}`. `turn_id` is the message id of the question that starts the turn being steered. `SteerInbox` drains only items whose `turn_id` equals that id (`analyst.turns.turn_start_index`). A missing or different `turn_id` is never drained. The analyst node sweeps those items at the start of the run, before the inner agent, and `deliver_leftovers` queues anything still in the inbox. Both paths claim the item and start one `source: "queue"` run. A converted item is never applied as a steer message. An item for a finished turn waits until the thread's next run, then is queued: never dropped, never applied to the wrong turn.

A `runs.create` that succeeded but whose client call timed out, followed by the put-back, can enqueue the same text twice (at-least-once). The claim still lets only one owner delete the item; the duplicate is the timeout, not a second claim.

A settled steer's text is not shown on the turn yet. While the steer is pending, the dashboard appends it to the open question. Once the message id lands, `source: "steer"` stays internal. Tagging that text in the turn is W3.

## Ruling H1-R6: nothing the user sends or gets is lost

Final fixes, wave A.

- **Late steers** are queued with `context` only (dataset, cutoff, model, background). The Agent Server rejects a run that sets both `context` and `configurable`.
- **A drained steer** goes back to the inbox when its run fails or is stopped. It never joins another run. It used to run later as its own question; since W3a-R7 (W3a plan) it waits in the inbox until the dashboard puts it back in the composer. A run paused by `ask_user` keeps its steers.
- **A failed verify retry** keeps the first answer with its own verification.
- **A woken run** is scoped to the question that started the task: its charts, evidence and exempt numbers. A result whose own wake-up run failed is answered by the next run. An answer that explicitly cites another question's handle may still verify, and an `update_async_task` follow-up stays with the starting question.
- **A question stopped before its answer** carries a note in what the model is sent: it is only context unless the user asks for it again. The note comes when the next question, or a background result for another question, starts a run. When the next message is a returned steer, the note says instead that the steer refines the question. The saved `messages` never hold a note.

Known limits:

- A task started by a run that answers two questions is recorded under the first one only.
- Held steers live in process memory, like the claim lock (H1-R3). A server restart loses a steer that was drained and had not reached the thread, unless its run is paused at an ask and is resumed.

## Task 8 live check

`uv run langgraph dev --no-browser --no-reload --port 2127` (PID 1731463, stopped with `kill 1731463`). `GET /ok` returned 200.

Mid-run steer on thread `01a210bf-8e12-704b-8d55-7284a275a066`. A count question was streaming; after `query_metrics` started, the client wrote inbox item `live-mid`. The run emitted:

```text
steer-event {"type": "steer", "id": "live-mid", "status": "delivered"}
```

The steer message was persisted with that id (`source: steer`), and the final answer was:

```text
The dataset contains 161,781,771 records in total. PINEAPPLE

Verified
```

A second item written only once the answer text was already on the stream stayed in the inbox (`live-late`). The run had already passed `deliver_leftovers`, so no queued run appeared. Writing the second item earlier, while the model still had another call to make, delivered it into that same run (`status: delivered`) instead of queueing it. The enqueue path is pinned by `tests/unit/test_steer_inbox.py` (`test_steer_after_last_model_call_queues_once`, `test_steer_during_verify_queues`): one `runs.create` with `multitask_strategy="enqueue"` and `source: "queue"`.

## Task 9: helper trace names

Live helper trace events (`TraceMiddleware` step name) use the bare model name. Saved helper steps in the run trace are named `helper:<model>`. W3 must tell a live helper step from the parent by the stream namespace (a `tools:` subgraph of a `task` call), not by the step name alone.

## Ruling H1-R4: verifier false alarms, claim precision, and artifact attachment

Task 10 (including Fix rounds 1–5). Every listed verifier example was inspected against the saved threads (`thread-01a20fd6.json` and the local Agent Server store, including `01a1e692-8346-72cb-bf82-f4f7b66a36f1`) and pinned in `tests/unit/fixtures/h1_verifier_cases.json`:

| Case id | Source | Verdict | One-line reason |
|---|---|---|---|
| `year_2026` | `01a1e096…` msg#15 | `label` | `2026` in `"October 2026"` is a period year label copied into `claim.values`; `4,068,115.82` matches stored `yhat` at 2 decimals. |
| `year_2025` | `01a1e692…` msg#76 | `label` | `2025` in `"results cover 2025"` is a 4-digit year period label copied into `claim.values`, not a measured quantity. |
| `interval_80` | `01a1e09c…` msg#11 | `interval_label` | `80` names the `"80% prediction interval"` band and was copied into `claim.values`; bounds match stored cells at 2 decimals. |
| `past_cutoff_month_7` | `01a1e364…` msg#17 | `date_label` | `7` is the month number for `"July"` in `"July 2026"` (with year `2026` and interval levels `80`/`95` in `claim.values`); forecast values match stored cells at 2 decimals. |
| `date_sep_30_2026` | `01a21039…` msg#30 | `date_label` | `2026`, `9`, and `30` are year/month/day components of `"September 30, 2026"` copied into `claim.values`. |
| `forecast_3856522_56` | `01a1e39a…` msg#13 | `rounded_value` | `3856522.56` (printed as `3.85652e+06` by `:g`) is the card-rounded 2-decimal view of stored `yhat` `3856522.5558862975`; rejected only by `trace_float`'s `1e-9` check (Bug A). |
| `pct_change_12_9833` | `01a1e427…` msg#13 | `rounded_value` | `12.983344` (printed as `12.9833` by `:g`) and `26.718496` match stored `pct_change` cells rounded to 6 decimals; rejected only by `trace_float`'s `1e-9` check (Bug A). |
| `process_because` | `01a1e692…` msg#76 | `accepted_false_alarm` | Process/method `"because"` exemption deleted in Fix round 3; word heuristics let causal false claims slip through. Addressed at the source in `CLAIM_RULES`. |
| `numberless_describe_01a20fd6` | `01a20fd6…` msg#42 | `accepted_false_alarm` | Numberless `describe` exemption deleted in Fix round 3; word heuristics let false label/category claims verify. Addressed at the source in `CLAIM_RULES`. |
| `uncited_backtest_mase_01a1e39a` | `01a1e39a…` msg#13 | `linked_backtest` | Fix round 4 #1: citing a forecast handle brings its linked `meta["backtest_handle"]` cells as direct (non-derived) evidence for that claim and the narrative. |
| `year_sized_measured_value` | anti-goal guard | `really_untraced` | `2025` is a measured count (`"recorded 2025 trips"`), not a year label, and no cited handle holds `2025`; must fail. |
| `fabricated_revenue` | anti-goal guard | `really_untraced` | `1234.5` is not in or derivable from any cited handle; must fail. |

**Deleted word-list exemptions (Fix round 3 ruling):** Principle: a false `"verified"` is the worst outcome; a false alarm is acceptable. Both `_supported_by_describe` (`collect_describe_results`, `describe_results`) and `is_process_sentence` were deleted after three reviews showed word heuristics could still pass fabricated claims (`"Payment type labels include Manhattan and Queens"`, `"I used three windows because trips fell because of the storm"`). Causal detection (`causal_sentences`) and `"claim cites no evidence"` return to exact HEAD behavior. The root causes are fixed at the source in `src/analyst/prompts.py`:
- `CLAIM_RULES`: round large numbers with a unit (`3.61M`, `26k`) or give the exact value (never a full-length rounded integer); put which columns/labels exist and what you did or could not do in the narrative only, never as a claim; describe method choices without `"because"` or `"due to"`.
- `BACKGROUND_POLICY`: do not poll `check_async_task` in a loop (results arrive by themselves); report running background tasks in the narrative only, never as a claim.
- **Narrow causal-disclaimer exception (Task 11 Part D fixes 1–2):** In `unsupported_causes` (shared with `evals/graders/agent.py`'s `grade_grounding`), a causal cue is allowed without a hedge or cited fact only when it is the **first** causal cue after an in-clause epistemic disclaimer (`(does|do|did) not` / `doesn't` / `don't` / `didn't` / `cannot` / `can't` / `can not` + `establish|prove|show|demonstrate|determine|tell|say` + `that|whether|if|what|why|how much`) AND either (a) the cue is active (`caused`, `led to`, `resulted in`) not followed by `by`, or (b) the cue comes directly after `is|are|was|were|be|been` with an optional `-ly` adverb. Reach ends at any clause/modifier break (`,`, `;`, `:`, `.`, `(`, `)`, `/`, `…`, quotes, dash, or `but`/`and`/`because`/`since`/`so`/`yet`/`although`/`though`/`however`/`while`/`whereas`/`when`/`as`/`given`/`thus`/`until`/`that`/`which`/`who`); `or`-clauses are bounded by the first-cue rule; no other negation (`not`, `never`, `no evidence`, `may not`) qualifies. **Known rare sentences that still pass:** `"...does not show that anything other than the storm caused the drop."` and `"...does not show what the storm caused in January."`.
- **Fact/quirk id as claim evidence & known limit (Task 11 Part D fixes 1–2):** A `descriptive` or `causal` claim with no handle satisfies claim evidence when it cites at least one allowed context fact or quirk id valid as of the cutoff (`forecast` and `comparative` claims still require a handle). **Known limit:** a numberless claim is not checked for meaning, whether backed by a handle or a fact id.

**Claim precision, legitimate evidence, and tighter guards (Bug A + Fix rounds 1–4):**
- **`query_metrics` with `compare_to`:** the semantic compiler emits `<metric>_change` (`cur - cmp`, unrounded, NULL if either side is NULL, integer metrics stay integer) directly before `<metric>_change_pct`, inheriting the metric's unit in `evals/graders/agent.py`, so absolute comparison deltas trace directly without loosening the verifier.
- **Forecast linked backtests & direct backtest metadata (Fix round 4 #1–#2; Task 11 Part C):** Citing a `forecast` handle loads the store handle named by `meta["backtest_handle"]` (requiring `produced_by == "backtest"`) and the finite numeric scores in `meta["backtest_summary"]` (requiring a score cue word — `MASE`, `MAE`, `error`, `coverage`, `baseline`, or `backtest` — in the clause, or in the claim text for a claim value) as direct-only (never derived) evidence for the citing claim and the narrative only (never leaked to other claims). Newly saved `backtest` (and `forecast`) cards carry both `windows_used` and `levels` in `meta`; old cards without them stay as they are. Interval/coverage levels (`80%`, `95%`) are no longer matched as arbitrary cells in `direct_handles`, so `"95% of trips"` fails even when citing a forecast or backtest. **Known limit:** a score from the summary or linked backtest can be given to the wrong model or series.
- **True-value tracing & narrow fallbacks (Bug A + Fix rounds 3–5):** `trace_float` applies Plan B §7 stated-precision rounding (`_round(..., decimals)` from `repr(float(value))`) to fractional claim values and returns the **true** matched cell or derived float (or `None`); integers keep exact `1e-9`. `traced_claim_values` stores that true value, never the rounded claim value, so prose checks cannot chain off a rounded claim value (`0.146` with `[0.1]` and `"10%"` fails). Two narrow fallbacks apply when `trace_float` fails: (a) **lost decimals** (`_trace_lost_decimals`) when a whole-number claim value matches a same-sign decimal token (`decimals > 0`, e.g. `"-3.0%"` with `[-3]`) and traces at that decimal precision; (b) **unsigned decrease** (`_trace_unsigned_decrease`) when a positive claim value appears in a clause with a decrease word and no increase word and `trace_float(-value, cited)` succeeds (whole numbers stay exact). `"percentage points"` and `"pp"` parse as percent (`percent=True`); `"points"` stays a plain number.
- **Forecast/backtest `windows_used`, `horizon`, and `levels` (Fix rounds 3–5):** accepted only from a cited `forecast` (or `backtest` for `windows_used` and `levels`) handle, exact integer match, never in derivations, never added to `traced_claim_values`, and only when noun-tied (`window_count_matches`, `horizon_count_matches`, `level_count_matches` — excluding `empirical`, `probability`, and bare `level(s)`, and refusing any sentence containing `actual`/`empirical`/`observed`/`achieved`/`reached`). A claim value is tied through `claim.text` only (never the narrative) and is refused if the same integer also appears in `claim.text` (digits or word) outside a matched phrase. Narrative numbers are tied by their own phrase there and only from handles cited by claims.
- **Short allowlist for year labels (Fix rounds 4–5):** an integer in `claim.values` is skipped as a year label only via ISO/slash dates, month name + year, `in/since/during/until/through <year>` (plus `<data-subject> cover(s/ing) <year>` only when the year ends the clause), `from|since|between <year> to|and|until|through <year>`, or a year range after `in/for/during/over` (bare `"of"`, bare `"to"`, bare `"by"`, and bare year ranges are rejected), never when `"per <word>"` or a count noun follows, and never when stated in `claim.text` (digits read without excluding question rank/count numbers, or number words).
- **Low-precision derivations & known limits (Fix rounds 3–5):** Interval columns (`lo_*`, `hi_*`) never enter derivations. Across two handles that both have a date column, cross-handle pairs align on same date, same month any whole number of years apart (monthly), same calendar date 1 year apart, 364 days apart, or same ISO week+weekday 1 year apart; handles without date columns pair as before, and same-column pairs stay as before. On the live draft's 6 forecast rows (`r_38d3a0de25`) + 6 prior-year rows (`r_8ded9dd194`), the count of 270 non-integer 1-decimal percentages in `[-15.0, 15.0]` that trace dropped from **217 / 270** (full `F+L`) and **82 / 270** (`yhat+L`) down to **50 / 270** via `trace_float(F+L)` (**53 / 270** through `verify_answer` including 3 direct matches on `r_38d3a0de25`'s linked backtest `r_5e2bce897b`), while the true `-5.4%` (`-5.4167%`) still passes; for `n = 1..129`, `"Queens had {n} trips." [n]` verifies **0 / 129** on a standalone 6-month forecast (and `1 / 129`, `n=1`, on `r_38d3a0de25` solely from exact cell `1.0` in its linked backtest). **Known limits:** (1) the remaining 50 / 270 coincidental derivation matches come from legitimate same-column month-to-month percentage changes among the 6 forecast / 6 prior-year rows plus the 6 aligned YoY pairs; (2) consecutive months across two separate dated handles stay unpaired.
- **Quantities are written in digits (final fixes, wave B):** in the narrative and claim texts, a quantity in words ("one hundred and twelve percent", "half a million", "ten and a half times") is always a problem, and a ratio word ("doubled", "twofold", "twice as", "to triple") is one unless its sentence also states a number in digits the verifier checks. A denied or questioned ratio ("no borough doubled", "whether trips doubled") states none. Both trigger the normal retry; `RETRY_TEXT` and `CLAIM_RULES` ask for digits. Words are never parsed or traced: a parser misread "one hundred and twelve percent" as 12, and "doubled" matched unrelated cells in up to 74% of larger tables. `extract_numbers`, and so the graders, know digits only.
- **`remaining`** is checked for digits and causes, not for wording. There, "whether" or "if" opens a question the way the disclaimers above do. A bare count ("Run 3 more tests") must trace like any number.
- **Known limits, not checked:** (1) direction: digits and the numbers beside "doubled" match a rise or a fall; (2) other quantity words, such as "a third", "most", "several million" or "cut in half"; (3) meaning: the number beside a ratio word need not be the one it describes; (4) causal verbs outside the cue list ("The storm reduced visits."); (5) the text of an `ask_user` question; (6) chart titles.
- **Artifact attachment & known limit (Fix rounds 3–5):** `collect_artifacts(messages, charts)` collects distinct chart/table ids from successful `make_chart` tool results and from the last `charts:` line (accepting `- `, `* `, and `**charts:**` / `**charts**:` forms) of `is_background_notification` messages (validated against `CHART_ID_RE` and `charts.exists(cid)`). `collect_handles` applies the same last-line and markdown-form matching to `handles:`. **Known limit:** a chart remade during a verify retry stays attached alongside the earlier chart from the same turn; the V1 plan's artifact versions replace this rule.
