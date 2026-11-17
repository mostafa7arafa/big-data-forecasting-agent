"""H1 spike: does deepagents 0.7.37 fit the analyst? One subcommand per question.

Each subcommand prints one JSON record (the evidence pasted verbatim into
``docs/superpowers/plans/2026-11-17-h1-followups.md``):

- ``q1-tools``      tools bound on the first model call of the prototype deep agent
- ``q2-perms``      ``FilesystemPermission`` rules: which writes succeed
- ``q3-ask``        ask_user: where it lives, imports, interrupt/resume through ``langgraph dev``
- ``q4-cost --live`` 10 eval rows through today's agent and the prototype (costs money)
- ``q5-summarize``  handles after deepagents summarisation; ``/conversation_history`` read-back

Only q4 calls a real model; q1, q2 and q5 use a scripted model, q3 a fake one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from deepagents import (
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents._models import get_model_identifier, get_model_provider
from deepagents.backends import StateBackend
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from analyst.context import AnalystContext
from analyst.data.registry import get_service
from analyst.prompts import build_system_prompt
from analyst.state import Answer
from analyst.tools import DATA_TOOLS

DATASET = "nyc_taxi"
#: writable scratch, everything else read-only (first match wins).
PERMISSIONS = [
    FilesystemPermission(operations=["read"], paths=["/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/scratch/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]
PROFILE = HarnessProfile(
    excluded_tools=frozenset({"execute"}),
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
)
#: two per category across the five most common categories of the eval set
#: (lookup 20, comparison 8, forecast 8, off_model 6, trap 5; python also has 5,
#: trap is first in file order). The first two ids of each category.
Q4_IDS = ["a001", "a002", "a021", "a022", "a035", "a036", "a029", "a030", "a043", "a044"]
SCRATCH = Path(
    os.environ.get(
        "H1_SPIKE_SCRATCH",
        "/tmp/claude-1000/-home-arafa-Projects-Big-data-agent/"
        "365a3941-5ab6-4593-be1e-c8acbe844522/scratchpad",
    )
)
_HANDLE_ID = re.compile(r"r_[0-9a-f]{10}")
#: PEP 758 (Python 3.14) unparenthesised ``except A, B:``; 3.12 needs parentheses.
_PEP758_EXCEPT = re.compile(r"^(\s*except )([\w.]+(?:, [\w.]+)+)(( as \w+)?:)", re.MULTILINE)


# --- shared pieces -----------------------------------------------------------------


def profile_key(model: BaseChatModel) -> str:
    """The harness-profile key deepagents resolves for ``model``."""
    provider = get_model_provider(model)
    identifier = get_model_identifier(model)
    return f"{provider}:{identifier}" if provider and identifier else str(provider)


def register_profile(model: BaseChatModel) -> str:
    key = profile_key(model)
    register_harness_profile(key, PROFILE)
    return key


def prototype_factory(model: BaseChatModel, ctx: AnalystContext, middleware: list):
    """The prototype deep agent: today's tools, prompt, middleware and Answer format."""
    register_profile(model)
    memory = get_service(ctx.dataset, ctx.cutoff).memory
    return create_deep_agent(
        model=model,
        tools=DATA_TOOLS,
        system_prompt=build_system_prompt(
            memory, dataset=ctx.dataset, cutoff=ctx.cutoff, background=ctx.background
        ),
        middleware=middleware,
        permissions=PERMISSIONS,
        backend=StateBackend(),
        response_format=Answer,
        context_schema=AnalystContext,
        name="analyst_agent",
    )


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        return tool.get("name") or tool.get("function", {}).get("name", "?")
    return getattr(tool, "name", "?")


class RecordingModel(BaseChatModel):
    """A scripted chat model that records the tools bound and the messages sent."""

    script: list[Any]
    bound: list[list[str]] = Field(default_factory=list)
    schemas: list[list[dict]] = Field(default_factory=list)
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound.append([_tool_name(t) for t in tools])
        self.schemas.append([convert_to_openai_tool(t) for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if not self.script:
            raise AssertionError("scripted model ran out of steps")
        step = self.script.pop(0)
        message = step(messages) if callable(step) else step
        return ChatResult(generations=[ChatGeneration(message=message)])


def _call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _answer(text: str = "Done.", claims: list | None = None, call_id: str = "ans") -> AIMessage:
    return AIMessage(
        "", tool_calls=[_call("Answer", {"narrative": text, "claims": claims or []}, call_id)]
    )


def _ctx() -> AnalystContext:
    return AnalystContext(dataset=DATASET, background=False)


def _today_middleware() -> list:
    """The analyst stack today's ``build_graph`` hands its agent (no background worker)."""
    from analyst.config import get_settings
    from analyst.middleware import analyst_middleware

    return list(analyst_middleware(get_settings()))


def _system_text(messages: list[BaseMessage]) -> str:
    first = messages[0] if messages else None
    if not isinstance(first, SystemMessage):
        return ""
    if isinstance(first.content, str):
        return first.content
    return "".join(
        b if isinstance(b, str) else str(b.get("text", "")) for b in first.content
    )


def emit(record: dict) -> None:
    print(json.dumps(record, indent=2, default=str))


# --- q1: which tools does the model see -------------------------------------------


def _first_call(factory) -> RecordingModel:
    model = RecordingModel(script=[_answer()])
    agent = factory(model, _ctx(), _today_middleware())
    agent.invoke({"messages": [HumanMessage("hi")]}, context=_ctx())
    return model


def _today_factory(model, ctx, middleware):
    from analyst.graph import build_langchain_agent

    return build_langchain_agent(model, ctx, middleware)


class UnprofiledModel(RecordingModel):
    """Same model under another provider key: no harness profile registered for it."""


def _control_tools() -> list[str]:
    """Tools bound with deepagents defaults (no profile): what the profile removes."""
    model = UnprofiledModel(script=[_answer()])
    agent = create_deep_agent(
        model=model, tools=DATA_TOOLS, backend=StateBackend(),
        response_format=Answer, context_schema=AnalystContext,
    )
    agent.invoke({"messages": [HumanMessage("hi")]}, context=_ctx())
    return model.bound[0]


def q1_tools() -> dict:
    control = _control_tools()
    deep = _first_call(prototype_factory)
    today = _first_call(_today_factory)
    tools = deep.bound[0]
    fs = {"ls", "read_file", "write_file", "edit_file", "glob", "grep"}
    deep_sys, today_sys = _system_text(deep.seen[0]), _system_text(today.seen[0])
    deep_tools = count_tokens_approximately([HumanMessage(json.dumps(deep.schemas[0]))])
    today_tools = count_tokens_approximately([HumanMessage(json.dumps(today.schemas[0]))])
    sys_extra = count_tokens_approximately([HumanMessage(deep_sys)]) - count_tokens_approximately(
        [HumanMessage(today_sys)]
    )
    passed = "execute" not in tools and "task" not in tools and fs <= set(tools)
    return {
        "question": "q1-tools",
        "profile_key": profile_key(deep),
        "tools_bound_first_call": tools,
        "today_tools_bound_first_call": today.bound[0],
        "control_no_profile_tools": control,
        "added_tools": sorted(set(tools) - set(today.bound[0])),
        "execute_present": "execute" in tools,
        "task_present": "task" in tools,
        "file_tools_present": sorted(fs & set(tools)),
        "system_prompt_identical": deep_sys == today_sys,
        "system_prompt_extra_text": deep_sys[len(today_sys) :] if deep_sys.startswith(today_sys) else None,
        "approx_tokens_added": {
            "system_prompt": sys_extra,
            "tool_schemas": deep_tools - today_tools,
            "note": "count_tokens_approximately (chars/4); q4 has provider-counted numbers",
        },
        "pass": passed,
    }


# --- q2: file permissions ------------------------------------------------------------

Q2_PATHS = ["/scratch/a", "/history/x", "/skills/x/SKILL.md", "/a"]


def q2_perms() -> dict:
    calls = [
        _call("write_file", {"file_path": p, "content": f"spike {p}"}, f"w{i}")
        for i, p in enumerate(Q2_PATHS)
    ]
    reads = [_call("read_file", {"file_path": "/scratch/a"}, "r0")]
    model = RecordingModel(
        script=[AIMessage("", tool_calls=calls), AIMessage("", tool_calls=reads), _answer()]
    )
    agent = prototype_factory(model, _ctx(), _today_middleware())
    out = agent.invoke({"messages": [HumanMessage("write files")]}, context=_ctx())
    results = {
        m.tool_call_id: {"status": m.status, "content": str(m.content)[:200]}
        for m in out["messages"]
        if isinstance(m, ToolMessage)
    }
    files = sorted((out.get("files") or {}).keys())
    writes = {
        p: {**results.get(f"w{i}", {}), "file_in_state": p in files}
        for i, p in enumerate(Q2_PATHS)
    }
    succeeded = sorted(p for p, r in writes.items() if r["file_in_state"])
    return {
        "question": "q2-perms",
        "rules": [
            {"operations": r.operations, "paths": r.paths, "mode": r.mode} for r in PERMISSIONS
        ],
        "writes": writes,
        "read_back_scratch": results.get("r0"),
        "files_in_state": files,
        "succeeded": succeeded,
        "pass": succeeded == ["/scratch/a"],
    }


# --- q3: ask_user through the Agent Server -----------------------------------------

Q3_PORT = 2125
CODE_WHEEL = (
    "https://files.pythonhosted.org/packages/3d/bd/ae8b9065b6cced7c606dd46dc07e02aae1f6fa6b0b"
    "4788e646a2ae90b052/deepagents_code-0.2.9-py3-none-any.whl"
)

Q3_GRAPH = '''"""One-tool graph for the H1 spike: a fake model that asks, then echoes the answer."""
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from vendored_ask_user.ask_user import AskUserMiddleware

QUESTIONS = [
    {"question": "Which measure?", "type": "multiple_choice",
     "choices": [{"value": "trips"}, {"value": "revenue"}]},
    {"question": "Which boroughs?", "type": "multi_select",
     "choices": [{"value": "Manhattan"}, {"value": "Queens"}]},
    {"question": "Anything else?", "type": "text", "required": False},
]


class AskThenEcho(BaseChatModel):
    @property
    def _llm_type(self):
        return "ask-then-echo"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, ToolMessage) and last.name == "ask_user":
            msg = AIMessage("You answered:\\n" + str(last.content))
        else:
            msg = AIMessage("", tool_calls=[{"name": "ask_user", "id": "ask1",
                                              "args": {"questions": QUESTIONS},
                                              "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


graph = create_agent(AskThenEcho(), tools=[], middleware=[AskUserMiddleware()])
'''


def _venv_import_check(scratch: Path) -> dict:
    """``deepagents-cli==0.3.0`` in a throwaway venv: does ask_user import from it?"""
    venv = scratch / "cli-venv"
    if not (venv / "bin/python").exists():
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True, cwd=scratch)
    env = {**os.environ, "VIRTUAL_ENV": str(venv)}
    subprocess.run(
        ["uv", "pip", "install", "-q", "deepagents-cli==0.3.0"], check=True, env=env, cwd=scratch
    )
    probe = (
        "import importlib, importlib.metadata as m, pkgutil, json, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "import deepagents_cli\n"
        "mods = sorted(n for _, n, _ in pkgutil.walk_packages(deepagents_cli.__path__, 'deepagents_cli.'))\n"
        "out = {'version': m.version('deepagents-cli'), 'deepagents': m.version('deepagents'), 'modules': mods}\n"
        "for target in ('deepagents_cli', 'deepagents_cli.ask_user'):\n"
        "    try:\n"
        "        getattr(importlib.import_module(target), 'AskUserMiddleware')\n"
        "        out[target] = 'ok'\n"
        "    except Exception as e:\n"
        "        out[target] = f'{type(e).__name__}: {e}'\n"
        "print(json.dumps(out))\n"
    )
    done = subprocess.run(
        [str(venv / "bin/python"), "-I", "-c", probe],
        capture_output=True, text=True, check=True, cwd=scratch,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def _vendor_ask_user(scratch: Path) -> dict:
    """The ask_user module from the ``deepagents-code`` 0.2.9 wheel, vendored as a package.

    The wheel is unpacked into its own directory and never imported from there.
    Only two lazy imports inside ``_active_turn_id`` (the TUI's auto-mode receipt)
    are pointed at stubs; the rest is upstream code with the package renamed.
    """
    dl = scratch / "dl-code"
    dl.mkdir(exist_ok=True)
    wheel = dl / CODE_WHEEL.rsplit("/", 1)[1]
    if not wheel.exists():
        urllib.request.urlretrieve(CODE_WHEEL, wheel)
    with zipfile.ZipFile(wheel) as zf:
        meta = zf.read("deepagents_code-0.2.9.dist-info/METADATA").decode()
        src = {n: zf.read(f"deepagents_code/{n}").decode() for n in ("ask_user.py", "_ask_user_types.py")}
        license_text = zf.read("deepagents_code-0.2.9.dist-info/licenses/LICENSE").decode()
    pkg = scratch / "q3" / "vendored_ask_user"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text('"""ask_user vendored from deepagents-code 0.2.9 (MIT)."""\n')
    ported = 0
    for name, text in src.items():
        text, n = _PEP758_EXCEPT.subn(r"\1(\2)\3", text)
        ported += n
        (pkg / name).write_text(text.replace("deepagents_code.", "vendored_ask_user."))
    (pkg / "auto_mode.py").write_text('USER_PROMPT_METADATA_KEY = "deepagents_code_user_prompt"\n')
    (pkg / "goal_state_notice.py").write_text(
        "def is_pinned_skill_message(message):\n    return False\n"
    )
    (pkg / "LICENSE").write_text(license_text)
    requires_python = next(
        (line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("Requires-Python")),
        None,
    )
    tui = sorted(
        {
            line.split(":", 1)[1].strip().split(";")[0]
            for line in meta.splitlines()
            if line.startswith("Requires-Dist")
            and "extra ==" not in line
            and any(k in line for k in ("textual", "prompt-toolkit", "rich", "pyperclip"))
        }
    )
    top_imports = sorted(
        {
            line.strip()
            for text in src.values()
            for line in text.splitlines()
            if line.startswith(("from ", "import ")) and "deepagents_code" in line
        }
    )
    return {
        "package": "deepagents-code==0.2.9",
        "module": "deepagents_code/ask_user.py (+ deepagents_code/_ask_user_types.py)",
        "lines": {n: t.count("\n") for n, t in src.items()},
        "requires_python": requires_python,
        "package_tui_deps": tui,
        "module_level_package_imports": top_imports,
        "py314_except_clauses_ported_to_312": ported,
        "lazy_imports_stubbed": [
            "deepagents_code.auto_mode.USER_PROMPT_METADATA_KEY",
            "deepagents_code.goal_state_notice.is_pinned_skill_message",
        ],
    }


def _wait_ok(port: int, proc: subprocess.Popen, timeout: float = 90) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"langgraph dev exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ok", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("langgraph dev did not come up")


def _find_interrupts(parts: list[dict]) -> list[Any]:
    found = []
    for part in parts:
        data = part.get("data")
        if isinstance(data, dict) and "__interrupt__" in data:
            found.append({"stream_type": part.get("type"), "interrupt": data["__interrupt__"]})
    return found


async def _drive(port: int) -> dict:
    from langgraph_sdk import get_client

    client = get_client(url=f"http://127.0.0.1:{port}")
    thread = await client.threads.create()
    tid = thread["thread_id"]
    first: list[dict] = []
    async for part in client.runs.stream(
        tid,
        "ask",
        input={"messages": [{"role": "user", "content": "how many trips?"}]},
        stream_mode=["values", "updates"],
        version="v2",
    ):
        first.append(part)
    state = await client.threads.get_state(tid)
    interrupts = _find_interrupts(first)
    resume = {"answers": ["revenue", json.dumps(["Manhattan", "Queens"]), "no"]}
    second: list[dict] = []
    async for part in client.runs.stream(
        tid, "ask", command={"resume": resume}, stream_mode=["values"], version="v2"
    ):
        second.append(part)
    final = await client.threads.get_state(tid)
    messages = final["values"]["messages"]
    tool = next((m for m in messages if m.get("type") == "tool" and m.get("name") == "ask_user"), None)
    last = messages[-1]
    return {
        "v2_part_types_first_run": sorted({p.get("type") for p in first}),
        "interrupt_on_v2_stream": interrupts[:1],
        "thread_state_interrupts": state.get("interrupts"),
        "resume_command": {"resume": resume},
        "tool_result": tool and {"status": tool.get("status"), "content": tool.get("content")},
        "final_ai": last.get("content"),
        "answer_in_tool_result": bool(tool) and "A: revenue" in str(tool.get("content")),
    }


def q3_ask() -> dict:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cli = _venv_import_check(SCRATCH)
    vendored = _vendor_ask_user(SCRATCH)
    app = SCRATCH / "q3"
    (app / "graph.py").write_text(Q3_GRAPH)
    (app / "langgraph.json").write_text(
        json.dumps({"dependencies": ["."], "graphs": {"ask": "./graph.py:graph"}})
    )
    log = (app / "server.log").open("w")
    proc = subprocess.Popen(
        [
            "uv", "run", "--project", str(ROOT), "langgraph", "dev",
            "--port", str(Q3_PORT), "--no-browser", "--no-reload",
            "--config", str(app / "langgraph.json"),
        ],
        cwd=app, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        _wait_ok(Q3_PORT, proc)
        server = asyncio.run(_drive(Q3_PORT))
    finally:
        # Only the process group this script started (its own session).
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    passed = bool(server["interrupt_on_v2_stream"]) and server["answer_in_tool_result"]
    return {
        "question": "q3-ask",
        "deepagents_cli_0_3_0": cli,
        "ask_user_source": vendored,
        "server": {"port": Q3_PORT, "pid": proc.pid, **server},
        "pass": passed,
    }


# --- q4: cost per question ------------------------------------------------------------


class Capture:
    """A graph wrapper that keeps the final state ``run_case`` throws away."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.state: dict | None = None

    async def ainvoke(self, *args, **kwargs):
        self.state = await self.graph.ainvoke(*args, **kwargs)
        return self.state


def _trace_numbers(state: dict | None) -> dict:
    trace = (state or {}).get("trace") or []
    if not trace:
        return {"cost_usd": None, "first_call_tokens_in": None, "model_calls": None}
    record = trace[-1]
    models = [s for s in record["steps"] if s["kind"] == "model"]
    analyst = [s for s in models if s["name"] not in ("plan", "compaction")]
    return {
        "cost_usd": record.get("cost_usd"),
        "tokens_in": record.get("tokens_in"),
        "tokens_out": record.get("tokens_out"),
        "tokens_cached": record.get("tokens_cached"),
        "first_call_tokens_in": analyst[0]["tokens_in"] if analyst else None,
        "model_calls": len(models),
    }


async def _run_rows(rows: list[dict], make_graph, label: str) -> list[dict]:
    from evals.graders.agent import GRADERS, passed
    from evals.target import run_case

    sem = asyncio.Semaphore(3)

    async def one(row: dict) -> dict:
        async with sem:
            cap = Capture(make_graph())
            out = await run_case(row, model=None, graph=cap)
        results = [g(out, row) for g in GRADERS] if "error" not in out else []
        return {
            "id": row["id"],
            "agent": label,
            "error": out.get("error"),
            "label": ((out.get("verification") or {}).get("label")),
            "passed": passed(results) if results else False,
            "tools": out.get("tools"),
            **_trace_numbers(cap.state),
        }

    return list(await asyncio.gather(*(one(r) for r in rows)))


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def q4_cost(live: bool) -> dict:
    if not live:
        return {"question": "q4-cost", "skipped": "pass --live (calls the real model, costs money)"}
    from dotenv import load_dotenv

    from analyst.graph import build_graph
    from evals.graders.agent import load_rows

    load_dotenv(ROOT / ".env")
    rows_by_id = {r["id"]: r for r in load_rows(ROOT / "evals/datasets/agent_single_turn.jsonl")}
    rows = [rows_by_id[i] for i in Q4_IDS]
    today_graph = build_graph()
    deep_graph = build_graph(agent_factory=prototype_factory)

    async def both() -> tuple[list[dict], list[dict]]:
        # One event loop: the cached chat model's async client is bound to it.
        today = await _run_rows(rows, lambda: today_graph, "today")
        deep = await _run_rows(rows, lambda: deep_graph, "deep")
        return today, deep

    today, deep = asyncio.run(both())
    per_q = []
    for t, d in zip(today, deep, strict=True):
        per_q.append(
            {
                "id": t["id"],
                "category": rows_by_id[t["id"]]["category"],
                "today": {k: t[k] for k in ("cost_usd", "tokens_in", "tokens_cached", "first_call_tokens_in", "model_calls", "label", "passed", "error")},
                "deep": {k: d[k] for k in ("cost_usd", "tokens_in", "tokens_cached", "first_call_tokens_in", "model_calls", "label", "passed", "error")},
                "first_call_tokens_added": (
                    d["first_call_tokens_in"] - t["first_call_tokens_in"]
                    if d["first_call_tokens_in"] is not None and t["first_call_tokens_in"] is not None
                    else None
                ),
            }
        )
    mean_today = _mean([t["cost_usd"] for t in today])
    mean_deep = _mean([d["cost_usd"] for d in deep])
    paired = [(t["cost_usd"], d["cost_usd"]) for t, d in zip(today, deep, strict=True)
              if t["cost_usd"] is not None and d["cost_usd"] is not None]
    delta = (mean_deep - mean_today) / mean_today * 100 if mean_today and mean_deep is not None else None
    return {
        "question": "q4-cost",
        "ids": Q4_IDS,
        "model": os.environ.get("ANALYST_MODEL"),
        "per_question": per_q,
        "mean_first_call_tokens_added": _mean([q["first_call_tokens_added"] for q in per_q]),
        "mean_cost_usd": {"today": mean_today, "deep": mean_deep},
        "paired_n": len(paired),
        "paired_mean_cost_usd": {
            "today": _mean([p[0] for p in paired]),
            "deep": _mean([p[1] for p in paired]),
        },
        "cost_delta_pct": delta,
        "passed": {"today": sum(t["passed"] for t in today), "deep": sum(d["passed"] for d in deep)},
        "pass": delta is not None and delta <= 25,
    }


# --- q5: handles after summarisation ------------------------------------------------


class FixedSummary(BaseChatModel):
    """The summariser: a fixed summary that names no handle (the worst case)."""

    @property
    def _llm_type(self) -> str:
        return "fixed-summary"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = "Summary: the user asked for daily trip counts; several were fetched."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])


def q5_summarize() -> dict:
    from analyst.verify import collect_handles
    from analyst.verify.trace import load_handle_info

    days = [f"2024-01-{d:02d}" for d in range(1, 9)]
    calls = [
        AIMessage(
            f"Fetching {day}. " + "Context padding. " * 60,
            tool_calls=[
                _call(
                    "query_metrics",
                    {"metrics": ["trips"], "time_range": [day, f"2024-01-{int(day[-2:]) + 1:02d}"]},
                    f"q{i}",
                )
            ],
        )
        for i, day in enumerate(days)
    ]
    seen_handles: list[str] = []

    def final(messages):
        return _answer("Counts fetched.")

    model = RecordingModel(script=[*calls, final])
    backend = StateBackend()
    summarizer = SummarizationMiddleware(
        model=FixedSummary(), backend=backend, trigger=("tokens", 3000), keep=("messages", 4)
    )
    register_profile(model)
    service = get_service(DATASET, None)
    agent = create_deep_agent(
        model=model,
        tools=DATA_TOOLS,
        system_prompt=build_system_prompt(service.memory, dataset=DATASET, cutoff=None, background=False),
        middleware=[*_today_middleware(), summarizer],
        permissions=PERMISSIONS,
        backend=backend,
        response_format=Answer,
        context_schema=AnalystContext,
        name="analyst_agent",
    )
    out = agent.invoke({"messages": [HumanMessage("daily trips for Jan 1-8 2024")]}, context=_ctx())
    state_msgs = out["messages"]
    for m in state_msgs:
        if isinstance(m, ToolMessage) and isinstance(m.artifact, dict) and "handle_id" in m.artifact:
            seen_handles.append(m.artifact["handle_id"])
    in_state = set(collect_handles(state_msgs, service.store))
    last_seen = [m for m in model.seen[-1] if not isinstance(m, SystemMessage)]
    in_model_view = set(collect_handles(last_seen, service.store))
    summarised = any(
        isinstance(m, HumanMessage) and "Summary:" in str(m.content) for m in last_seen
    )
    files = out.get("files") or {}
    history_paths = sorted(p for p in files if p.startswith("/conversation_history/"))
    history_text = "\n".join(
        "\n".join(files[p]["content"]) if isinstance(files[p].get("content"), list) else str(files[p].get("content"))
        for p in history_paths
    )
    recovered = {
        h for h in set(_HANDLE_ID.findall(history_text)) if load_handle_info(service.store, h) is not None
    }
    lost_in_view = sorted(set(seen_handles) - in_model_view)
    return {
        "question": "q5-summarize",
        "trigger": "tokens 3000, keep 4 messages (forced low)",
        "summarised": summarised,
        "model_calls": len(model.seen),
        "handles_produced": seen_handles,
        "all_in_state_messages": set(seen_handles) <= in_state,
        "state_messages_count": len(state_msgs),
        "in_model_view_after_summary": sorted(in_model_view),
        "lost_from_model_view": lost_in_view,
        "history_files": history_paths,
        "history_recovers_lost": set(lost_in_view) <= recovered,
        "private_state_keys": sorted(k for k in out if k.startswith("_")),
        "pass": set(seen_handles) <= in_state,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("q1-tools", "q2-perms", "q3-ask", "q5-summarize"):
        sub.add_parser(name)
    q4 = sub.add_parser("q4-cost")
    q4.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("ANALYST_DATASET", DATASET)
    run = {
        "q1-tools": q1_tools,
        "q2-perms": q2_perms,
        "q3-ask": q3_ask,
        "q4-cost": lambda: q4_cost(args.live),
        "q5-summarize": q5_summarize,
    }[args.cmd]
    emit(run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
