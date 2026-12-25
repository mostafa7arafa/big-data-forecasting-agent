"""Stop consistency: repairing interrupted threads and cancelling in-flight work.

A steer joins the running run through the inbox (see ``test_steer_inbox``).
Queue is ``multitask_strategy="enqueue"``. Stop is run cancel. The backend's
part here is that the next run starts from a consistent thread and a cancelled
run's work actually stops.
"""

import asyncio
import threading
import time

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.prebuilt.tool_node import ToolCallRequest

from analyst import cancel
from analyst.data.engine import QueryError
from analyst.graph import build_graph
from tests.unit.test_graph import (  # noqa: F401 - the autouse fixture
    COUNT,
    CTX,
    ScriptedModel,
    answer_turn,
    call,
    events_service,
)


def dangling_history() -> list[BaseMessage]:
    """A stopped thread: the first run died mid-tool, then a new question."""
    return [
        HumanMessage("how many events?", id="q1"),
        AIMessage(
            "Pulling the totals.",
            tool_calls=[
                call("query_metrics", COUNT, "c1"),
                call("query_metrics", COUNT, "c2"),
            ],
            id="ai1",
        ),
        ToolMessage("rows: 1", tool_call_id="c1", name="query_metrics", id="t1"),
        HumanMessage("actually, just say hello", id="q2"),
    ]


def assert_provider_shaped(messages: list[BaseMessage]) -> None:
    """Every AI tool call is answered by the tool messages right after it."""
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and m.tool_calls:
            following = []
            for n in messages[i + 1 :]:
                if not isinstance(n, ToolMessage):
                    break
                following.append(n.tool_call_id)
            assert {tc["id"] for tc in m.tool_calls} <= set(following), (i, following)


def hello() -> AIMessage:
    return answer_turn("Hello.", [])


# --- cancel registry


def test_cancel_registry_register_and_unregister():
    hits: list[str] = []
    off = cancel.register("t-a", lambda: hits.append("a"))
    assert cancel.cancel_thread("t-a") == 1
    off()
    assert cancel.cancel_thread("t-a") == 0
    assert hits == ["a"]


def test_cancel_main_and_worker_runs():
    # Workers run on their own thread ids: stopping the main thread leaves them.
    hits: list[str] = []
    offs = [
        cancel.register("main", lambda: hits.append("main")),
        cancel.register("worker", lambda: hits.append("worker")),
    ]
    assert cancel.cancel_thread("main") == 1
    assert hits == ["main"]
    # Two runs on one thread id (main agent and worker): stopping it stops both.
    offs.append(cancel.register("main", lambda: hits.append("worker-same-thread")))
    assert cancel.cancel_thread("main") == 2
    assert sorted(hits) == ["main", "main", "worker-same-thread"]
    for off in offs:
        off()
    assert cancel.cancel_thread("main") == 0


def test_current_thread_id_reads_run_config():
    assert cancel.current_thread_id() is None  # outside a run

    from langchain_core.runnables import RunnableLambda

    seen = RunnableLambda(lambda _: cancel.current_thread_id()).invoke(
        None, {"configurable": {"thread_id": "t-9"}}
    )
    assert seen == "t-9"


# --- engine (the query itself: tests/unit/test_engine.py)


def test_tool_query_registers_under_thread_id(monkeypatch):
    # Through the real async agent path: the sync tool runs in an executor
    # thread and must still see the run's thread id.
    from langgraph.checkpoint.memory import InMemorySaver

    registered: list[str] = []
    real = cancel.register

    def spy(thread_id, fn):
        registered.append(thread_id)
        return real(thread_id, fn)

    monkeypatch.setattr(cancel, "register", spy)
    model = ScriptedModel(
        script=[AIMessage("", tool_calls=[call("query_metrics", COUNT, "c1")]), hello()]
    )
    graph = build_graph(model=model)
    graph.checkpointer = InMemorySaver()
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("how many events?")]},
            {"configurable": {"thread_id": "t-tool"}},
            context=CTX,
        )
    )
    assert "t-tool" in registered


# --- middleware


def _request(name: str) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": "x1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,
    )


def _cancel_tool_call(monkeypatch, tool_name: str, thread_id: str | None):
    """Cancel an in-flight tool call through TraceMiddleware; what was cleaned up."""
    from analyst.trace import middleware as mw

    closed: list[str] = []
    cancelled: list[str] = []
    monkeypatch.setattr("analyst.sandbox.close_sandbox", closed.append)
    monkeypatch.setattr(mw, "try_cancel_thread", lambda t: cancelled.append(t) or 0)
    monkeypatch.setattr(mw, "current_thread_id", lambda: thread_id)

    async def handler(request):
        await asyncio.sleep(30)

    async def go():
        task = asyncio.create_task(mw.TraceMiddleware().awrap_tool_call(_request(tool_name), handler))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    return cancelled, closed


def test_cancelled_run_python_closes_sandbox(monkeypatch):
    cancelled, closed = _cancel_tool_call(monkeypatch, "run_python", "t-s")
    assert cancelled == ["t-s"]
    assert closed == ["t-s"]


def test_cancelled_other_tool_keeps_sandbox(monkeypatch):
    cancelled, closed = _cancel_tool_call(monkeypatch, "query_metrics", "t-s")
    assert cancelled == ["t-s"]
    assert closed == []


def test_cancel_without_thread_id_cleans_nothing(monkeypatch):
    cancelled, closed = _cancel_tool_call(monkeypatch, "run_python", None)
    assert cancelled == [] and closed == []


def test_try_cancel_thread_never_blocks_on_a_held_lock():
    hits: list[str] = []
    off = cancel.register("t-held", lambda: hits.append("x"))
    try:
        with cancel._lock:  # another thread is (un)registering
            assert cancel.try_cancel_thread("t-held") is None  # contended: no wait
        assert hits == []
        assert cancel.try_cancel_thread("t-held") == 1
        assert hits == ["x"]
    finally:
        off()


def test_cancel_is_not_lost_when_the_registry_lock_is_held(monkeypatch):
    """A contended registry lock neither stalls the loop nor drops the cancel."""
    import time

    from blockbuster import blockbuster_ctx

    from analyst.trace import middleware as mw

    monkeypatch.setattr("analyst.sandbox.close_sandbox", lambda t: None)
    monkeypatch.setattr(mw, "current_thread_id", lambda: "t-lock")
    fired = threading.Event()
    off = cancel.register("t-lock", fired.set)
    release = threading.Timer(0.5, cancel._lock.release)
    gaps: list[float] = []

    async def handler(request):
        await asyncio.sleep(30)

    async def ticker():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    async def go():
        task = asyncio.create_task(
            mw.TraceMiddleware().awrap_tool_call(_request("query_metrics"), handler)
        )
        await asyncio.sleep(0.05)
        tick = asyncio.create_task(ticker())
        await asyncio.sleep(0.03)  # the ticker is running
        cancel._lock.acquire()  # held by "another thread" while the stop lands
        release.start()
        with blockbuster_ctx():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.sleep(0.03)
        tick.cancel()

    try:
        asyncio.run(go())
    finally:
        release.join()
        off()
    assert fired.is_set()  # retried off the loop once the lock came free
    assert max(gaps) < 0.3  # the loop kept running while the lock was held


def test_cancel_cleanup_failure_still_reraises(monkeypatch):
    from analyst.trace import middleware as mw

    def boom(thread_id):
        raise RuntimeError("docker is gone")

    monkeypatch.setattr("analyst.sandbox.close_sandbox", boom)
    monkeypatch.setattr(mw, "current_thread_id", lambda: "t-b")

    async def handler(request):
        await asyncio.sleep(30)

    async def go():
        task = asyncio.create_task(mw.TraceMiddleware().awrap_tool_call(_request("run_python"), handler))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def test_run_python_registers_sandbox_abort(monkeypatch):
    from langchain.tools import ToolRuntime

    from analyst.context import AnalystContext
    from analyst.sandbox.base import ExecResult

    rp_mod = __import__("analyst.tools.run_python", fromlist=["x"])
    aborted: list[str] = []

    class AbortableSandbox:
        def run(self, code):
            assert cancel.cancel_thread("t-py") == 1  # registered while it runs
            return ExecResult(ok=True, stdout="hi", error=None)

        def abort(self):
            aborted.append("abort")

        def close(self):
            pass

    monkeypatch.setattr(rp_mod, "get_sandbox", lambda *a: AbortableSandbox())
    runtime = ToolRuntime(
        state={},
        context=AnalystContext(dataset="events"),
        config={"configurable": {"thread_id": "t-py"}},
        stream_writer=lambda e: None,
        tool_call_id="t1",
        store=None,
    )
    rp_mod.run_python.invoke(
        {"name": "run_python", "args": {"code": "print('hi')", "runtime": runtime},
         "id": "t1", "type": "tool_call"}
    )
    deadline = time.monotonic() + 5  # the abort runs on its own thread
    while not aborted and time.monotonic() < deadline:
        time.sleep(0.01)
    assert aborted == ["abort"]
    assert cancel.cancel_thread("t-py") == 0  # unregistered after the cell


def test_repair_path_does_no_blocking_io_on_the_loop():
    from blockbuster import blockbuster_ctx

    model = ScriptedModel(script=[hello()])
    graph = build_graph(model=model)

    async def go():
        with blockbuster_ctx():
            return await graph.ainvoke({"messages": dangling_history()}, context=CTX)

    out = asyncio.run(go())
    assert_provider_shaped(model.seen[0])
    assert_provider_shaped(out["messages"])


# --- a real run, cancelled mid-tool


def _cancel_real_run(script, *, thread_id: str, registered: threading.Event):
    """Run the graph on ``thread_id`` under blockbuster; cancel it mid-tool."""
    from blockbuster import blockbuster_ctx
    from langgraph.checkpoint.memory import InMemorySaver

    graph = build_graph(model=ScriptedModel(script=script))
    graph.checkpointer = InMemorySaver()

    async def go():
        with blockbuster_ctx():
            task = asyncio.create_task(
                graph.ainvoke(
                    {"messages": [HumanMessage("how many events?")]},
                    {"configurable": {"thread_id": thread_id}},
                    context=CTX,
                )
            )
            await asyncio.to_thread(registered.wait, 20)
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(go())


def test_cancelled_run_stops_its_query(monkeypatch):
    from analyst.data.service import DataService

    registered = threading.Event()
    outcome: dict = {}
    real_register = cancel.register

    def spy(thread_id, fn):
        registered.set()
        return real_register(thread_id, fn)

    def slow(self, q):
        start = time.monotonic()
        try:
            self.engine.execute("select count(*) from range(10_000_000_000) a")
        except QueryError as exc:
            outcome["error"] = str(exc)
        outcome["elapsed"] = time.monotonic() - start
        raise RuntimeError("stopped")

    monkeypatch.setattr(cancel, "register", spy)
    monkeypatch.setattr(DataService, "query_metrics", slow)
    script = [AIMessage("", tool_calls=[call("query_metrics", COUNT, "c1")])]
    _cancel_real_run(script, thread_id="t-real-q", registered=registered)
    deadline = time.monotonic() + 15
    while "elapsed" not in outcome and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "cancelled" in outcome["error"], outcome
    assert outcome["elapsed"] < 10
    assert "t-real-q" not in cancel._callbacks


def test_cancelled_run_aborts_and_closes_its_sandbox(monkeypatch):
    from analyst.sandbox.base import ExecResult

    rp_mod = __import__("analyst.tools.run_python", fromlist=["x"])
    registered = threading.Event()
    killed = threading.Event()
    closed: list[str] = []

    class SlowSandbox:
        def run(self, code):
            registered.set()
            killed.wait(20)
            return ExecResult(ok=False, stdout="", error="killed", restarted=True)

        def abort(self):
            time.sleep(0.05)  # the docker CLI: blocking, must stay off the loop
            killed.set()

        def close(self):
            pass

    monkeypatch.setattr(rp_mod, "get_sandbox", lambda *a: SlowSandbox())
    monkeypatch.setattr("analyst.sandbox.close_sandbox", closed.append)
    script = [AIMessage("", tool_calls=[call("run_python", {"code": "x = 1"}, "c1")])]
    _cancel_real_run(script, thread_id="t-real-py", registered=registered)
    assert killed.wait(5)
    assert closed == ["t-real-py"]
