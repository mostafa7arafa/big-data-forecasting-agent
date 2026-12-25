"""The two routes that change a thread between runs, over the real SDK client."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore
from langgraph_sdk.client import LangGraphClient

from analyst import steer
from analyst.http.app import app
from analyst.run_options import EVENT_STREAMING_KEY
from analyst.steer import inbox_namespace
from analyst.thread_queue import close_question, start_next

THREAD = "0b7e0c5e-7f0e-4b86-9a43-3f1d0f0a7b11"
CONTEXT = {"dataset": "events", "cutoff": "2024-01-31", "model": "p:m1"}
ASK = {"task-1": [{"id": "i1", "value": {}}]}


class Server:
    """The slice of the Agent Server the routes use."""

    def __init__(self) -> None:
        self.runs: list[dict] = []
        self.interrupts: dict = {}
        self.messages: list[dict] = []
        self.created: list[dict] = []
        self.refuse: set[str] = set()
        self.on_create = lambda: None  # called when a run is asked for
        self.conflict = False

    def run(self, status: str) -> None:
        stamp = f"2026-12-24T00:00:{len(self.runs):02d}+00:00"
        self.runs.insert(0, {"run_id": f"r{len(self.runs)}", "status": status, "created_at": stamp})

    async def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(f"/threads/{THREAD}")
        if path == request.url.path:
            return httpx.Response(404, json={"detail": "not found"})
        body = json.loads(request.content) if request.content else None
        if (request.method, path) == ("GET", "/runs"):
            return httpx.Response(200, json=self.runs)
        if (request.method, path) == ("GET", ""):
            thread = {
                "thread_id": THREAD,
                "metadata": CONTEXT,
                "interrupts": self.interrupts,
                "values": {"messages": self.messages},
            }
            return httpx.Response(200, json=thread)
        if (request.method, path) == ("POST", "/state"):
            if self.conflict:
                return httpx.Response(409, json={"detail": "busy"})
            assert body["values"] is None and body["as_node"] == "__end__"
            self.interrupts = {}
            return httpx.Response(200, json={"checkpoint": {}})
        if (request.method, path) == ("POST", "/runs"):
            await asyncio.sleep(0)
            self.on_create()
            message = body["input"]["messages"][0]
            going = any(run["status"] in ("pending", "running") for run in self.runs)
            if body["multitask_strategy"] == "reject" and going:
                return httpx.Response(409, json={"detail": "Thread is already running a task."})
            if message["id"] in self.refuse:
                return httpx.Response(422, json={"detail": "no"})
            self.created.append(body)
            self.run("pending")
            return httpx.Response(200, json={"run_id": "new"})
        raise AssertionError(f"unexpected {request.method} {path}")

    @property
    def started(self) -> list[str]:
        return [run["input"]["messages"][0]["id"] for run in self.created]


@pytest.fixture
def server(monkeypatch) -> Server:
    fake = Server()

    def client() -> LangGraphClient:
        transport = httpx.MockTransport(fake.handle)
        return LangGraphClient(httpx.AsyncClient(base_url="http://server", transport=transport))

    fake.client = client
    fake.store = InMemoryStore()
    monkeypatch.setattr("analyst.http.app.queue_client", client)
    monkeypatch.setattr("analyst.http.app.get_store", lambda: fake.store)
    steer._HELD.clear()
    return fake


def _queue(server: Server, *ids: str, **extra) -> None:
    for n, item_id in enumerate(ids):
        value = {
            "id": item_id,
            "text": f"question {item_id}",
            "created_at": f"2026-12-24T00:00:0{n}+00:00",
            "mode": "queue",
            "context": CONTEXT,
            **extra,
        }
        server.store.put(inbox_namespace(THREAD), item_id, value)


def _inbox(server: Server) -> list[str]:
    return sorted(item.key for item in server.store.search(inbox_namespace(THREAD)))


def _post(path: str, thread: str = THREAD) -> httpx.Response:
    return TestClient(app).post(f"/threads/{thread}/{path}")


def test_starts_the_oldest_item_under_its_own_context(server):
    server.run("success")
    _queue(server, "a", "b")
    response = _post("queue/next")
    assert (response.status_code, response.json()) == (200, {"status": "started", "id": "a"})
    [run] = server.created
    assert run["input"]["messages"][0] == {
        "role": "user",
        "content": "question a",
        "id": "a",
        "additional_kwargs": {"source": "queue"},
    }
    # background: what a question sent normally gets
    assert run["config"]["configurable"] == {
        **CONTEXT, "background": True, "question_id": None, EVENT_STREAMING_KEY: True,
    }
    assert run["multitask_strategy"] == "reject"
    assert run["stream_resumable"] is run["stream_subgraphs"] is True
    assert _inbox(server) == ["b"]


@pytest.mark.parametrize("status", ["pending", "running"])
def test_does_nothing_while_a_run_goes(server, status):
    server.run(status)
    server.run("success")
    _queue(server, "a")
    assert _post("queue/next").json()["status"] == "busy"
    assert server.created == [] and _inbox(server) == ["a"]


def test_does_nothing_while_a_question_is_open(server):
    server.run("success")
    server.interrupts = ASK
    _queue(server, "a")
    assert _post("queue/next").json()["status"] == "waiting"
    assert server.created == [] and _inbox(server) == ["a"]


@pytest.mark.parametrize("ended", ["interrupted", "error"])
def test_a_leftover_question_does_not_hold_the_queue_back(server, ended):
    server.run("success")
    server.run(ended)
    server.interrupts = ASK
    _queue(server, "a")
    assert _post("queue/next").json()["status"] == "started"
    assert server.started == ["a"]


def test_drops_an_item_the_thread_already_has(server):
    server.run("error")
    server.messages = [{"id": "a", "type": "human", "content": "question a"}]
    _queue(server, "a", "b")
    assert _post("queue/next").json()["status"] == "started"
    assert server.started == ["b"] and _inbox(server) == []


def test_an_item_that_fails_stays_and_does_not_hold_back_the_next(server):
    _queue(server, "a", "b")
    server.refuse = {"a"}
    assert _post("queue/next").json()["status"] == "started"
    assert server.started == ["b"] and _inbox(server) == ["a"]
    server.runs.clear()
    assert _post("queue/next").json()["status"] == "failed"
    assert _inbox(server) == ["a"]
    server.store.delete(inbox_namespace(THREAD), "a")
    assert _post("queue/next").json()["status"] == "empty"


def test_two_tabs_start_one_run(server):
    _queue(server, "a", "b")

    async def go():
        calls = [start_next(server.client(), server.store, THREAD) for _ in range(3)]
        return await asyncio.gather(*calls)

    assert sorted(status for status, _ in asyncio.run(go())) == ["busy", "busy", "started"]
    assert server.started == ["a"] and _inbox(server) == ["b"]


def test_a_caller_that_goes_away_does_not_lose_the_item(server):
    _queue(server, "a")

    async def go():
        asked = asyncio.Event()
        server.on_create = asked.set
        task = asyncio.create_task(start_next(server.client(), server.store, THREAD))
        await asked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert server.started == ["a"] and _inbox(server) == []


def test_a_run_of_another_tab_that_got_in_first_keeps_the_items(server):
    _queue(server, "a", "b")
    server.on_create = lambda: server.run("running")  # after this route's check
    assert _post("queue/next").json() == {"status": "busy", "id": None}
    assert server.created == [] and _inbox(server) == ["a", "b"]
    assert server.store.get(inbox_namespace(THREAD), "a").value["text"] == "question a"


class _Killed(BaseException):
    """The process dies here."""


def test_a_process_killed_after_the_start_neither_loses_nor_repeats_the_item(server, monkeypatch):
    _queue(server, "a", "b")
    # The item is still stored when its run is asked for.
    server.on_create = lambda: seen.append(_inbox(server))
    seen: list[list[str]] = []

    async def killed(*args, **kwargs):
        raise _Killed

    with monkeypatch.context() as patch:
        patch.setattr(InMemoryStore, "adelete", killed)
        with pytest.raises(_Killed):
            asyncio.run(start_next(server.client(), server.store, THREAD))
    assert seen == [["a", "b"]]
    assert server.started == ["a"] and _inbox(server) == ["a", "b"]

    # Its run took the question into the thread, then ended.
    server.runs[0]["status"] = "success"
    server.messages = [{"id": "a", "type": "human", "content": "question a"}]
    assert _post("queue/next").json() == {"status": "started", "id": "b"}
    assert server.started == ["a", "b"] and _inbox(server) == []


def test_an_item_that_can_t_be_deleted_after_its_start_is_still_started(server, monkeypatch):
    _queue(server, "a")

    async def broken(*args, **kwargs):
        raise RuntimeError("store is down")

    monkeypatch.setattr(InMemoryStore, "adelete", broken)
    assert _post("queue/next").json() == {"status": "started", "id": "a"}
    assert server.started == ["a"]


def _hold(steer_id: str = "s1") -> None:
    value = {"id": steer_id, "text": "by region", "turn_id": "q", "returned": CONTEXT}
    steer._HELD[(THREAD, "q")] = {steer_id: value}


def test_closing_a_question_gives_back_the_steers_its_run_had_read(server):
    server.run("success")
    server.interrupts = ASK
    _hold()
    assert _post("question/close").json() == {"status": "closed"}
    assert server.interrupts == {} and _inbox(server) == ["s1"] and steer._HELD == {}


def test_closing_never_reports_success_while_a_run_goes(server):
    server.run("running")
    server.interrupts = ASK
    _hold()
    assert _post("question/close").json() == {"status": "busy"}
    server.runs.clear()
    server.conflict = True  # a run started between the two reads
    assert _post("question/close").json() == {"status": "busy"}
    assert server.interrupts == ASK and _inbox(server) == []


def test_clearing_a_leftover_never_closes_an_open_question(server):
    server.run("success")
    server.interrupts = ASK
    assert _post("question/close?leftover=true").json() == {"status": "waiting"}
    assert server.interrupts == ASK
    server.run("interrupted")
    assert _post("question/close?leftover=true").json() == {"status": "closed"}
    assert server.interrupts == {}
    assert _post("question/close?leftover=true").json() == {"status": "clear"}


@pytest.mark.parametrize("path", ["queue/next", "question/close"])
def test_thread_id_and_server_errors_are_clean(server, path):
    for bad in ("nope", "..%2f..", THREAD.upper(), "{" + THREAD + "}"):
        assert _post(path, bad).status_code == 404
    missing = _post(path, THREAD.replace("0", "1"))
    assert missing.status_code == 404 and set(missing.json()) == {"error", "hint"}

    async def broken(request):
        return httpx.Response(500, json={"detail": "secret trace"})

    server.handle = broken
    _queue(server, "a")
    down = _post(path)
    assert down.status_code == 502 and "secret" not in down.text
    assert _inbox(server) == ["a"]


def test_close_question_waits_for_the_inbox_lock(server):
    server.run("interrupted")
    server.interrupts = ASK

    async def go():
        async with steer.thread_lock(THREAD):
            task = asyncio.create_task(
                close_question(server.client(), server.store, THREAD, leftover_only=True)
            )
            await asyncio.sleep(0.02)
            assert server.interrupts == ASK
        return await task

    assert asyncio.run(go()) == "closed"
