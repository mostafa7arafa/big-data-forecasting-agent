"""Unit tests for the agent middleware (tracing, metering, cost)."""

import asyncio
from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from analyst.context import AnalystContext
from analyst.middleware import (
    ContextMeter,
    ContextSize,
    OpenRouterCost,
    analyst_middleware,
    measure,
)


def _request(messages, runtime=None):
    return ModelRequest(
        model=None,
        messages=list(messages),
        runtime=runtime if runtime is not None else SimpleNamespace(context=None),
    )


def test_measure_counts_tool_bytes():
    messages = [
        ToolMessage(content="abc", tool_call_id="a"),
        ToolMessage(content="héllo", tool_call_id="b"),
        AIMessage(content="hi"),
    ]
    size = measure(messages)
    assert isinstance(size, ContextSize)
    assert size.tool_bytes == 3 + 6
    assert size.total_bytes == 3 + 6 + 2
    assert size.messages == 3


def test_meter_noop_without_tracing(monkeypatch):
    monkeypatch.setattr("analyst.middleware.metering.get_current_run_tree", lambda: None)
    called = {}

    def handler(req):
        called["ran"] = True
        return ModelResponse(result=[AIMessage(content="done")])

    result = ContextMeter().wrap_model_call(_request([HumanMessage(content="hi")]), handler)
    assert called["ran"] is True
    assert result.result[0].content == "done"


def test_meter_writes_sizes_and_question_id_to_run_metadata(monkeypatch):
    written = {}

    class FakeTree:
        def add_metadata(self, metadata):
            written.update(metadata)

    monkeypatch.setattr(
        "analyst.middleware.metering.get_current_run_tree", lambda: FakeTree()
    )
    runtime = SimpleNamespace(
        context=AnalystContext(dataset="ds", question_id="question-7")
    )
    messages = [
        HumanMessage(content="hé"),
        ToolMessage(content="abc", tool_call_id="a"),
    ]

    def handler(req):
        return ModelResponse(result=[AIMessage(content="done")])

    ContextMeter().wrap_model_call(_request(messages, runtime=runtime), handler)

    assert written["context_total_bytes"] == 3 + 3
    assert written["context_tool_bytes"] == 3
    assert written["context_messages"] == 2
    assert written["question_id"] == "question-7"


def test_meter_tolerates_missing_context(monkeypatch):
    written = {}

    class FakeTree:
        def add_metadata(self, metadata):
            written.update(metadata)

    monkeypatch.setattr(
        "analyst.middleware.metering.get_current_run_tree", lambda: FakeTree()
    )

    def handler(req):
        return ModelResponse(result=[AIMessage(content="done")])

    ContextMeter().wrap_model_call(_request([HumanMessage(content="hi")]), handler)
    assert written["question_id"] is None


def test_openrouter_cost_copied():
    ai = AIMessage(
        content="answer",
        response_metadata={"usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0012}},
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    )

    def handler(req):
        return ModelResponse(result=[ai])

    result = OpenRouterCost().wrap_model_call(_request([HumanMessage(content="hi")]), handler)
    sent = result.result[0]
    assert sent.usage_metadata["total_cost"] == 0.0012
    assert sent.usage_metadata["total_tokens"] == 15
    # the incoming message was not mutated
    assert "total_cost" not in (ai.usage_metadata or {})


def test_the_cost_langchain_openrouter_really_reports_is_copied():
    """The installed client puts the charge at response_metadata["cost"]."""
    from langchain_openrouter.chat_models import ChatOpenRouter

    from analyst.middleware.cost import _with_cost

    model = ChatOpenRouter(model="x/y", api_key="k")
    ai = model._create_chat_result(
        {
            "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0012},
        }
    ).generations[0].message
    out = _with_cost(ai)
    assert out.usage_metadata["total_cost"] == 0.0012
    assert out.usage_metadata["input_tokens"] == 10


def test_openrouter_cost_without_usage_is_noop():
    ai = AIMessage(content="answer", usage_metadata=None)

    def handler(req):
        return ModelResponse(result=[ai])

    result = OpenRouterCost().wrap_model_call(_request([HumanMessage(content="hi")]), handler)
    assert result.result[0].usage_metadata is None


def test_openrouter_cost_async_matches_sync():
    ai = AIMessage(
        content="answer",
        response_metadata={
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.5}
        },
    )

    async def handler(req):
        return ModelResponse(result=[ai])

    result = asyncio.run(
        OpenRouterCost().awrap_model_call(_request([HumanMessage(content="hi")]), handler)
    )
    assert result.result[0].usage_metadata["total_cost"] == 0.5


def test_middleware_order():
    settings = SimpleNamespace()
    names = [type(m).__name__ for m in analyst_middleware(settings)]
    assert names == [
        "TraceMiddleware",
        "ContextMeter",
        "OpenRouterCost",
    ]


def test_middleware_records_trace_when_asked():
    names = [type(m).__name__ for m in analyst_middleware(None, record_trace=True)]
    assert names[0] == "RunTraceRecorder"


def test_middleware_composes_with_create_agent():
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    model = GenericFakeChatModel(messages=iter([AIMessage(content="hello there")]))
    agent = create_agent(model=model, middleware=analyst_middleware(None))
    out = asyncio.run(agent.ainvoke({"messages": [("human", "hi")]}))
    assert out["messages"][-1].content == "hello there"
