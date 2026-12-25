"""Agent middleware: tracing, context metering and provider cost."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware

from analyst.middleware.cost import OpenRouterCost
from analyst.middleware.metering import ContextMeter, ContextSize, measure
from analyst.trace.middleware import RunTraceRecorder, TraceMiddleware

__all__ = [
    "ContextMeter",
    "ContextSize",
    "OpenRouterCost",
    "analyst_middleware",
    "measure",
]


def analyst_middleware(
    settings: Any = None, *, record_trace: bool = False
) -> list[AgentMiddleware]:
    """Middleware for the analyst agent, outermost first.

    ``settings`` is accepted for symmetry with the other factories; the
    middleware itself has no per-dataset configuration. The trace middleware
    is outermost so its timing covers the whole call and the stamped message
    already carries the provider cost. ``record_trace`` also appends the run
    trace to the agent's ``trace`` state (for agents with no answer node).
    """
    del settings
    return [
        RunTraceRecorder() if record_trace else TraceMiddleware(),
        ContextMeter(),
        OpenRouterCost(),
    ]
