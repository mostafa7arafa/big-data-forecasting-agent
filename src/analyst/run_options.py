"""How the server creates a run that the dashboard shows live."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["EVENT_STREAMING_KEY", "page_run_options"]

#: Internal to langgraph-api (0.18.0, ``event_streaming/constants.py``): the marker
#: its ``run.start`` command sets. ``tests/unit/test_run_options.py`` pins it.
EVENT_STREAMING_KEY = "__event_streaming_v2"


def page_run_options(context: Mapping[str, Any]) -> dict[str, Any]:
    """``runs.create`` options for a run under ``context`` that the page can follow.

    A plain ``runs.create`` publishes only ``values``, so the page would show no
    steps and no live text. ``stream_mode``, ``stream_resumable`` and
    ``stream_subgraphs`` are public and give the steps, also to a page that
    connects late. The live text needs its messages in the v2 event shape, which
    only the internal marker turns on: without it the run still shows its steps
    and its answer.

    The server rejects a run with both ``context`` and ``configurable``, and the
    marker is a configurable key. It copies configurable into the graph's
    context, as it does for the runs the page submits itself.
    """
    return {
        "config": {"configurable": {**context, EVENT_STREAMING_KEY: True}},
        "stream_mode": ["values", "custom", "messages"],
        "stream_resumable": True,
        "stream_subgraphs": True,
    }
