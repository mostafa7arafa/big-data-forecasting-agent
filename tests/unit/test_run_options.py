"""The options of a run the server creates for the page, against the installed
langgraph-api. A subprocess, because the package reads its settings on import."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from analyst.run_options import EVENT_STREAMING_KEY, page_run_options

CONTEXT = {"dataset": "events", "cutoff": None, "model": "p:m1", "background": True}


def _server(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    settings = {
        "DATABASE_URI": ":memory:",
        "REDIS_URI": "fake",
        "MIGRATIONS_PATH": "__inmem",
        "LANGGRAPH_RUNTIME_EDITION": "inmem",
        "LANGSMITH_TRACING": "false",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **settings, **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_installed_server_takes_the_options_and_keeps_the_marker():
    code = f"""
import json
from langgraph_api.event_streaming.constants import DEFAULT_RUN_STREAM_MODES, EVENT_STREAMING_V2_CONFIG_KEY
from langgraph_api.validation import RunCreateStateful, sanitize_reserved_keys
body = {{"assistant_id": "analyst", "input": {{}}, **json.loads({json.dumps(json.dumps(page_run_options(CONTEXT)))})}}
RunCreateStateful.validate(body)
sanitize_reserved_keys(body)
print(json.dumps([EVENT_STREAMING_V2_CONFIG_KEY, body["config"]["configurable"],
                  set(body["stream_mode"]) <= set(DEFAULT_RUN_STREAM_MODES)]))
"""
    out = _server(code)
    assert out.returncode == 0, out.stderr[-2000:]
    key, configurable, known_modes = json.loads(out.stdout.splitlines()[-1])
    assert key == EVENT_STREAMING_KEY
    assert configurable == {**CONTEXT, EVENT_STREAMING_KEY: True}
    assert known_modes


@pytest.mark.parametrize("isolated", ["false", "true"])
def test_the_app_refuses_to_start_with_isolated_run_loops(isolated):
    """The inbox lock excludes only tasks of one event loop."""
    out = _server(
        "import langgraph_api.config, analyst.http.app; print('up')",
        BG_JOB_ISOLATED_LOOPS=isolated,
    )
    if isolated == "false":
        assert out.returncode == 0, out.stderr[-2000:]
    else:
        assert out.returncode != 0
        assert "BG_JOB_ISOLATED_LOOPS is on" in out.stderr
