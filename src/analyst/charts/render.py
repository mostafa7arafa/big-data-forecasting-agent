"""Subprocess wrapper for rendering custom Vega-Lite charts to PNG."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from analyst.charts.custom import CustomChart, validate_custom
from analyst.charts.payload import custom_colour_counts, custom_prepared
from analyst.charts.store import RenderedChart, StoredChart, custom_spec_hash
from analyst.charts.theme import resolve_theme
from analyst.data.results import ResultStore
from analyst.errors import InvalidRequestError

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RENDER_TIMEOUT_S = 10.0
TOTAL_RENDER_TIMEOUT_S = 20.0
MIN_PNG_WIDTH = 64
MAX_PNG_WIDTH = 1_024
MAX_PNG_HEIGHT = 2_048
MAX_WORKER_STDOUT_BYTES = 10 * 1024 * 1024
MAX_WORKER_STDERR_BYTES = 64 * 1024
#: At most this many render workers run at once in the process (each may use 1 GB).
MAX_CONCURRENT_RENDERS = 2
_WORKER_SCRIPT = Path(__file__).with_name("_render_worker.py")
_WORKER_SEM = threading.Semaphore(MAX_CONCURRENT_RENDERS)
_PATH_LEAK_RE = re.compile(r"(?:/[A-Za-z0-9_.\-]+){2,}|[A-Za-z0-9_\-]+\.(?:rs|py|js):\d+")


def _validate_width(width: int) -> int:
    if not isinstance(width, int) or isinstance(width, bool) or not (MIN_PNG_WIDTH <= width <= MAX_PNG_WIDTH):
        raise InvalidRequestError(
            f"chart width {width!r} is outside allowed range {MIN_PNG_WIDTH}..{MAX_PNG_WIDTH}",
            hint=f"pass an integer width between {MIN_PNG_WIDTH} and {MAX_PNG_WIDTH}",
        )
    return width


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _write_stdin(stream: Any, data: bytes) -> None:
    try:
        stream.write(data)
        stream.close()
    except (BrokenPipeError, OSError, ValueError):
        pass


def _read_capped(stream: Any, limit: int, out: bytearray, exceeded: threading.Event, proc: subprocess.Popen[bytes]) -> None:
    try:
        while True:
            chunk = stream.read(65_536)
            if not chunk:
                break
            if len(out) + len(chunk) > limit:
                exceeded.set()
                _kill_group(proc)
                break
            out.extend(chunk)
    except (OSError, ValueError):
        pass


def _map_worker_error(returncode: int, err_text: str) -> InvalidRequestError:
    if returncode < 0:
        return InvalidRequestError(
            f"chart render aborted (signal {-returncode}): chart needs too much memory or time",
            hint="simplify the chart or aggregate the data first",
        )
    lines = [ln.strip() for ln in err_text.splitlines() if ln.strip() and not ln.strip().startswith("WARNING:")]
    first_line = lines[0] if lines else ""
    if "the chart draws no data" in first_line:
        return InvalidRequestError(
            "the chart draws no data",
            hint="check filters and column types",
        )
    if "exceeds limit 4000" in first_line or "exceeds limit 4000x4000" in first_line:
        return InvalidRequestError(
            "chart render failed: laid-out chart size exceeds 4000x4000px limit",
            hint="reduce chart dimensions or facet count",
        )
    if "memory" in first_line.lower():
        return InvalidRequestError(
            "chart render failed: chart needs too much memory",
            hint="simplify the chart or aggregate the data first",
        )
    if first_line.startswith("compiled "):
        return InvalidRequestError(
            f"chart render failed: {first_line}",
            hint="fix the chart spec or simplify the visualization",
        )
    if first_line.startswith("scenegraph ") and "outside the Survey Sheet theme" in first_line:
        return InvalidRequestError(
            f"chart render failed: {first_line}",
            hint="use only Survey Sheet theme colours",
        )
    if not first_line or _PATH_LEAK_RE.search(first_line):
        return InvalidRequestError(
            "chart render failed: could not render chart",
            hint="fix the chart spec or simplify the visualization",
        )
    if "vegalite" in first_line.lower() or "conversion failed" in first_line.lower():
        return InvalidRequestError(
            "chart render failed: invalid Vega-Lite specification",
            hint="fix the chart spec or simplify the visualization",
        )
    return InvalidRequestError(
        "chart render failed: could not render chart",
        hint="fix the chart spec or simplify the visualization",
    )


def _run_worker_full(
    vl_spec: dict[str, Any],
    *,
    width: int = MAX_PNG_WIDTH,
    allow_predicted: bool = True,
    timeout_s: float = RENDER_TIMEOUT_S,
    total_timeout_s: float = TOTAL_RENDER_TIMEOUT_S,
    worker_script: Path | None = None,
    tz: str = "UTC",
) -> tuple[bytes, list[str]]:
    script = worker_script or _WORKER_SCRIPT
    req_bytes = json.dumps(
        {"spec": vl_spec, "width": int(width), "allow_predicted": bool(allow_predicted)},
        allow_nan=False,
    ).encode("utf-8")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "TZ": tz,
        "LANG": "C.UTF-8",
    }
    deadline = time.monotonic() + total_timeout_s
    if not _WORKER_SEM.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise InvalidRequestError(
            f"chart render timed out after {total_timeout_s:g}s waiting for a worker",
            hint="retry shortly or simplify the chart",
        )
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise InvalidRequestError(
                f"chart render timed out after {total_timeout_s:g}s",
                hint="simplify the chart or aggregate the data first",
            )
        run_timeout = min(timeout_s, remaining)
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        exceeded = threading.Event()
        t_out = threading.Thread(target=_read_capped, args=(proc.stdout, MAX_WORKER_STDOUT_BYTES, stdout_buf, exceeded, proc), daemon=True)
        t_err = threading.Thread(target=_read_capped, args=(proc.stderr, MAX_WORKER_STDERR_BYTES, stderr_buf, exceeded, proc), daemon=True)
        assert proc.stdin is not None
        t_in = threading.Thread(target=_write_stdin, args=(proc.stdin, req_bytes), daemon=True)
        t_out.start()
        t_err.start()
        t_in.start()
        try:
            proc.wait(timeout=run_timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_group(proc)
            proc.wait()
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            t_in.join(timeout=1.0)
            raise InvalidRequestError(
                f"chart render timed out after {run_timeout:g}s",
                hint="simplify the chart or aggregate the data first",
            ) from exc
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        t_in.join(timeout=2.0)
        if exceeded.is_set():
            raise InvalidRequestError(
                "chart render failed: worker exceeded output limit",
                hint="simplify the chart or aggregate the data first",
            )
    finally:
        _WORKER_SEM.release()

    stdout = bytes(stdout_buf)
    err_text = stderr_buf.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise _map_worker_error(proc.returncode, err_text)
    if not stdout.startswith(PNG_SIGNATURE):
        raise InvalidRequestError(
            "chart render failed: worker did not return valid PNG bytes",
            hint="fix the chart spec and retry",
        )
    warnings = [
        line.removeprefix("WARNING:").strip()
        for line in err_text.splitlines()
        if line.startswith("WARNING:")
    ]
    return stdout, warnings


def _run_worker(
    vl_spec: dict[str, Any],
    *,
    width: int = MAX_PNG_WIDTH,
    allow_predicted: bool = True,
    timeout_s: float = RENDER_TIMEOUT_S,
    worker_script: Path | None = None,
    tz: str = "UTC",
) -> bytes:
    png, _ = _run_worker_full(
        vl_spec,
        width=width,
        allow_predicted=allow_predicted,
        timeout_s=timeout_s,
        worker_script=worker_script,
        tz=tz,
    )
    return png


def render_custom(
    spec: CustomChart,
    store: ResultStore,
    *,
    width: int = MAX_PNG_WIDTH,
    _tz: str = "UTC",
) -> RenderedChart:
    """Validate, prepare dates, resolve theme, bind datasets, and render a bound RenderedChart."""
    w = _validate_width(width)
    validate_warnings = validate_custom(spec, store)
    allow_predicted = any(store.card(hid).produced_by == "forecast" for hid in spec.data.values())
    prepared, datasets = custom_prepared(spec, store)
    colour_counts = custom_colour_counts(spec, store)
    light = resolve_theme(
        prepared, "light", datasets=datasets, colour_counts=colour_counts
    )
    light["datasets"] = datasets
    png, render_warnings = _run_worker_full(
        light,
        width=w,
        allow_predicted=allow_predicted,
        tz=_tz,
    )
    return RenderedChart(
        png=png,
        warnings=(*validate_warnings, *render_warnings),
        spec_hash=custom_spec_hash(spec),
        width=w,
    )


def draw_custom(
    spec: CustomChart,
    store: ResultStore,
    *,
    width: int = MAX_PNG_WIDTH,
    _tz: str = "UTC",
) -> bytes:
    """Validate, resolve theme, bind datasets, and render a custom chart PNG in an isolated worker."""
    return render_custom(spec, store, width=width, _tz=_tz).png


def render_png(
    stored: StoredChart,
    store: ResultStore,
    *,
    width: int = MAX_PNG_WIDTH,
) -> Path | bytes:
    """Return cached full-width PNG Path, or render a smaller width to bytes without touching cache."""
    if not isinstance(stored.spec, CustomChart):
        raise InvalidRequestError(
            f"render_png supports only custom charts, got {stored.spec.kind!r}",
            hint="only custom charts have server-rendered PNG files",
        )
    w = _validate_width(width)
    if w < MAX_PNG_WIDTH:
        return draw_custom(stored.spec, store, width=w)
    charts_dir = store._root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    png_path = charts_dir / f"{stored.chart_id}.png"
    if png_path.is_file():
        return png_path
    png_bytes = draw_custom(stored.spec, store, width=MAX_PNG_WIDTH)
    tmp = charts_dir / f"{stored.chart_id}.png.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(png_bytes)
        os.replace(tmp, png_path)
    finally:
        tmp.unlink(missing_ok=True)
    return png_path
