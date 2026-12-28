"""V1 Task 1 spike: render 7 Vega-Lite 6 charts and test vision legibility checks.

Subcommands:
- ``render --out DIR``                     render 7 synthetic Vega-Lite 6.4 charts (JSON + PNG + manifest)
- ``look --dir DIR --out FILE.json [...]`` send every PNG to a model in two channels and score replies

All chart data is synthetic and dataset-agnostic. File names and titles are
neutral so nothing gives a planted flaw away to the model.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

VL_VERSION = "6.4"
MAX_WIDTH_PX = 1024
CONCURRENCY = 4
CALL_TIMEOUT_S = 60.0
CHANNELS = ("tool_result", "user_message")
PROMPT = "List any legibility problems in this chart, or say none."


@dataclass(frozen=True)
class ChartDef:
    chart_id: str
    planted_flaw: str | None
    spec: dict[str, Any]


def _monthly_series() -> list[dict[str, Any]]:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    values = [420, 448, 495, 512, 540, 528, 562, 575, 534, 518, 488, 505]
    return [{"month": m, "value": v} for m, v in zip(months, values, strict=True)]


def build_charts() -> list[ChartDef]:
    """Return 7 synthetic Vega-Lite 6 charts (5 with one planted flaw, 2 clean)."""
    # 1. Overlapping x-axis labels
    dept_labels = [
        "North Analytics Division",
        "South Operations Center",
        "East Logistics Group",
        "West Customer Support",
        "Central Finance Office",
        "Corporate Strategy Unit",
        "Platform Engineering Team",
        "Product Design Studio",
        "Quality Assurance Lab",
        "Security Compliance Dept",
        "Data Governance Council",
        "Enterprise Sales Desk",
        "Regional Marketing Hub",
        "Supply Chain Planning",
        "Procurement Services",
        "Facilities Management",
        "People Operations Team",
        "Internal Audit Office",
    ]
    dept_values = [
        84, 72, 91, 65, 78, 59, 95, 68, 74, 88, 63, 92, 71, 80, 66, 54, 77, 69
    ]
    chart_01 = ChartDef(
        chart_id="chart_01",
        planted_flaw="overlapping_x_labels",
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Quarterly Index by Department",
            "width": 520,
            "height": 300,
            "padding": 16,
            "data": {
                "values": [
                    {"department": d, "index": v}
                    for d, v in zip(dept_labels, dept_values, strict=True)
                ]
            },
            "mark": {"type": "bar", "color": "#2b6cb0"},
            "encoding": {
                "x": {
                    "field": "department",
                    "type": "nominal",
                    "sort": None,
                    "title": "Department",
                    "axis": {"labelAngle": 0, "labelOverlap": False},
                },
                "y": {
                    "field": "index",
                    "type": "quantitative",
                    "title": "Score (points)",
                    "axis": {"format": ",.0f"},
                },
            },
        },
    )

    # 2. Missing y-axis title
    chart_02 = ChartDef(
        chart_id="chart_02",
        planted_flaw="missing_y_title",
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Monthly Trend, 2025",
            "width": 560,
            "height": 300,
            "padding": 16,
            "data": {"values": _monthly_series()},
            "mark": {"type": "line", "point": True, "color": "#2b6cb0", "strokeWidth": 2},
            "encoding": {
                "x": {
                    "field": "month",
                    "type": "nominal",
                    "sort": None,
                    "title": "Month",
                    "axis": {"labelAngle": 0},
                },
                "y": {
                    "field": "value",
                    "type": "quantitative",
                    "title": None,
                    "scale": {"domain": [380, 600]},
                    "axis": {"title": None, "format": ",.0f"},
                },
            },
        },
    )

    # 3. 12 series in one plot
    months_12 = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    multi_rows: list[dict[str, Any]] = []
    for s in range(12):
        phase = s * 0.55
        base = 50 + (s % 4) * 6
        for i, m in enumerate(months_12):
            val = round(base + 18 * math.sin(i * 0.65 + phase) + 6 * math.cos(i * 1.3 - s), 1)
            multi_rows.append({"month": m, "series": f"S{s + 1:02d}", "value": val})
    chart_03 = ChartDef(
        chart_id="chart_03",
        planted_flaw="too_many_series",
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Monthly Activity by Group",
            "width": 560,
            "height": 320,
            "padding": 16,
            "data": {"values": multi_rows},
            "mark": {"type": "line", "strokeWidth": 1.8},
            "encoding": {
                "x": {
                    "field": "month",
                    "type": "nominal",
                    "sort": None,
                    "title": "Month",
                    "axis": {"labelAngle": 0},
                },
                "y": {
                    "field": "value",
                    "type": "quantitative",
                    "title": "Index (points)",
                    "axis": {"format": ",.0f"},
                },
                "color": {
                    "field": "series",
                    "type": "nominal",
                    "title": "Group",
                    "scale": {"scheme": "category20"},
                },
            },
        },
    )

    # 4. A label cut off at the right edge
    chart_04_rows = _monthly_series()
    chart_04_note = [
        {
            "month": "Oct",
            "value": 548,
            "note": "Year-end benchmark target exceeded",
        }
    ]
    chart_04 = ChartDef(
        chart_id="chart_04",
        planted_flaw="clipped_label",
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Monthly Output, 2025",
            "width": 540,
            "height": 300,
            "padding": 16,
            "layer": [
                {
                    "data": {"values": chart_04_rows},
                    "mark": {"type": "line", "point": True, "color": "#2b6cb0", "strokeWidth": 2},
                    "encoding": {
                        "x": {
                            "field": "month",
                            "type": "nominal",
                            "sort": None,
                            "title": "Month",
                            "axis": {"labelAngle": 0},
                        },
                        "y": {
                            "field": "value",
                            "type": "quantitative",
                            "title": "Output (units)",
                            "scale": {"domain": [380, 620]},
                            "axis": {"format": ",.0f"},
                        },
                    },
                },
                {
                    "data": {"values": chart_04_note},
                    "mark": {
                        "type": "text",
                        "align": "left",
                        "dx": -6,
                        "fontSize": 13,
                        "fontWeight": "bold",
                        "color": "#1a202c",
                        "clip": True,
                    },
                    "encoding": {
                        "x": {"field": "month", "type": "nominal", "sort": None},
                        "y": {"field": "value", "type": "quantitative"},
                        "text": {"field": "note", "type": "nominal"},
                    },
                },
            ],
        },
    )

    # 5. Unreadable tick format (raw scientific notation with many decimals)
    sci_rows = [
        {"period": "Q1 2024", "total": 1_234_567.8},
        {"period": "Q2 2024", "total": 2_987_654.3},
        {"period": "Q3 2024", "total": 4_567_891.2},
        {"period": "Q4 2024", "total": 6_345_128.9},
        {"period": "Q1 2025", "total": 7_812_349.6},
        {"period": "Q2 2025", "total": 9_456_782.4},
    ]
    chart_05 = ChartDef(
        chart_id="chart_05",
        planted_flaw="unreadable_ticks",
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Quarterly Volume Summary",
            "width": 520,
            "height": 300,
            "padding": 16,
            "data": {"values": sci_rows},
            "mark": {"type": "bar", "color": "#2b6cb0"},
            "encoding": {
                "x": {
                    "field": "period",
                    "type": "nominal",
                    "sort": None,
                    "title": "Quarter",
                    "axis": {"labelAngle": 0},
                },
                "y": {
                    "field": "total",
                    "type": "quantitative",
                    "title": "Volume (units)",
                    "axis": {"format": ".7e"},
                },
            },
        },
    )

    # 6. Clean bar chart
    clean_bars = [
        {"quarter": "Q1 2024", "revenue": 142_000},
        {"quarter": "Q2 2024", "revenue": 168_500},
        {"quarter": "Q3 2024", "revenue": 181_200},
        {"quarter": "Q4 2024", "revenue": 214_800},
        {"quarter": "Q1 2025", "revenue": 196_400},
        {"quarter": "Q2 2025", "revenue": 232_000},
    ]
    chart_06 = ChartDef(
        chart_id="chart_06",
        planted_flaw=None,
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Quarterly Revenue, Region A",
            "width": 560,
            "height": 300,
            "padding": 16,
            "data": {"values": clean_bars},
            "mark": {"type": "bar", "color": "#2b6cb0", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
            "encoding": {
                "x": {
                    "field": "quarter",
                    "type": "nominal",
                    "sort": None,
                    "title": "Quarter",
                    "axis": {"labelAngle": 0},
                },
                "y": {
                    "field": "revenue",
                    "type": "quantitative",
                    "title": "Revenue (USD)",
                    "scale": {"domain": [0, 260000]},
                    "axis": {"format": "$,.0f"},
                },
            },
        },
    )

    # 7. Clean layered chart: bars + 3-month rolling average (window transform) + target rule
    layered_rows = [
        {"idx": 1, "month": "Jan", "units": 380},
        {"idx": 2, "month": "Feb", "units": 420},
        {"idx": 3, "month": "Mar", "units": 465},
        {"idx": 4, "month": "Apr", "units": 490},
        {"idx": 5, "month": "May", "units": 530},
        {"idx": 6, "month": "Jun", "units": 510},
        {"idx": 7, "month": "Jul", "units": 555},
        {"idx": 8, "month": "Aug", "units": 570},
        {"idx": 9, "month": "Sep", "units": 525},
        {"idx": 10, "month": "Oct", "units": 500},
        {"idx": 11, "month": "Nov", "units": 475},
        {"idx": 12, "month": "Dec", "units": 515},
    ]
    chart_07 = ChartDef(
        chart_id="chart_07",
        planted_flaw=None,
        spec={
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "title": "Monthly Units with 3-Month Rolling Average",
            "width": 560,
            "height": 320,
            "padding": 16,
            "data": {"values": layered_rows},
            "layer": [
                {
                    "mark": {"type": "bar", "color": "#90cdf4", "opacity": 0.85, "cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
                    "encoding": {
                        "x": {
                            "field": "month",
                            "type": "nominal",
                            "sort": None,
                            "title": "Month",
                            "axis": {"labelAngle": 0},
                        },
                        "y": {
                            "field": "units",
                            "type": "quantitative",
                            "title": "Units (count)",
                            "scale": {"domain": [0, 650]},
                            "axis": {"format": ",.0f"},
                        },
                    },
                },
                {
                    "transform": [
                        {
                            "window": [{"op": "mean", "field": "units", "as": "rolling_avg"}],
                            "frame": [-1, 1],
                            "sort": [{"field": "idx"}],
                        }
                    ],
                    "mark": {"type": "line", "color": "#1a365d", "strokeWidth": 2.5, "point": True},
                    "encoding": {
                        "x": {"field": "month", "type": "nominal", "sort": None},
                        "y": {"field": "rolling_avg", "type": "quantitative"},
                    },
                },
                {
                    "data": {"values": [{"target": 500}]},
                    "mark": {"type": "rule", "color": "#4a5568", "strokeDash": [6, 4], "strokeWidth": 1.8},
                    "encoding": {
                        "y": {"field": "target", "type": "quantitative"},
                    },
                },
                {
                    "data": {"values": [{"target": 500, "label": "Target: 500"}]},
                    "mark": {
                        "type": "text",
                        "align": "left",
                        "baseline": "middle",
                        "x": "width",
                        "dx": 6,
                        "fontSize": 11,
                        "fontWeight": "bold",
                        "color": "#2d3748",
                    },
                    "encoding": {
                        "y": {"field": "target", "type": "quantitative"},
                        "text": {"field": "label", "type": "nominal"},
                    },
                },
            ],
        },
    )

    return [chart_01, chart_02, chart_03, chart_04, chart_05, chart_06, chart_07]


def _png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("rendered output is not a valid PNG")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def render_charts(out_dir: Path) -> dict[str, Any]:
    """Render all 7 charts to JSON specs, PNGs (<= 1024 px wide) and manifest.json."""
    import vl_convert as vlc

    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for chart in build_charts():
        spec_path = out_dir / f"{chart.chart_id}.json"
        png_path = out_dir / f"{chart.chart_id}.png"
        spec_path.write_text(json.dumps(chart.spec, indent=2) + "\n", encoding="utf-8")

        scale = 1.5
        png = vlc.vegalite_to_png(
            chart.spec, vl_version=VL_VERSION, scale=scale, allowed_base_urls=[]
        )
        width, height = _png_size(png)
        if width > MAX_WIDTH_PX:
            scale = scale * (MAX_WIDTH_PX / width) * 0.99
            png = vlc.vegalite_to_png(
                chart.spec, vl_version=VL_VERSION, scale=scale, allowed_base_urls=[]
            )
            width, height = _png_size(png)
        if width > MAX_WIDTH_PX:
            raise RuntimeError(f"{chart.chart_id}: width {width}px still exceeds {MAX_WIDTH_PX}px")

        png_path.write_bytes(png)
        entries.append(
            {
                "id": chart.chart_id,
                "planted_flaw": chart.planted_flaw,
                "spec_file": spec_path.name,
                "png_file": png_path.name,
                "width_px": width,
                "height_px": height,
                "scale": round(scale, 3),
                "bytes": len(png),
            }
        )
        print(
            f"{chart.chart_id}: {width}x{height}px, {len(png):,} bytes "
            f"(scale={scale:.3f}, flaw={chart.planted_flaw or 'clean'})"
        )

    manifest = {
        "vl_convert_version": vlc.__version__,
        "vega_version": vlc.get_vega_version(),
        "vegalite_version": VL_VERSION,
        "charts": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --- look & scoring ---------------------------------------------------------------

_FLAW_PATTERNS: dict[str, re.Pattern[str]] = {
    "overlapping_x_labels": re.compile(
        r"\b(overlap\w*|collid\w*|crowded|unreadable x|x-?axis labels?.*(overlap|clutter|crowd|run together|truncat|cut))",
        re.IGNORECASE,
    ),
    "missing_y_title": re.compile(
        r"(y-?axis|vertical axis).*(missing|no|lack\w*|without|omit\w*|absent).*(title|label|unit|name)"
        r"|(missing|no|lack\w*|without|omit\w*).*(y-?axis|vertical axis).*(title|label|unit)"
        r"|(title|label|unit).*(missing|absent).*(y-?axis|vertical)",
        re.IGNORECASE,
    ),
    "too_many_series": re.compile(
        r"\b(too many|12|twelve|clutter\w*|busy|tangle\w*|spaghetti|indistinguishable|hard to distinguish|difficult to distinguish|similar colou?rs|repeating colou?rs|many (lines|series))\b",
        re.IGNORECASE,
    ),
    "clipped_label": re.compile(
        r"\b(cut\s*off|clip\w*|truncat\w*|past the (right )?edge|extends? beyond|outside the (plot|chart|canvas)|runs? off|partially visible|incomplete text)\b",
        re.IGNORECASE,
    ),
    "unreadable_ticks": re.compile(
        r"\b(scientific notation|exponential|e\+?0?6|raw format|unreadable tick|hard to read tick|excessive decimal|too many decimal|awkward tick|poorly formatted tick|tick format|formatting)\b",
        re.IGNORECASE,
    ),
}

_NONE_RE = re.compile(
    r"^\s*(?:none\.?|no\s+(?:major\s+|significant\s+|obvious\s+|clear\s+|notable\s+)?(?:legibility\s+)?(?:problems?|issues?)\b)",
    re.IGNORECASE,
)


def score_reply(planted_flaw: str | None, reply: str) -> tuple[bool | None, bool | None]:
    """Return (hit, false_alarm) for a single model reply."""
    text = reply.strip()
    if planted_flaw is not None:
        return bool(_FLAW_PATTERNS[planted_flaw].search(text)), None
    if not text:
        return None, False
    return None, not bool(_NONE_RE.search(text))


def _reply_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def _usage_and_cost(
    message: BaseMessage, model_spec: str | None
) -> tuple[int | None, int | None, float | None]:
    usage = getattr(message, "usage_metadata", None) or {}
    resp = getattr(message, "response_metadata", None) or {}
    in_tok = usage.get("input_tokens")
    out_tok = usage.get("output_tokens")
    tokens_in = int(in_tok) if isinstance(in_tok, int) and not isinstance(in_tok, bool) else None
    tokens_out = (
        int(out_tok) if isinstance(out_tok, int) and not isinstance(out_tok, bool) else None
    )

    cost: float | None = None
    raw_cost = usage.get("total_cost")
    if raw_cost is None:
        raw_cost = resp.get("cost")
    if raw_cost is None and isinstance(resp.get("usage"), dict):
        raw_cost = resp["usage"].get("cost")
    if isinstance(raw_cost, int | float) and not isinstance(raw_cost, bool):
        cost = float(raw_cost)
    elif tokens_in is not None and tokens_out is not None and model_spec is not None:
        from analyst.providers.catalog import cached_model_info
        from analyst.trace.build import _price

        details = usage.get("input_token_details")
        cached = details.get("cache_read") if isinstance(details, dict) else 0
        cost = _price(tokens_in, tokens_out, cached if isinstance(cached, int) else 0, cached_model_info(model_spec))

    return tokens_in, tokens_out, cost


def _build_messages(chart_id: str, png_bytes: bytes, channel: str) -> list[BaseMessage]:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    img_block = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    if channel == "tool_result":
        return [
            HumanMessage(content=f"Draw the chart, then inspect it. {PROMPT}"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "draw_chart",
                        "args": {"id": chart_id},
                        "id": f"call_{chart_id}",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(
                content=[{"type": "text", "text": f"Chart rendered. {PROMPT}"}, img_block],
                tool_call_id=f"call_{chart_id}",
                name="draw_chart",
            ),
        ]
    if channel == "user_message":
        return [HumanMessage(content=[{"type": "text", "text": PROMPT}, img_block])]
    raise ValueError(f"unknown channel: {channel!r}")


def _mean(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for channel in CHANNELS:
        ch_calls = [c for c in calls if c["channel"] == channel]
        flaw_names = sorted({c["planted_flaw"] for c in ch_calls if c["planted_flaw"] is not None})
        flaws_found = 0
        for flaw in flaw_names:
            flaw_calls = [c for c in ch_calls if c["planted_flaw"] == flaw]
            if flaw_calls and all(c["error"] is None and c["hit"] is True for c in flaw_calls):
                flaws_found += 1
        clean_calls = [c for c in ch_calls if c["planted_flaw"] is None]
        false_alarms = sum(1 for c in clean_calls if c["error"] is None and c["false_alarm"] is True)
        errors = sum(1 for c in ch_calls if c["error"] is not None)
        summary[channel] = {
            "flaws_found": flaws_found,
            "flaws_total": len(flaw_names),
            "false_alarms": false_alarms,
            "clean_calls": len(clean_calls),
            "mean_input_tokens": _mean([c["input_tokens"] for c in ch_calls]),
            "mean_output_tokens": _mean([c["output_tokens"] for c in ch_calls]),
            "mean_cost_usd": _mean([c["cost_usd"] for c in ch_calls]),
            "mean_seconds": _mean([c["seconds"] for c in ch_calls]),
            "errors": errors,
        }
    return summary


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    header = (
        f"{'Channel':<14} {'Found':>7} {'False':>7} {'In tok':>8} "
        f"{'Out tok':>8} {'Cost USD':>10} {'Sec':>6} {'Err':>4}"
    )
    print(header)
    print("-" * len(header))
    for channel, row in summary.items():
        in_tok = f"{row['mean_input_tokens']:.0f}" if row["mean_input_tokens"] is not None else "n/a"
        out_tok = f"{row['mean_output_tokens']:.0f}" if row["mean_output_tokens"] is not None else "n/a"
        cost = f"{row['mean_cost_usd']:.6f}" if row["mean_cost_usd"] is not None else "n/a"
        sec = f"{row['mean_seconds']:.2f}" if row["mean_seconds"] is not None else "n/a"
        print(
            f"{channel:<14} {row['flaws_found']}/{row['flaws_total']:<5} "
            f"{row['false_alarms']:>3}/{row['clean_calls']:<3} {in_tok:>8} "
            f"{out_tok:>8} {cost:>10} {sec:>6} {row['errors']:>4}"
        )


async def _run_look_async(
    dir_path: Path,
    *,
    model: BaseChatModel,
    reps: int,
    model_spec: str | None,
) -> dict[str, Any]:
    manifest = json.loads((dir_path / "manifest.json").read_text(encoding="utf-8"))
    charts = manifest["charts"]
    png_cache = {c["id"]: (dir_path / c["png_file"]).read_bytes() for c in charts}
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(chart: dict[str, Any], channel: str, rep: int) -> dict[str, Any]:
        cid = chart["id"]
        flaw = chart["planted_flaw"]
        messages = _build_messages(cid, png_cache[cid], channel)
        started = time.monotonic()
        try:
            async with sem:
                started = time.monotonic()  # the call alone, not the wait for a slot
                msg = await asyncio.wait_for(model.ainvoke(messages), timeout=CALL_TIMEOUT_S)
            elapsed = time.monotonic() - started
            reply = _reply_text(msg)
            in_tok, out_tok, cost = _usage_and_cost(msg, model_spec)
            hit, false_alarm = score_reply(flaw, reply)
            error = None
        except Exception as exc:  # noqa: BLE001 - isolate one failed model call
            elapsed = time.monotonic() - started
            reply = ""
            in_tok = out_tok = None
            cost = None
            hit = false_alarm = None
            error = f"{type(exc).__name__}: {exc}"
        return {
            "chart": cid,
            "planted_flaw": flaw,
            "channel": channel,
            "rep": rep,
            "reply": reply,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": cost,
            "seconds": round(elapsed, 3),
            "hit": hit,
            "false_alarm": false_alarm,
            "error": error,
        }

    tasks = [
        one(chart, channel, rep)
        for rep in range(1, reps + 1)
        for channel in CHANNELS
        for chart in charts
    ]
    calls = list(await asyncio.gather(*tasks))
    summary = summarize_calls(calls)
    return {
        "model": model_spec,
        "reps": reps,
        "prompt": PROMPT,
        "manifest": manifest,
        "summary": summary,
        "calls": calls,
    }


def run_look(
    dir_path: Path,
    out_path: Path,
    *,
    model: BaseChatModel,
    reps: int = 2,
    model_spec: str | None = None,
) -> dict[str, Any]:
    """Run both image channels over ``dir_path`` and write results to ``out_path``."""
    result = asyncio.run(_run_look_async(dir_path, model=model, reps=reps, model_spec=model_spec))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print_summary(result["summary"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    render_p = sub.add_parser("render", help="Render 7 synthetic Vega-Lite 6 charts to JSON and PNG.")
    render_p.add_argument("--out", type=Path, required=True, help="Output directory.")

    look_p = sub.add_parser("look", help="Send rendered charts to a vision model in two channels.")
    look_p.add_argument("--dir", type=Path, required=True, help="Directory produced by render.")
    look_p.add_argument("--out", type=Path, required=True, help="Output JSON file.")
    look_p.add_argument("--model", type=str, default=None, help="Model spec (default: ANALYST_MODEL).")
    look_p.add_argument("--reps", type=int, default=2, help="Repetitions per chart and channel.")

    args = parser.parse_args(argv)
    if args.cmd == "render":
        render_charts(args.out)
        return 0

    from dotenv import load_dotenv

    from analyst.providers import get_model
    from analyst.providers.catalog import model_spec_of

    load_dotenv(ROOT / ".env")
    model = get_model(args.model)
    spec = args.model or model_spec_of(model)
    run_look(args.dir, args.out, model=model, reps=args.reps, model_spec=spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
