from langchain_core.tools import BaseTool

from analyst.tools.describe import describe
from analyst.tools.draw_chart import draw_chart
from analyst.tools.forecast import forecast
from analyst.tools.make_chart import make_chart
from analyst.tools.make_table import make_table
from analyst.tools.query_metrics import query_metrics
from analyst.tools.read_knowledge import read_knowledge
from analyst.tools.run_python import run_python
from analyst.tools.run_sql import run_sql
from analyst.tools.select_chart_version import select_chart_version

DATA_TOOLS: list[BaseTool] = [
    query_metrics,
    run_sql,
    run_python,
    describe,
    forecast,
    make_chart,
    make_table,
    read_knowledge,
]

#: Analyst-only tools (not on the background worker or helpers).
ANALYST_TOOLS: list[BaseTool] = [*DATA_TOOLS, draw_chart, select_chart_version]

__all__ = [
    "ANALYST_TOOLS",
    "DATA_TOOLS",
    "describe",
    "draw_chart",
    "forecast",
    "make_chart",
    "make_table",
    "query_metrics",
    "read_knowledge",
    "run_python",
    "run_sql",
    "select_chart_version",
]
