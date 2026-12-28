"""Refusals in the compiled-Vega checker that no other test notices.

Each row pins one raise in ``analyst.charts.compiled`` by its exact message and
path, and shows the surrounding spec is otherwise acceptable: the same spec
with only the bad part repaired passes ``check_compiled``.
"""

from __future__ import annotations

from typing import Any

import pytest

from analyst.charts.compiled import check_compiled
from analyst.errors import InvalidRequestError

# A theme colour, so repaired colour entries stay inside the Survey Sheet palette.
_THEME_BLUE = "#2f6fa8"


def _signal(**fields: Any) -> dict:
    return {"signals": [{"name": "s", **fields}]}


def _event(events: Any) -> dict:
    return _signal(on=[{"events": events, "update": "1"}])


def _mark(prop: str, entry: Any) -> dict:
    return {"marks": [{"type": "rect", "encode": {"update": {prop: entry}}}]}


def _mark_encode(encode: Any) -> dict:
    return {"marks": [{"type": "rect", "encode": encode}]}


def _dataset(**fields: Any) -> dict:
    return {"data": [{"name": "main", "values": [{"a": 1}], **fields}]}


def _transform(tx: Any) -> dict:
    return _dataset(transform=[tx])


_FORMULA = {"type": "formula", "expr": "1", "as": "b"}

# (name, bad spec, same spec with the bad part repaired, path, message from the raise)
_ROWS: list[tuple[str, Any, Any, str, str]] = [
    # expression tokenizer
    (
        "unterminated string at end of expression",
        _signal(update="'abc\\"),
        _signal(update="'abc'"),
        "signals[0].update",
        "unterminated string literal in expression",
    ),
    (
        "string with no closing quote",
        _signal(update="'abc"),
        _signal(update="'abc'"),
        "signals[0].update",
        "unterminated string literal in expression",
    ),
    (
        "exponent with no digits",
        _signal(update="1e"),
        _signal(update="1"),
        "signals[0].update",
        "malformed number literal in expression",
    ),
    # expression brackets and members
    (
        "bracket never closed",
        {"signals": [{"name": "s", "value": [0, 1], "update": "s[0"}]},
        {"signals": [{"name": "s", "value": [0, 1], "update": "s[0]"}]},
        "signals[0].update",
        "computed bracket access is not allowed",
    ),
    (
        "bracket key is an identifier",
        _signal(update="item[a]"),
        _signal(update="datum.value[0]"),
        "signals[0].update",
        "computed bracket access is not allowed",
    ),
    (
        "bracket index is not an integer",
        _signal(update="item[1.5]"),
        _signal(update="datum.value[0]"),
        "signals[0].update",
        "disallowed bracket index '1.5'",
    ),
    (
        "numeric bracket on an arbitrary member",
        {"signals": [{"name": "s", "value": [0, 1], "update": "item[0]"}]},
        {"signals": [{"name": "s", "value": [0, 1], "update": "s[0]"}]},
        "signals[0].update",
        "computed bracket access is not allowed",
    ),
    (
        "bracket string names a forbidden member",
        _signal(update="item['view']"),
        _signal(update="item['x']"),
        "signals[0].update",
        "disallowed member 'view'",
    ),
    (
        "datum dot names a forbidden member",
        _signal(update="datum.constructor"),
        _signal(update="datum.y"),
        "signals[0].update",
        "disallowed member '.constructor'",
    ),
    (
        "dot names a forbidden member",
        _signal(update="item.context"),
        _signal(update="item.x"),
        "signals[0].update",
        "disallowed member '.context'",
    ),
    (
        "bracket string is not on the allowlist",
        _signal(update="item['nope']"),
        _signal(update="item['x']"),
        "signals[0].update",
        "disallowed bracket key 'nope'",
    ),
    # event stream string syntax
    (
        "bare @ with no mark name",
        _event("@:click"),
        _event("@mark:click"),
        "signals[0].on[0].events",
        "invalid '@' selector in event stream",
    ),
    (
        "filter bracket never closed",
        _event("click[datum.a > 1"),
        _event("click[datum.a > 1]"),
        "signals[0].on[0].events",
        "unterminated event filter bracket",
    ),
    # event stream object shape
    (
        "event stream is a number",
        _event(5),
        _event("click"),
        "signals[0].on[0].events",
        "event stream must be a string, list, or object",
    ),
    (
        "event filter list holds a number",
        _event({"type": "click", "filter": [5]}),
        _event({"type": "click", "filter": ["datum.a > 1"]}),
        "signals[0].on[0].events.filter[0]",
        "event filter entry must be a string",
    ),
    (
        "event filter is a number",
        _event({"type": "click", "filter": 5}),
        _event({"type": "click", "filter": "datum.a > 1"}),
        "signals[0].on[0].events.filter",
        "event filter must be a string or list of strings",
    ),
    (
        "event signal is a number",
        _event({"signal": 5}),
        _event({"signal": "datum.a"}),
        "signals[0].on[0].events.signal",
        "event signal must be a string",
    ),
    (
        "event type is not a plain name",
        _event({"type": "cli ck"}),
        _event({"type": "click"}),
        "signals[0].on[0].events.type",
        "disallowed type value 'cli ck'",
    ),
    (
        "event scale is not a plain name",
        _event({"scale": "colour scale"}),
        _event({"scale": "colour"}),
        "signals[0].on[0].events.scale",
        "disallowed scale value 'colour scale'",
    ),
    # data format
    (
        "data format is a string",
        _dataset(format="json"),
        _dataset(format={"type": "json"}),
        "data[0].format",
        "data format must be an object",
    ),
    # encode block shape
    (
        "encode block is a string",
        _mark_encode("x"),
        _mark_encode({"update": {"text": {"value": "hi"}}}),
        "marks[0].encode",
        "encode block must be an object",
    ),
    (
        "encode section is a string",
        _mark_encode({"update": "x"}),
        _mark_encode({"update": {"text": {"value": "hi"}}}),
        "marks[0].encode.update",
        "encode section must be an object",
    ),
    (
        "encode entry is a string",
        _mark_encode({"update": {"text": "hi"}}),
        _mark_encode({"update": {"text": {"value": "hi"}}}),
        "marks[0].encode.update.text",
        "encode entry must be an object",
    ),
    (
        "encode signal is a number",
        _mark_encode({"update": {"text": {"signal": 5}}}),
        _mark_encode({"update": {"text": {"signal": "datum.a"}}}),
        "marks[0].encode.update.text.signal",
        "signal must be a string",
    ),
    (
        "encode test is a number",
        _mark("text", {"test": 5, "value": "hi"}),
        _mark("text", {"test": "datum.a > 1", "value": "hi"}),
        "marks[0].encode.update.text.test",
        "test must be a string",
    ),
    # colour encode entries
    (
        "colour test is a number",
        _mark("fill", {"test": 5}),
        _mark("fill", {"test": "datum.a > 1", "value": _THEME_BLUE}),
        "marks[0].encode.update.fill.test",
        "test must be a string",
    ),
    (
        "colour scale name is not a plain identifier",
        _mark("fill", {"scale": "color scale", "value": "cat-1"}),
        _mark("fill", {"scale": "color", "field": "c"}),
        "marks[0].encode.update.fill.scale",
        "colour scale name must be a plain identifier",
    ),
    (
        "colour field is a number",
        _mark("fill", {"scale": "color", "field": 5}),
        _mark("fill", {"scale": "color", "field": "c"}),
        "marks[0].encode.update.fill.field",
        "colour field must be a string",
    ),
    (
        "colour value is an object",
        _mark("fill", {"scale": "color", "value": {"a": 1}}),
        _mark("fill", {"scale": "color", "value": "cat-1"}),
        "marks[0].encode.update.fill.value",
        "disallowed colour object value",
    ),
    (
        "colour signal is a number",
        _mark("fill", {"scale": "color", "signal": 5}),
        _mark("fill", {"scale": "color", "signal": "datetime(2025, 0, 1)"}),
        "marks[0].encode.update.fill.signal",
        "colour signal must be a string",
    ),
    (
        "colour scale entry has no field, value, or signal",
        _mark("fill", {"scale": "color"}),
        _mark("fill", {"scale": "color", "field": "c"}),
        "marks[0].encode.update.fill",
        "colour scale entry must specify field, value, or DateTime signal",
    ),
    # config
    (
        "config is a string",
        {"config": "theme"},
        {"config": {}},
        "config",
        "config must be an object",
    ),
    (
        "config range entry is not a list",
        {"config": {"range": {"category": "blues"}}},
        {"config": {"range": {"category": [_THEME_BLUE]}}},
        "config.range.category",
        "config range 'category' must be a list of theme colours",
    ),
    # nested transform-ish values (scales, axes, legends, title, layout)
    (
        "scale domain expr is a number",
        {"scales": [{"name": "y", "domain": {"expr": 5}}]},
        {"scales": [{"name": "y", "domain": {"expr": "1"}}]},
        "scales[0].domain.expr",
        "expr must be a string",
    ),
    (
        "scale domain signal is a number",
        {"scales": [{"name": "y", "domain": {"signal": 5}}]},
        {"scales": [{"name": "y", "domain": {"signal": "1"}}]},
        "scales[0].domain.signal",
        "signal must be a string",
    ),
    # signals
    (
        "signals is an object",
        {"signals": {"name": "s"}},
        {"signals": []},
        "signals",
        "signals must be a list",
    ),
    (
        "signal entry is a string",
        {"signals": ["x"]},
        _signal(value=1),
        "signals[0]",
        "signal entry must be an object",
    ),
    (
        "signal name is not a plain identifier",
        {"signals": [{"name": "1bad"}]},
        _signal(value=1),
        "signals[0].name",
        "invalid signal name '1bad'",
    ),
    (
        "signal update is a number",
        _signal(update=5),
        _signal(update="1"),
        "signals[0].update",
        "signal update must be a string",
    ),
    (
        "signal on is an object",
        _signal(on={"update": "1"}),
        _signal(on=[{"update": "1"}]),
        "signals[0].on",
        "signal on must be a list",
    ),
    (
        "signal trigger is a string",
        _signal(on=["x"]),
        _signal(on=[{"update": "1"}]),
        "signals[0].on[0]",
        "signal trigger must be an object",
    ),
    (
        "signal trigger update is a number",
        _signal(on=[{"update": 5}]),
        _signal(on=[{"update": "1"}]),
        "signals[0].on[0].update",
        "signal trigger update must be a string",
    ),
    # data and transforms
    (
        "data is an object",
        {"data": {"name": "main"}},
        _dataset(),
        "data",
        "data must be a list",
    ),
    (
        "transform is an object",
        _dataset(transform={"type": "formula", "expr": "1", "as": "b"}),
        _dataset(transform=[_FORMULA]),
        "data[0].transform",
        "transform must be a list",
    ),
    (
        "transform entry is a string",
        _dataset(transform=["x"]),
        _dataset(transform=[_FORMULA]),
        "data[0].transform[0]",
        "transform must be an object",
    ),
    (
        "transform expr is a number",
        _dataset(transform=[{"type": "formula", "expr": 5, "as": "b"}]),
        _dataset(transform=[_FORMULA]),
        "data[0].transform[0].expr",
        "expr must be a string",
    ),
    (
        "transform signal is a number",
        _dataset(transform=[{"type": "extent", "field": "y", "signal": 5}]),
        _dataset(transform=[{"type": "extent", "field": "y", "signal": "extent_y"}]),
        "data[0].transform[0].signal",
        "signal must be a string",
    ),
    # scales, axes, legends, title, layout, marks
    (
        "scales is an object",
        {"scales": {"name": "y"}},
        {"scales": [{"name": "y", "domain": [0, 1]}]},
        "scales",
        "scales must be a list",
    ),
    (
        "scale entry is a string",
        {"scales": ["y"]},
        {"scales": [{"name": "y", "domain": [0, 1]}]},
        "scales[0]",
        "scale must be an object",
    ),
    (
        "axes is an object",
        {"axes": {"scale": "x"}},
        {"axes": [{"scale": "x", "orient": "bottom"}]},
        "axes",
        "axes must be a list",
    ),
    (
        "axis entry is a string",
        {"axes": ["x"]},
        {"axes": [{"scale": "x", "orient": "bottom"}]},
        "axes[0]",
        "axis must be an object",
    ),
    (
        "legends is an object",
        {"legends": {"fill": "color"}},
        {"legends": [{"fill": "color"}]},
        "legends",
        "legends must be a list",
    ),
    (
        "legend entry is a string",
        {"legends": ["color"]},
        {"legends": [{"fill": "color"}]},
        "legends[0]",
        "legend must be an object",
    ),
    (
        "legend scale reference is not a plain identifier",
        {"legends": [{"fill": "color scale"}]},
        {"legends": [{"fill": "color"}]},
        "legends[0].fill",
        "legend scale reference must be a plain identifier",
    ),
    (
        "title is a number",
        {"title": 5},
        {"title": "T"},
        "title",
        "title must be a string or object",
    ),
    (
        "layout is a string",
        {"layout": "x"},
        {"layout": {"padding": 0}},
        "layout",
        "layout must be an object",
    ),
    (
        "marks is an object",
        {"marks": {"type": "rect"}},
        {"marks": [{"type": "rect"}]},
        "marks",
        "marks must be a list",
    ),
    (
        "mark entry is a string",
        {"marks": ["rect"]},
        {"marks": [{"type": "rect"}]},
        "marks[0]",
        "mark must be an object",
    ),
]


# Forms from q1_compiled.py, q5.py and q7.py (refused shapes only; good is the repaired spec).
_B = {"$schema": "https://vega.github.io/schema/vega/v6.json", "width": 50, "height": 50}
_S = "join(sequence(3),'-')"
_F = "nosuchfn(1)"
_N = 'x"),sequence(3),range("x'
_NF = 'x"),nosuchfn(1),range("x'
_Z = 's",datum),sequence(3),scale("s'
_ZF = 's",datum),nosuchfn(1),scale("s'


def _txt(sig: Any, **extra: Any) -> dict:
    return {
        **_B,
        "data": [{"name": "m", "values": [{"a": 1, "x y": 2}]}],
        "marks": [{"type": "text", "from": {"data": "m"}, "encode": {"update": {"text": {"signal": sig}}}}],
        **extra,
    }


def _ax(**a: Any) -> dict:
    return {**_B, "scales": [{"name": "x", "domain": [0, 1], "range": "width"}], "axes": [{"scale": "x", "orient": "bottom", "title": "T", **a}]}


def _lg(**a: Any) -> dict:
    return {**_B, "scales": [{"name": "color", "type": "ordinal", "domain": [1], "range": [_THEME_BLUE]}], "legends": [{"fill": "color", **a}]}


def _shape_rows() -> list[tuple[str, Any, Any, str]]:
    rows: list[tuple[str, Any, Any, str]] = []
    # q1_compiled.py
    rows += [
        ("q1 scale name injection (axis title)", {**_B, "scales": [{"name": _N, "domain": [0, 1], "range": "width"}], "axes": [{"scale": _N, "orient": "bottom", "title": "T", "titleAnchor": "start"}]}, _ax(titleAnchor="start"), "plain identifier"),
        ("q1 labelFlush string", _ax(labelFlush=_S), _ax(labelFlush=True), "must be a number"),
        ("q1 axis offset string", _ax(offset=_S), _ax(offset=0), "must be a number"),
        ("q1 axis title offset string", _ax(titlePadding=_S), _ax(titlePadding=0), "must be a number"),
        ("q1 tickSize string", _ax(tickSize=_S), _ax(tickSize=4), "must be a number"),
        ("q1 axis maxExtent string", _ax(maxExtent=_S), _ax(maxExtent=20), "must be a number"),
        ("q1 legend symbolSize string", _lg(symbolSize=_S), _lg(symbolSize=10), "must be a number"),
        ("q1 legend size scale name", {**_B, "scales": [{"name": _Z, "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": _Z}]}, {**_B, "scales": [{"name": "s", "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": "s"}]}, "plain identifier"),
        ("q1 legend symbolStrokeWidth string", _lg(symbolStrokeWidth=_S), _lg(symbolStrokeWidth=1), "must be a number"),
        ("q1 legend labelFontSize string", _lg(labelFontSize=_S), _lg(labelFontSize=11), "must be a number"),
        ("q1 legend gradientLength string", {**_B, "scales": [{"name": "color", "type": "linear", "domain": [0, 1], "range": [_THEME_BLUE, "#663c19"]}], "legends": [{"fill": "color", "gradientLength": _S}]}, {**_B, "scales": [{"name": "color", "type": "linear", "domain": [0, 1], "range": [_THEME_BLUE, "#663c19"]}], "legends": [{"fill": "color", "gradientLength": 120}]}, "must be a number"),
        ("q1 encode mult/offset string", _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "x": {"value": 2, "mult": _S, "offset": "1"}}}}]), _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "x": {"value": 2, "mult": 2, "offset": 1}}}}]), "must be a number"),
        ("q1 encode band string", _txt("1", marks=[{"type": "rect", "encode": {"update": {"x": {"scale": "x", "value": 0, "band": "sequence(3)"}}}}], scales=[{"name": "x", "type": "band", "domain": [0, 1], "range": "width"}]), _txt("1", marks=[{"type": "rect", "encode": {"update": {"x": {"scale": "x", "value": 0, "band": 0.5}}}}], scales=[{"name": "x", "type": "band", "domain": [0, 1], "range": "width"}]), "must be a number"),
        ("q1 encode scale name", _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "x": {"scale": _N, "value": 1}}}}], scales=[{"name": _N, "domain": [0, 1], "range": "width"}]), _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "x": {"scale": "x", "value": 1}}}}], scales=[{"name": "x", "domain": [0, 1], "range": "width"}]), "plain identifier"),
        ("q1 encode field object", _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"field": {"signal": _S}}}}}]), _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"field": "a"}}}}]), "disallowed function"),
        ("q1 encode scale object", _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"scale": {"signal": _S}, "value": 1}}}}]), _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"scale": "x", "field": "a"}}}}], scales=[{"name": "x", "domain": [0, 1], "range": "width"}]), "plain identifier"),
        ("q1 tooltip signal", _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "tooltip": {"signal": _S}}}}]), _txt("1", marks=[{"type": "text", "encode": {"update": {"text": {"value": 2}, "tooltip": {"value": "hi"}}}}]), "disallowed function"),
        ("q1 mark sort expr", _txt("1", marks=[{"type": "text", "sort": {"field": _S}, "encode": {"update": {"text": {"value": 2}}}}]), _txt("1", marks=[{"type": "text", "sort": {"field": 'datum["a"]'}, "encode": {"update": {"text": {"value": 2}}}}]), "disallowed function"),
        ("q1 from facet data", _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "m", "groupby": _S}}}]), _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "m", "groupby": ["a"]}}}]), "groupby"),
        ("q1 datum['constructor']", _txt("datum['constructor']"), _txt("datum['a']"), "disallowed member"),
        ("q1 datum['constructor']['name']", _txt("datum['constructor']['name']"), _txt("datum['a']"), "disallowed member"),
        ("q1 datum[datum.k]", _txt("datum[datum['a']]"), _txt("datum['a']"), "bracket"),
        ("q1 (datum)['constructor']", _txt("(datum)['constructor']"), _txt("(datum)['a']"), "disallowed member"),
        ("q1 [1]['constructor']", _txt("[1]['constructor']"), _txt("[1]"), "disallowed member"),
        ("q1 {a:1}['constructor']", _txt("{a:1}['constructor']"), _txt("{a:1}"), "disallowed member"),
        ("q1 's'['constructor']", _txt("'s'['constructor']"), _txt("'s'"), "disallowed member"),
        ("q1 's'.constructor", _txt("'s'.constructor"), _txt("'s'.length"), "disallowed member"),
        ("q1 datum.constructor", _txt("datum.constructor"), _txt("datum.a"), "disallowed member"),
        ("q1 title anchor", _ax(titleAnchor={"signal": _S}), _ax(titleAnchor="start"), "disallowed function"),
        ("q1 title text signal", {**_B, "title": {"text": {"signal": _S}}}, {**_B, "title": {"text": "T"}}, "disallowed function"),
        ("q1 scale range step", {**_B, "scales": [{"name": "x", "type": "band", "domain": [1], "range": {"step": {"signal": _S}}}]}, {**_B, "scales": [{"name": "x", "type": "band", "domain": [1], "range": {"step": 20}}]}, "disallowed function"),
        ("q1 layout signal", {**_B, "layout": {"padding": {"signal": _S}}, "marks": []}, {**_B, "layout": {"padding": 0}, "marks": []}, "disallowed function"),
        ("q1 autosize signal", {**_B, "autosize": {"signal": _S}}, {**_B, "autosize": {"type": "pad"}}, "disallowed function"),
        ("q1 width signal", {**_B, "width": {"signal": _S}}, {**_B, "width": 50}, "disallowed function"),
        ("q1 padding signal", {**_B, "padding": {"signal": _S}}, {**_B, "padding": 5}, "disallowed function"),
        ("q1 mark clip signal", _txt("1", marks=[{"type": "text", "clip": {"signal": _S}, "encode": {"update": {"text": {"value": 2}}}}]), _txt("1", marks=[{"type": "text", "clip": True, "encode": {"update": {"text": {"value": 2}}}}]), "disallowed function"),
        ("q1 mark interactive signal", _txt("1", marks=[{"type": "text", "interactive": {"signal": _S}}]), _txt("1", marks=[{"type": "text", "interactive": True}]), "disallowed function"),
        ("q1 mark key/aria/role strings", _txt("1", marks=[{"type": "text", "role": "x'||1", "name": "a'b", "key": _S}]), _txt("1", marks=[{"type": "text", "role": "mark", "name": "marks", "key": "a"}]), "mark name"),
        ("q1 mark key expression", _txt("1", marks=[{"type": "text", "key": _S}]), _txt("1", marks=[{"type": "text", "key": "a"}]), "disallowed function"),
        ("q1 signal react/force", _txt("s", signals=[{"name": "s", "value": 1, "react": _S}]), _txt("s", signals=[{"name": "s", "value": 1, "react": True}]), "boolean"),
    ]
    # q5.py forms (nosuchfn strings)
    rows += [
        ("q5 scale name, axis title", {**_B, "scales": [{"name": _NF, "domain": [0, 1], "range": "width"}], "axes": [{"scale": _NF, "orient": "bottom", "title": "T"}]}, _ax(), "plain identifier"),
        ("q5 labelFlush", _ax(labelFlush=_F), _ax(labelFlush=True), "must be a number"),
        ("q5 offset", _ax(offset=_F), _ax(offset=0), "must be a number"),
        ("q5 titlePadding", _ax(titlePadding=_F), _ax(titlePadding=0), "must be a number"),
        ("q5 labelBound", _ax(labelBound=_F), _ax(labelBound=True), "must be a number"),
        ("q5 symbolSize", _lg(symbolSize=_F), _lg(symbolSize=10), "must be a number"),
        ("q5 labelFontSize", _lg(labelFontSize=_F), _lg(labelFontSize=11), "must be a number"),
        ("q5 symbolStrokeWidth", _lg(symbolStrokeWidth=_F), _lg(symbolStrokeWidth=1), "must be a number"),
        ("q5 legend size scale name", {**_B, "scales": [{"name": _ZF, "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": _ZF}]}, {**_B, "scales": [{"name": "s", "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": "s"}]}, "plain identifier"),
        ("q5 autosize signal", {**_B, "autosize": {"signal": _F}}, {**_B, "autosize": {"type": "pad"}}, "disallowed function"),
        ("q5 width signal", {**_B, "width": {"signal": _F}}, {**_B, "width": 50}, "disallowed function"),
        ("q5 padding signal", {**_B, "padding": {"signal": _F}}, {**_B, "padding": 5}, "disallowed function"),
        ("q5 clip signal", {**_B, "marks": [{"type": "text", "clip": {"signal": _F}}]}, {**_B, "marks": [{"type": "text", "clip": True}]}, "disallowed function"),
        ("q5 interactive signal", {**_B, "marks": [{"type": "text", "interactive": {"signal": _F}}]}, {**_B, "marks": [{"type": "text", "interactive": True}]}, "disallowed function"),
        ("q5 encode field signal", {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"field": {"signal": _F}}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"field": "a"}}}}]}, "disallowed function"),
        ("q5 encode scale signal", {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"scale": {"signal": _F}, "value": 1}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"scale": "x", "field": "a"}}}}]}, "plain identifier"),
        ("q5 encode mult", {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "mult": _F}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "mult": 1}}}}]}, "must be a number"),
        ("q5 encode value object mult signal", {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "mult": {"signal": _F}}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "mult": 1}}}}]}, "disallowed function"),
        ("q5 encode offset signal", {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "offset": {"signal": _F}}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"x": {"value": 1, "offset": 0}}}}]}, "disallowed function"),
        ("q5 legend grid", {**_B, "scales": [{"name": "x", "type": "band", "domain": [0, 1], "range": "width"}], "marks": [{"type": "rect", "encode": {"update": {"x": {"scale": "x", "value": 0, "band": _F}}}}]}, {**_B, "scales": [{"name": "x", "type": "band", "domain": [0, 1], "range": "width"}], "marks": [{"type": "rect", "encode": {"update": {"x": {"scale": "x", "value": 0, "band": 0.5}}}}]}, "must be a number"),
    ]
    # q7.py compiled forms (length(sequence(3)))
    _L = "length(sequence(3))"
    rows += [
        ("q7 encode mult signal", {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"value": "q"}, "x": {"value": 1, "mult": {"signal": _L}}}}}]}, {**_B, "marks": [{"type": "text", "encode": {"update": {"text": {"value": "q"}, "x": {"value": 1, "mult": 1}}}}]}, "disallowed function"),
        ("q7 raw VL width signal", {**_B, "width": {"signal": _L}}, {**_B, "width": 50}, "disallowed function"),
        ("q7 raw VL padding signal", {**_B, "padding": {"signal": _L}}, {**_B, "padding": 5}, "disallowed function"),
        ("q7 raw VL legend labelFontSize", {**_B, "legends": [{"fill": "color", "labelFontSize": _L}], "scales": [{"name": "color", "type": "ordinal", "domain": [1], "range": [_THEME_BLUE]}]}, {**_B, "legends": [{"fill": "color", "labelFontSize": 11}], "scales": [{"name": "color", "type": "ordinal", "domain": [1], "range": [_THEME_BLUE]}]}, "must be a number"),
        ("q7 raw VL legend symbolSize", {**_B, "legends": [{"fill": "color", "symbolSize": _L}], "scales": [{"name": "color", "type": "ordinal", "domain": [1], "range": [_THEME_BLUE]}]}, {**_B, "legends": [{"fill": "color", "symbolSize": 10}], "scales": [{"name": "color", "type": "ordinal", "domain": [1], "range": [_THEME_BLUE]}]}, "must be a number"),
        # N1: .start/.stop/.step only on a bin transform's own signal.
        ("n1 start on a non-bin signal", _txt("s", signals=[{"name": "s", "value": 1, "update": "s.start"}]), _txt("s", signals=[{"name": "s", "value": 1, "update": "s"}]), "disallowed member '.start'"),
        # N1: a selection bracket key is any column except forbidden / internal names.
        ("n1 selection forbidden bracket key", _txt("(item().isVoronoi ? datum.datum : datum)['__secret']"), _txt("(item().isVoronoi ? datum.datum : datum)['c']"), "disallowed member '__secret'"),
    ]
    return rows


_SHAPE_ROWS = _shape_rows()
_SHAPE_NAMES = [row[0] for row in _SHAPE_ROWS]


@pytest.mark.parametrize(("bad", "good", "word"), [row[1:] for row in _SHAPE_ROWS], ids=_SHAPE_NAMES)
def test_check_compiled_refuses_compiled_expression_shapes(bad, good, word):
    check_compiled(good)
    with pytest.raises(InvalidRequestError) as exc:
        check_compiled(bad)
    assert exc.value.message.startswith("compiled ")
    assert word in exc.value.message, exc.value.message
    assert exc.value.hint


_ROUND6_ROWS: list[tuple[str, Any, Any, str, str]] = [
    (
        "r6 scale declaration name must be a plain identifier",
        {**_B, "scales": [{"name": "bad name", "domain": [0, 1], "range": "width"}]},
        _ax(),
        "scales[0].name",
        "scale name 'bad name' must be a plain identifier",
    ),
    (
        "r6 legend scale reference must be a plain identifier",
        {**_B, "scales": [{"name": "sz", "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": "bad scale"}]},
        {**_B, "scales": [{"name": "sz", "type": "linear", "domain": [0, 1], "range": [0, 9]}], "legends": [{"size": "sz"}]},
        "legends[0].size",
        "legend scale reference must be a plain identifier",
    ),
    (
        "r6 mark transform must be a list",
        _txt("1", marks=[{"type": "text", "transform": "voronoi", "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "transform": [], "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].transform",
        "mark transform must be a list",
    ),
    (
        "r6 mark transform must be an object",
        _txt("1", marks=[{"type": "text", "transform": ["voronoi"], "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "transform": [], "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].transform[0]",
        "mark transform must be an object",
    ),
    (
        "r6 mark transform type must be voronoi",
        _txt("1", marks=[{"type": "text", "transform": [{"type": "geo"}], "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "transform": [{"type": "voronoi"}], "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].transform[0].type",
        "disallowed mark transform 'geo'",
    ),
    (
        "r6 mark role must be a plain identifier",
        _txt("1", marks=[{"type": "text", "role": "bad role", "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "role": "mark", "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].role",
        "mark role must be a plain identifier",
    ),
    (
        "r6 mark key must be a field name or expression string",
        _txt("1", marks=[{"type": "text", "key": 5, "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "key": "a", "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].key",
        "mark key must be a field name or expression string",
    ),
    (
        "r6 mark from must be an object",
        _txt("1", marks=[{"type": "text", "from": "m", "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "from": {"data": "m"}, "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].from",
        "mark from must be an object",
    ),
    (
        "r6 mark facet source must be an object",
        _txt("1", marks=[{"type": "group", "from": {"facet": "m"}}]),
        _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "m", "groupby": ["a"]}}}]),
        "marks[0].from.facet",
        "mark facet source must be an object",
    ),
    (
        "r6 mark facet name must be a plain identifier",
        _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "bad name", "data": "m", "groupby": ["a"]}}}]),
        _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "m", "groupby": ["a"]}}}]),
        "marks[0].from.facet.name",
        "mark facet name must be a plain identifier",
    ),
    (
        "r6 mark facet data must be a plain identifier",
        _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "bad data", "groupby": ["a"]}}}]),
        _txt("1", marks=[{"type": "group", "from": {"facet": {"name": "f", "data": "m", "groupby": ["a"]}}}]),
        "marks[0].from.facet.data",
        "mark facet data must be a plain identifier",
    ),
    (
        "r6 mark sort field must be an expression string",
        _txt("1", marks=[{"type": "text", "sort": {"field": 5}, "encode": {"update": {"text": {"value": 2}}}}]),
        _txt("1", marks=[{"type": "text", "sort": {"field": 'datum["a"]'}, "encode": {"update": {"text": {"value": 2}}}}]),
        "marks[0].sort.field[0]",
        "mark sort field must be an expression string",
    ),
    (
        "r6 numeric value must be a number, boolean, or checked signal",
        _ax(labelFlush="1"),
        _ax(labelFlush=1),
        "axes[0].labelFlush",
        "'labelFlush' must be a number, a boolean, or a checked signal",
    ),
    (
        "r6 general walk signal must be a string",
        {**_B, "width": {"signal": 5}},
        {**_B, "width": {"signal": "width"}},
        "width.signal",
        "signal must be a string",
    ),
    (
        "r6 general walk expr must be a string",
        {**_B, "width": {"expr": 5}},
        {**_B, "width": {"expr": "50"}},
        "width.expr",
        "expr must be a string",
    ),
    (
        "r6 general walk scale reference must be a plain identifier",
        {**_B, "scales": [{"name": "x", "domain": [0, 1], "range": "width"}], "axes": [{"scale": "bad scale", "orient": "bottom"}]},
        _ax(),
        "axes[0].scale",
        "scale reference must be a plain identifier",
    ),
]


@pytest.mark.parametrize(("bad", "good", "path", "message"), [row[1:] for row in _ROUND6_ROWS], ids=[row[0] for row in _ROUND6_ROWS])
def test_check_compiled_refusal_round6(bad, good, path, message):
    check_compiled(good)
    with pytest.raises(InvalidRequestError) as exc:
        check_compiled(bad)
    assert exc.value.message == f"compiled {path}: {message}"
    assert exc.value.hint


_NAMES = [row[0] for row in _ROWS]


@pytest.mark.parametrize(("bad", "good", "path", "message"), [row[1:] for row in _ROWS], ids=_NAMES)
def test_check_compiled_refusal(bad, good, path, message):
    # The same spec without the bad part is accepted, so only this raise can catch it.
    check_compiled(good)
    with pytest.raises(InvalidRequestError) as exc:
        check_compiled(bad)
    assert exc.value.message == f"compiled {path}: {message}"
    assert exc.value.hint
