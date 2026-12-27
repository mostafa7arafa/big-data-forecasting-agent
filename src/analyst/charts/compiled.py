"""Pure-Python security checker for compiled Vega 6 specs produced by Vega-Lite."""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from analyst.charts.custom_rules import TIME_TICK_INTERVALS
from analyst.charts.theme import theme_colors
from analyst.errors import InvalidRequestError

# Minimal function allowlist derived strictly from the realistic charts, rule-table sweep, and valid tests.
# Never includes warn, info, debug, open, modify, data-source, setdata, or random functions.
COMPILED_FUNCTIONS: frozenset[str] = frozenset({
    "abs", "bandspace", "bandwidth", "ceil", "clamp", "clampRange",
    "datetime", "domain", "exp", "floor", "format", "group", "if",
    "indexof", "inrange", "invert", "isArray", "isDate", "isFinite", "isNumber",
    "isTuple", "isValid", "item", "join", "length", "log", "lower",
    "max", "min", "panLinear", "pow", "round", "scale", "slice", "span",
    "sqrt", "timeFormat", "timeUnitSpecifier", "toDate", "toNumber",
    "toString", "upper", "vlSelectionIdTest", "vlSelectionResolve",
    "vlSelectionTest", "x", "y", "year", "quarter", "month", "date",
    "day", "hours", "minutes", "seconds", "time", "zoomLinear",
})

COMPILED_BUILTIN_IDENTS: frozenset[str] = frozenset({
    "datum", "item", "event", "parent", "group", "width", "height", "padding",
    "true", "false", "null", "undefined", "NaN", "Infinity",
    "PI", "E", "LN2", "LN10", "LOG2E", "LOG10E", "SQRT1_2", "SQRT2",
    "MAX_VALUE", "MIN_VALUE", "POSITIVE_INFINITY", "NEGATIVE_INFINITY",
    "EPSILON", "MAX_SAFE_INTEGER", "MIN_SAFE_INTEGER",
    "cursor", "x_step", "y_step",
})

_ALLOWED_EVENT_MEMBERS: frozenset[str] = frozenset({"deltaMode", "deltaY", "item", "shiftKey"})
_ALLOWED_STRING_ESCAPES: dict[str, str] = {
    '"': '"',
    "'": "'",
    "\\": "\\",
    "n": "\n",
}
_FORBIDDEN_MEMBERS: frozenset[str] = frozenset({
    "view", "context", "dataflow", "target", "constructor", "prototype",
})
_ALLOWED_NON_DATUM_MEMBERS: frozenset[str] = frozenset({
    "deltaMode", "deltaY", "extent_x", "extent_y", "isVoronoi", "item",
    "length", "mark", "marktype", "name", "role", "shiftKey", "unit", "x", "y",
})
_ALLOWED_NON_DATUM_BRACKET_STRS: frozenset[str] = frozenset({"_vgsid_"}) | _ALLOWED_NON_DATUM_MEMBERS
_ALLOWED_INTERNAL_BRACKET_KEYS: frozenset[str] = frozenset({"__count"})
_SELECTION_BRACKET_TOKENS: tuple[tuple[str, str], ...] = (
    ("OP", "("), ("IDENT", "item"), ("OP", "("), ("OP", ")"), ("OP", "."), ("IDENT", "isVoronoi"),
    ("OP", "?"), ("IDENT", "datum"), ("OP", "."), ("IDENT", "datum"), ("OP", ":"), ("IDENT", "datum"), ("OP", ")"),
)
_ALLOWED_CURSORS: frozenset[str] = frozenset({
    "auto", "default", "pointer", "move", "crosshair", "grab", "grabbing",
    "text", "ew-resize", "ns-resize", "nesw-resize", "nwse-resize",
    "col-resize", "row-resize", "not-allowed", "none",
})
_ALLOWED_EXTRA_COLORS: frozenset[str] = frozenset({"transparent", "none"})
_COLOR_ENCODE_KEYS: frozenset[str] = frozenset({"fill", "stroke", "color"})
_CONFIG_RANGE_NAMES: frozenset[str] = frozenset({
    "category", "ordinal", "ramp", "heatmap", "diverging", "cyclical",
})

# Per-node-kind key allowlists built strictly from Vega-Lite 6.4 output for allowed specs.
_ALLOWED_TOP_KEYS = frozenset({
    "$schema", "autosize", "axes", "background", "config", "data", "description",
    "encode", "height", "layout", "legends", "marks", "padding", "scales",
    "signals", "style", "title", "width",
})
_ALLOWED_SIGNAL_KEYS = frozenset({"description", "name", "on", "react", "update", "value"})
_ALLOWED_SIGNAL_ON_KEYS = frozenset({"events", "force", "update"})
_ALLOWED_DATA_KEYS = frozenset({"name", "source", "transform", "values", "format"})
_ALLOWED_FORMAT_KEYS = frozenset({"type", "parse"})
_ALLOWED_PARSE_TYPES = frozenset({"date", "number", "boolean", "string"})
_ALLOWED_TX_KEYS = frozenset({
    "as", "bandwidth", "cumulative", "default", "extent", "expr", "field",
    "fields", "frame", "from", "groupby", "groupbyResolve", "ignorePeers",
    "key", "maxbins", "maxsteps", "method", "minsteps", "offset", "ops",
    "order", "params", "resolve", "signal", "sort", "start", "step", "steps", "stop",
    "type", "units", "value", "values", "x", "y",
})
_ALLOWED_TX_TYPES = frozenset({
    "aggregate", "bin", "collect", "extent", "filter", "fold", "formula",
    "identifier", "impute", "joinaggregate", "kde", "lookup", "regression",
    "sequence", "stack", "timeunit", "window",
})
_ALLOWED_SCALE_KEYS = frozenset({
    "align", "base", "bins", "clamp", "domain", "domainMax", "domainMid", "domainMin",
    "exponent", "interpolate", "name", "nice", "padding", "paddingInner",
    "paddingOuter", "range", "reverse", "round", "type", "zero",
})
_ALLOWED_AXIS_KEYS = frozenset({
    "aria", "domain", "domainColor", "domainOpacity", "domainWidth", "encode",
    "format", "formatType", "grid", "gridColor", "gridDash", "gridOpacity",
    "gridScale", "gridWidth", "labelAlign", "labelAngle", "labelBaseline",
    "labelBound", "labelColor", "labelFlush", "labelFont", "labelFontSize",
    "labelFontWeight", "labelLimit", "labelOverlap", "labelPadding",
    "labelSeparation", "labels", "maxExtent", "minExtent", "offset", "orient",
    "scale", "tickBand", "tickColor", "tickCount", "tickExtra", "tickMinStep",
    "tickRound", "tickSize", "ticks", "title", "titleAlign", "titleAnchor",
    "titleAngle", "titleBaseline", "titleColor", "titleFont", "titleFontSize",
    "titleFontWeight", "titleLimit", "titlePadding", "values", "zindex",
})
_ALLOWED_LEGEND_KEYS = frozenset({
    "clipHeight", "columnPadding", "columns", "direction", "encode", "fill",
    "format", "formatType", "gradientLength", "gradientStrokeColor",
    "gradientThickness", "labelColor", "labelFont", "labelFontSize",
    "labelFontWeight", "labelLimit", "labelOverlap", "offset", "opacity",
    "orient", "padding", "rowPadding", "shape", "size", "stroke", "strokeDash",
    "strokeWidth", "symbolOpacity", "symbolSize", "symbolStrokeWidth",
    "symbolType", "tickCount", "title", "titleColor", "titleFont",
    "titleFontSize", "titleFontWeight", "titleLimit", "titlePadding",
    "values", "zindex",
})
_ALLOWED_TITLE_KEYS = frozenset({
    "align", "anchor", "baseline", "color", "dx", "dy", "encode", "font",
    "fontSize", "fontWeight", "frame", "limit", "offset", "orient", "style",
    "subtitle", "subtitleColor", "subtitleFont", "subtitleFontSize",
    "subtitleFontWeight", "subtitleLineHeight", "subtitlePadding", "text",
})
_ALLOWED_MARK_KEYS = frozenset({
    "aria", "axes", "clip", "cursor", "data", "description", "encode", "from",
    "interactive", "key", "layout", "legends", "marks", "name", "role", "scales",
    "signals", "sort", "style", "title", "transform", "type",
})
_ALLOWED_MARK_TRANSFORM_KEYS = frozenset({"type", "x", "y", "size", "cellSize", "as", "orient", "signal"})
_ALLOWED_MARK_TYPES = frozenset({
    "arc", "area", "group", "line", "path", "rect", "rule", "shape", "symbol",
    "text", "trail",
})
_ALLOWED_ENCODE_ENTRY_KEYS = frozenset({
    "band", "field", "mult", "offset", "scale", "signal", "test", "value",
})
_ALLOWED_EVENT_KEYS = frozenset({
    "between", "consume", "filter", "markname", "markrole", "marktype",
    "merge", "scale", "signal", "source", "stream", "type",
})
_ALLOWED_LAYOUT_KEYS = frozenset({
    "align", "bounds", "center", "columns", "footerBand", "headerBand",
    "offset", "padding", "titleAnchor", "titleBand",
})
_ALLOWED_CONFIG_TOP_KEYS = frozenset({
    "area", "axis", "background", "bar", "boxplot", "errorband", "errorbar",
    "font", "header", "legend", "line", "mark", "point", "range", "rule",
    "selection", "style", "text", "title", "view",
})
_PLAIN_IDENT_KEYS = ("markname", "marktype", "markrole", "source")

_COLOR_KEY_RE = re.compile(r"(?:^color$|^fill$|^stroke$|^background$|Color$)")
_URL_FUNC_RE = re.compile(r"url\s*\(", re.IGNORECASE)
_PLAIN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLAIN_EVENT_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_FACET_SEQ_NAME_RE = re.compile(r"^(?:.*_)?facet_domain_(?:row|column)$")
_GENERATED_DOMAIN_RE = re.compile(
    r"^(?:(?:concat|layer|child)_\d+_)*(?:column|row|facet)_domain(?:_(?:row|column))?$"
)
_COLOR_SIG_ALLOWED_FUNCS = frozenset({"datetime", "time"})
_LEGEND_SCALE_REF_KEYS = frozenset({
    "fill", "stroke", "size", "shape", "opacity", "strokeDash", "strokeWidth",
    "angle", "theta", "radius",
})
_NUMERIC_KEY_RE = re.compile(
    r"(?:size|width|height|opacity|padding|limit|radius|offset|step|count|angle|length|thickness|spacing|position|index|separation)$",
    re.IGNORECASE,
)
_EXTRA_NUMERIC_KEYS = frozenset({
    "band", "mult", "base", "exponent", "maxbins", "minsteps", "maxsteps", "steps",
    "labelFlush", "labelBound", "minExtent", "maxExtent", "zindex", "columns",
    "bandwidth", "outerRadius", "innerRadius", "cornerRadius", "fontSize",
    "padAngle", "binSpacing", "thickness", "tickMinStep", "start", "stop",
})
_BOOL_KEYS = frozenset({"react", "force", "clip", "interactive"})
_NON_NUMERIC_KEYS = frozenset({"autosize", "resize"})
_ENCODE_ENTRY_KEYS = frozenset({"band", "field", "mult", "offset", "scale", "signal", "test", "value"})


def _is_plain_scale_name(name: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(_PLAIN_NAME_RE.fullmatch(name))
        and name not in _FORBIDDEN_MEMBERS
        and not name.startswith("__")
    )


def _is_encode_entry_container(val: Any) -> bool:
    def one(v: Any) -> bool:
        return (
            isinstance(v, dict)
            and bool(v)
            and set(v) <= _ENCODE_ENTRY_KEYS
        )
    if isinstance(val, dict):
        return one(val) and any(k in val for k in _ENCODE_ENTRY_KEYS)
    if isinstance(val, list) and val:
        return all(one(v) for v in val)
    return False


class _Tok(NamedTuple):
    kind: str  # IDENT, STR, NUM, OP
    val: str


def _fail(path: str, message: str, hint: str) -> InvalidRequestError:
    return InvalidRequestError(f"compiled {path}: {message}", hint=hint)


def _check_no_url_func(text: str, path: str) -> None:
    if _URL_FUNC_RE.search(text):
        raise _fail(path, "string contains disallowed 'url('", "remove external URL references")


def _check_cursor_value(val: Any, path: str) -> None:
    if not isinstance(val, str) or val not in _ALLOWED_CURSORS:
        raise _fail(
            path,
            f"disallowed cursor {val!r}",
            "use only standard CSS cursor keywords as literals",
        )


def _check_keys(obj: dict[str, Any], allowed: frozenset[str], path: str, kind: str) -> None:
    for k in obj:
        if k not in allowed:
            raise _fail(path, f"disallowed {kind} key {k!r}", f"remove unsupported {kind} key")


def _tokenize_compiled(expr: str, path: str) -> list[_Tok]:
    _check_no_url_func(expr, path)
    tokens: list[_Tok] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "`":
            raise _fail(path, "backticks are not allowed in expressions", "remove template literals")
        if ch == ";":
            raise _fail(path, "semicolons are not allowed in expressions", "write a single expression")
        if ch == "\\":
            raise _fail(path, "backslash is not allowed outside strings", "remove escape characters")
        if not ch.isascii():
            raise _fail(path, "non-ASCII character outside string literal", "use plain ASCII expressions")
        if expr.startswith(("//", "/*"), i):
            raise _fail(path, "comments are not allowed in expressions", "remove comments")
        if ch == "/":
            prev = tokens[-1] if tokens else None
            if prev is None or (prev.kind == "OP" and prev.val not in (")", "]")):
                raise _fail(path, "regex literals are not allowed in expressions", "remove regex literals")
            tokens.append(_Tok("OP", "/"))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n:
                c = expr[i]
                if c == "\\":
                    if i + 1 >= n:
                        raise _fail(path, "unterminated string literal in expression", "fix the chart spec")
                    esc = expr[i + 1]
                    if esc not in _ALLOWED_STRING_ESCAPES:
                        raise _fail(path, f"disallowed string escape '\\{esc}'", "use plain string literals")
                    buf.append(_ALLOWED_STRING_ESCAPES[esc])
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                buf.append(c)
                i += 1
            else:
                raise _fail(path, "unterminated string literal in expression", "fix the chart spec")
            sval = "".join(buf)
            _check_no_url_func(sval, path)
            tokens.append(_Tok("STR", sval))
            continue
        if ch.isdigit():
            start = i
            while i < n and expr[i].isdigit():
                i += 1
            if i < n and expr[i] == ".":
                i += 1
                while i < n and expr[i].isdigit():
                    i += 1
            if i < n and expr[i] in ("e", "E"):
                i += 1
                if i < n and expr[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and expr[i].isdigit():
                    i += 1
                if i == exp_start:
                    raise _fail(path, "malformed number literal in expression", "use valid decimal numbers")
            if i < n and (expr[i].isalpha() or expr[i] in ("_", "$")):
                raise _fail(path, f"invalid number literal {expr[start:i + 1]!r}", "separate numbers and identifiers")
            tokens.append(_Tok("NUM", expr[start:i]))
            continue
        if ch.isalpha() or ch in ("_", "$"):
            m = _IDENT_RE.match(expr, i)
            assert m is not None
            tokens.append(_Tok("IDENT", m.group(0)))
            i = m.end()
            continue
        tokens.append(_Tok("OP", ch))
        i += 1
    return tokens


def _bracket_root(tokens: list[_Tok], idx: int) -> str | None:
    """Return the identifier a bracket at ``tokens[idx]`` indexes (through dotted members), if any."""
    j = idx - 1
    root: str | None = None
    while j >= 0:
        tok = tokens[j]
        if tok.kind != "IDENT":
            return None
        root = tok.val
        if j >= 1 and tokens[j - 1].kind == "OP" and tokens[j - 1].val == ".":
            j -= 2
            continue
        return root
    return root


def _is_selection_bracket(tokens: list[_Tok], idx: int) -> bool:
    if idx < len(_SELECTION_BRACKET_TOKENS):
        return False
    pre = tokens[idx - len(_SELECTION_BRACKET_TOKENS) : idx]
    return tuple((t.kind, t.val) for t in pre) == _SELECTION_BRACKET_TOKENS


def _is_grouped_datum(tokens: list[_Tok], idx: int) -> bool:
    if idx < 3:
        return False
    seg = tokens[idx - 3 : idx]
    return ((seg[0].kind, seg[0].val), (seg[1].kind, seg[1].val), (seg[2].kind, seg[2].val)) == (
        ("OP", "("), ("IDENT", "datum"), ("OP", ")")
    )


def _check_expr(
    expr: str,
    path: str,
    *,
    allowed_idents: frozenset[str],
    declared_stores: frozenset[str],
    declared_signals: frozenset[str] = frozenset(),
    bin_signals: frozenset[str] = frozenset(),
    signal_name: str | None = None,
    allowed_funcs: frozenset[str] | None = None,
) -> None:
    tokens = _tokenize_compiled(expr, path)
    func_allow = COMPILED_FUNCTIONS if allowed_funcs is None else allowed_funcs
    brace_depth = 0
    for idx, tok in enumerate(tokens):
        prev = tokens[idx - 1] if idx > 0 else None
        if tok.kind == "OP":
            if tok.val == "{":
                brace_depth += 1
            elif tok.val == "}":
                brace_depth = max(0, brace_depth - 1)
            elif tok.val == "[" and prev is not None and (
                prev.kind in ("IDENT", "STR", "NUM")
                or (prev.kind == "OP" and prev.val in (")", "]", "}"))
            ):
                key_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None
                close_tok = tokens[idx + 2] if idx + 2 < len(tokens) else None
                if (
                    key_tok is None
                    or close_tok is None
                    or close_tok.kind != "OP"
                    or close_tok.val != "]"
                ):
                    raise _fail(path, "computed bracket access is not allowed", "remove unsafe bracket access")
                root = _bracket_root(tokens, idx)
                is_parent = prev.kind == "IDENT" and prev.val == "parent"
                is_datum = root == "datum"
                is_selection = prev.kind == "OP" and prev.val == ")" and _is_selection_bracket(tokens, idx)
                is_group_datum = prev.kind == "OP" and prev.val == ")" and _is_grouped_datum(tokens, idx)
                if key_tok.kind == "NUM":
                    if not key_tok.val.isdigit():
                        raise _fail(path, f"disallowed bracket index {key_tok.val!r}", "use non-negative integer index")
                    # A numeric index is allowed on datum, on a declared signal, or on the result of
                    # an allowlisted call (Vega-Lite emits all three); never on an arbitrary member.
                    is_call_result = prev is not None and prev.kind == "OP" and prev.val == ")"
                    if not (is_call_result or root in (declared_signals | {"datum"})):
                        raise _fail(path, "computed bracket access is not allowed", "remove unsafe bracket access")
                elif key_tok.kind == "STR":
                    kval = key_tok.val
                    if kval in _FORBIDDEN_MEMBERS:
                        raise _fail(path, f"disallowed member {kval!r}", "remove unsafe property access")
                    if kval.startswith("__") and not kval.startswith("__jkey_") and kval not in _ALLOWED_INTERNAL_BRACKET_KEYS:
                        raise _fail(path, f"disallowed member {kval!r}", "remove unsafe property access")
                    if not (is_parent or is_datum or is_selection or is_group_datum) and kval not in _ALLOWED_NON_DATUM_BRACKET_STRS:
                        raise _fail(path, f"disallowed bracket key {kval!r}", "remove unsafe property access")
                else:
                    raise _fail(path, "computed bracket access is not allowed", "remove unsafe bracket access")
            continue
        if tok.kind != "IDENT":
            continue
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        is_member = prev is not None and prev.kind == "OP" and prev.val == "."
        is_call = nxt is not None and nxt.kind == "OP" and nxt.val == "("

        if is_member:
            if is_call:
                raise _fail(path, f"member call '.{tok.val}()' is not allowed", "remove unsafe expression calls")
            owner = tokens[idx - 2] if idx >= 2 else None
            if owner is not None and owner.kind == "IDENT" and owner.val == "datum":
                if tok.val in _FORBIDDEN_MEMBERS or tok.val.startswith("__"):
                    raise _fail(path, f"disallowed member '.{tok.val}'", "remove unsafe property access")
                continue
            if (
                owner is not None
                and owner.kind == "IDENT"
                and owner.val in bin_signals
                and tok.val in ("start", "stop", "step")
            ):
                continue
            if tok.val in _FORBIDDEN_MEMBERS or tok.val.startswith("__") or tok.val not in _ALLOWED_NON_DATUM_MEMBERS:
                raise _fail(path, f"disallowed member '.{tok.val}'", "remove unsafe property access")
            continue

        # Object literal key inside { key: value } (not a variable reference).
        if (
            brace_depth > 0
            and prev is not None
            and prev.kind == "OP"
            and prev.val in ("{", ",")
            and nxt is not None
            and nxt.kind == "OP"
            and nxt.val == ":"
        ):
            continue

        if tok.val == "event":
            after = tokens[idx + 2] if idx + 2 < len(tokens) else None
            if (
                nxt is None
                or nxt.kind != "OP"
                or nxt.val != "."
                or after is None
                or after.kind != "IDENT"
                or after.val not in _ALLOWED_EVENT_MEMBERS
            ):
                raise _fail(path, "disallowed use of 'event'", "event may only be read as an allowlisted event.<member>")
            continue

        if is_call:
            name = tok.val
            if name == "modify":
                expected_store = (
                    f"{signal_name.removesuffix('_modify')}_store"
                    if signal_name and signal_name.endswith("_modify")
                    else None
                )
                arg = tokens[idx + 2] if idx + 2 < len(tokens) else None
                if (
                    expected_store is not None
                    and expected_store in declared_stores
                    and arg is not None
                    and arg.kind == "STR"
                    and arg.val == expected_store
                ):
                    continue
                raise _fail(path, "disallowed call 'modify()'", "remove unsafe expression calls")
            if name == "data":
                arg = tokens[idx + 2] if idx + 2 < len(tokens) else None
                close = tokens[idx + 3] if idx + 3 < len(tokens) else None
                if (
                    arg is not None
                    and arg.kind == "STR"
                    and arg.val in declared_stores
                    and close is not None
                    and close.kind == "OP"
                    and close.val == ")"
                ):
                    continue
                raise _fail(path, "disallowed call 'data()'", "only inline selection stores and generated domain datasets may be read")
            if name not in func_allow:
                raise _fail(path, f"disallowed function {name!r} in expression", "use only allowlisted chart functions")
            continue

        if tok.val not in allowed_idents:
            raise _fail(path, f"unknown identifier {tok.val!r} in expression", "remove undeclared identifiers")


def _check_string_event_stream(events: str, path: str, **expr_kw: Any) -> None:
    _check_no_url_func(events, path)
    # Check @name selector tokens strictly so injection like @x'||warn('x')||':click is refused.
    i, n = 0, len(events)
    while i < n:
        ch = events[i]
        if ch == "@":
            start = i + 1
            j = start
            while j < n and (events[j].isalnum() or events[j] in ("_", "-")):
                j += 1
            if j == start:
                raise _fail(path, "invalid '@' selector in event stream", "use a plain mark name")
            if j < n and events[j] not in (":", " ", "\t", ",", "[", "{", ">"):
                raise _fail(path, "disallowed character in '@' selector", "use a plain mark name")
            i = j
            continue
        if ch == "[":
            depth = 1
            start = i + 1
            i += 1
            while i < n and depth > 0:
                if events[i] == "[":
                    depth += 1
                elif events[i] == "]":
                    depth -= 1
                i += 1
            if depth != 0:
                raise _fail(path, "unterminated event filter bracket", "fix event stream syntax")
            _check_expr(events[start : i - 1], f"{path}[filter]", **expr_kw)
            continue
        i += 1


def _check_events(ev: Any, path: str, **expr_kw: Any) -> None:
    if isinstance(ev, str):
        _check_string_event_stream(ev, path, **expr_kw)
        return
    if isinstance(ev, list):
        for i, item in enumerate(ev):
            _check_events(item, f"{path}[{i}]", **expr_kw)
        return
    if not isinstance(ev, dict):
        raise _fail(path, "event stream must be a string, list, or object", "fix event stream syntax")
    _check_keys(ev, _ALLOWED_EVENT_KEYS, path, "event")
    for pk in _PLAIN_IDENT_KEYS:
        if pk in ev:
            pv = ev[pk]
            if not isinstance(pv, str) or not _PLAIN_EVENT_TOKEN_RE.fullmatch(pv):
                raise _fail(f"{path}.{pk}", f"disallowed {pk} value {pv!r}", f"use a plain identifier for {pk}")
    if "filter" in ev:
        flt = ev["filter"]
        if isinstance(flt, str):
            _check_expr(flt, f"{path}.filter", **expr_kw)
        elif isinstance(flt, list):
            for fi, fitem in enumerate(flt):
                if not isinstance(fitem, str):
                    raise _fail(f"{path}.filter[{fi}]", "event filter entry must be a string", "fix event filter")
                _check_expr(fitem, f"{path}.filter[{fi}]", **expr_kw)
        else:
            raise _fail(f"{path}.filter", "event filter must be a string or list of strings", "fix event filter")
    if "signal" in ev:
        sv = ev["signal"]
        if not isinstance(sv, str):
            raise _fail(f"{path}.signal", "event signal must be a string", "fix event signal")
        _check_expr(sv, f"{path}.signal", **expr_kw)
    for rk in ("between", "stream", "merge"):
        if rk in ev:
            _check_events(ev[rk], f"{path}.{rk}", **expr_kw)
    for tk in ("type", "scale"):
        if tk in ev and isinstance(ev[tk], str):
            _check_no_url_func(ev[tk], f"{path}.{tk}")
            if not _PLAIN_EVENT_TOKEN_RE.fullmatch(ev[tk]):
                raise _fail(f"{path}.{tk}", f"disallowed {tk} value {ev[tk]!r}", f"use a plain name for {tk}")


def _check_data_format(fmt: Any, path: str) -> None:
    if not isinstance(fmt, dict):
        raise _fail(path, "data format must be an object", "use {'type': 'json', 'parse': {...}}")
    _check_keys(fmt, _ALLOWED_FORMAT_KEYS, path, "data format")
    if "type" in fmt and fmt["type"] != "json":
        raise _fail(path, f"disallowed data format type {fmt['type']!r}", "only data format type 'json' is allowed")
    if "parse" in fmt:
        parse = fmt["parse"]
        if not isinstance(parse, dict):
            raise _fail(path, "data format 'parse' must be an object", "map column names to date, number, boolean, string, or null")
        for col, kind in parse.items():
            if not isinstance(col, str) or (kind is not None and kind not in _ALLOWED_PARSE_TYPES):
                raise _fail(
                    path,
                    f"disallowed data format parse entry {col!r}: {kind!r}",
                    "use only date, number, boolean, string, or null in parse",
                )


def _check_color(val: Any, allowed_colors: frozenset[str], path: str) -> None:
    if not isinstance(val, str) or val.lower() not in allowed_colors:
        raise _fail(path, f"colour {val!r} is outside the Survey Sheet theme", "use a theme role colour")


def _check_color_strings_deep(node: Any, allowed_colors: frozenset[str], path: str) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            cp = f"{path}.{k}" if path else k
            if _COLOR_KEY_RE.search(k):
                if v is None and k in ("stroke", "fill"):
                    continue
                if isinstance(v, list):
                    for i, item in enumerate(v):
                        _check_color(item, allowed_colors, f"{cp}[{i}]")
                else:
                    _check_color(v, allowed_colors, cp)
            elif isinstance(v, str):
                _check_no_url_func(v, cp)
            else:
                _check_color_strings_deep(v, allowed_colors, cp)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _check_color_strings_deep(item, allowed_colors, f"{path}[{i}]")
    elif isinstance(node, str):
        _check_no_url_func(node, path)


def _collect_meta(
    node: Any,
    signals: set[str],
    bin_signals: set[str],
    stores: set[str],
    datasets: set[str],
    color_scales: set[str],
) -> None:
    if not isinstance(node, dict):
        return
    for s in node.get("signals") or []:
        if isinstance(s, dict) and isinstance(s.get("name"), str):
            signals.add(s["name"])
    for d in node.get("data") or []:
        if not isinstance(d, dict) or not isinstance(d.get("name"), str):
            continue
        dname = d["name"]
        datasets.add(dname)
        if (dname.endswith("_store") and "values" not in d and "source" not in d) or (
            _GENERATED_DOMAIN_RE.fullmatch(dname) and "values" not in d
        ):
            stores.add(dname)
        for tx in d.get("transform") or []:
            if (
                isinstance(tx, dict)
                and tx.get("type") in ("extent", "bin")
                and isinstance(tx.get("signal"), str)
                and _PLAIN_NAME_RE.fullmatch(tx["signal"])
            ):
                signals.add(tx["signal"])
                if tx.get("type") == "bin":
                    bin_signals.add(tx["signal"])
    for lg in node.get("legends") or []:
        if isinstance(lg, dict):
            for lk in ("fill", "stroke"):
                if isinstance(lg.get(lk), str):
                    color_scales.add(lg[lk])
            if isinstance(lg.get("encode"), dict):
                _collect_encode_color_scales(lg["encode"], color_scales)
    for ax in node.get("axes") or []:
        if isinstance(ax, dict) and isinstance(ax.get("encode"), dict):
            _collect_encode_color_scales(ax["encode"], color_scales)
    if isinstance(node.get("title"), dict) and isinstance(node["title"].get("encode"), dict):
        _collect_encode_color_scales(node["title"]["encode"], color_scales)
    if isinstance(node.get("encode"), dict):
        _collect_encode_color_scales(node["encode"], color_scales)
    for m in node.get("marks") or []:
        if isinstance(m, dict):
            _collect_meta(m, signals, bin_signals, stores, datasets, color_scales)


def _collect_encode_color_scales(enc: dict[str, Any], color_scales: set[str]) -> None:
    for val in enc.values():
        if not isinstance(val, dict):
            continue
        # Handle both mark encode (phase -> prop) and axis/legend encode (part -> phase -> prop).
        for sub_k, sub_v in val.items():
            if sub_k in _COLOR_ENCODE_KEYS:
                entries = sub_v if isinstance(sub_v, list) else [sub_v]
                for ent in entries:
                    if isinstance(ent, dict) and isinstance(ent.get("scale"), str):
                        color_scales.add(ent["scale"])
            elif isinstance(sub_v, dict):
                _collect_encode_color_scales({sub_k: sub_v}, color_scales)


def _check_encode_block(
    enc: Any,
    path: str,
    *,
    allowed_colors: frozenset[str],
    expr_kw: dict[str, Any],
    nested_parts: bool = False,
) -> None:
    if not isinstance(enc, dict):
        raise _fail(path, "encode block must be an object", "fix encode block")
    for key, val in enc.items():
        kp = f"{path}.{key}"
        if not isinstance(val, dict):
            raise _fail(kp, "encode section must be an object", "fix encode block")
        if nested_parts:
            _check_encode_block(val, kp, allowed_colors=allowed_colors, expr_kw=expr_kw, nested_parts=False)
            continue
        for pk, pv in val.items():
            pp = f"{kp}.{pk}"
            if pk in ("url", "href"):
                raise _fail(pp, f"disallowed encode key {pk!r}", "remove external URL references")
            entries = pv if isinstance(pv, list) else [pv]
            for ei, ent in enumerate(entries):
                ep = f"{pp}[{ei}]" if isinstance(pv, list) else pp
                if not isinstance(ent, dict):
                    raise _fail(ep, "encode entry must be an object", "fix encode entry")
                _check_keys(ent, _ALLOWED_ENCODE_ENTRY_KEYS, ep, "encode entry")
                if pk == "cursor":
                    if set(ent) != {"value"}:
                        raise _fail(ep, "disallowed cursor encode entry", "use only literal cursor keywords")
                    _check_cursor_value(ent["value"], f"{ep}.value")
                    continue
                if pk in _COLOR_ENCODE_KEYS:
                    _check_color_encode_entry(ent, ep, allowed_colors=allowed_colors, expr_kw=expr_kw)
                    continue
                for sk, sv in ent.items():
                    sp = f"{ep}.{sk}"
                    if sk == "test":
                        if not isinstance(sv, str):
                            raise _fail(sp, "test must be a string", "fix test")
                        _check_expr(sv, sp, **expr_kw)
                    elif sk == "signal":
                        if isinstance(sv, str):
                            _check_expr(sv, sp, **expr_kw)
                    elif isinstance(sv, str):
                        _check_no_url_func(sv, sp)
                    elif sk == "value" and isinstance(sv, dict):
                        _check_color_strings_deep(sv, allowed_colors, sp)


def _check_color_encode_entry(
    ent: dict[str, Any],
    path: str,
    *,
    allowed_colors: frozenset[str],
    expr_kw: dict[str, Any],
) -> None:
    if "signal" in ent and isinstance(ent["signal"], str):
        _check_no_url_func(ent["signal"], f"{path}.signal")
    if "test" in ent:
        if not isinstance(ent["test"], str):
            raise _fail(f"{path}.test", "test must be a string", "fix encode test")
        _check_expr(ent["test"], f"{path}.test", **expr_kw)
    if "scale" in ent:
        if not _is_plain_scale_name(ent["scale"]):
            raise _fail(f"{path}.scale", "colour scale name must be a plain identifier", "fix colour scale")
        if "field" in ent:
            if not isinstance(ent["field"], str):
                raise _fail(f"{path}.field", "colour field must be a string", "fix colour field")
            _check_no_url_func(ent["field"], f"{path}.field")
            return
        if "value" in ent:
            if isinstance(ent["value"], dict | list):
                raise _fail(f"{path}.value", "disallowed colour object value", "use a scalar domain value")
            if isinstance(ent["value"], str):
                _check_no_url_func(ent["value"], f"{path}.value")
            return
        if "signal" in ent:
            if not isinstance(ent["signal"], str):
                raise _fail(f"{path}.signal", "colour signal must be a string", "fix colour signal")
            _check_expr(ent["signal"], f"{path}.signal", allowed_funcs=_COLOR_SIG_ALLOWED_FUNCS, **expr_kw)
            return
        raise _fail(path, "colour scale entry must specify field, value, or DateTime signal", "fix colour entry")
    if set(ent) - {"test"} == {"value"}:
        if ent["value"] is None:
            return
        _check_color(ent["value"], allowed_colors, f"{path}.value")
        return
    raise _fail(path, "disallowed colour encode entry", "use a theme colour value or a theme colour scale")


def _check_config(cfg: Any, path: str, allowed_colors: frozenset[str]) -> None:
    if not isinstance(cfg, dict):
        raise _fail(path, "config must be an object", "fix theme config")
    _check_keys(cfg, _ALLOWED_CONFIG_TOP_KEYS, path, "config")
    _check_color_strings_deep(cfg, allowed_colors, path)
    rng = cfg.get("range")
    if isinstance(rng, dict):
        for rname, rval in rng.items():
            rp = f"{path}.range.{rname}"
            if not isinstance(rval, list):
                raise _fail(rp, f"config range {rname!r} must be a list of theme colours", "use theme colours")
            for i, col in enumerate(rval):
                _check_color(col, allowed_colors, f"{rp}[{i}]")


def _check_transform_value(val: Any, path: str, *, expr_kw: dict[str, Any]) -> None:
    if isinstance(val, dict):
        for k, v in val.items():
            kp = f"{path}.{k}"
            if k in ("expr", "signal"):
                if isinstance(v, str):
                    _check_expr(v, kp, **expr_kw)
            else:
                _check_transform_value(v, kp, expr_kw=expr_kw)
    elif isinstance(val, list):
        for i, item in enumerate(val):
            _check_transform_value(item, f"{path}[{i}]", expr_kw=expr_kw)
    elif isinstance(val, str):
        _check_no_url_func(val, path)


def check_compiled(vega: dict[str, Any], *, allow_predicted: bool = True) -> None:
    """Validate a compiled Vega 6 spec independently before layout or rendering."""
    if not isinstance(vega, dict):
        raise _fail("vega", "compiled spec must be an object", "check Vega-Lite compilation")

    allowed_colors = theme_colors(include_predicted=allow_predicted) | _ALLOWED_EXTRA_COLORS
    signals: set[str] = set()
    bin_signals: set[str] = set()
    stores: set[str] = set()
    datasets: set[str] = set()
    color_scales: set[str] = set()
    _collect_meta(vega, signals, bin_signals, stores, datasets, color_scales)

    declared_signals = frozenset(signals)
    declared_bin_signals = frozenset(bin_signals)
    allowed_idents = COMPILED_BUILTIN_IDENTS | COMPILED_FUNCTIONS | declared_signals
    declared_stores = frozenset(stores)
    declared_datasets = frozenset(datasets)

    def ekw(signal_name: str | None = None) -> dict[str, Any]:
        return {
            "allowed_idents": allowed_idents,
            "declared_stores": declared_stores,
            "declared_signals": declared_signals,
            "bin_signals": declared_bin_signals,
            "signal_name": signal_name,
        }

    def check_signals(sigs: Any, path: str) -> None:
        if not isinstance(sigs, list):
            raise _fail(path, "signals must be a list", "fix signals")
        for i, s in enumerate(sigs):
            sp = f"{path}[{i}]"
            if not isinstance(s, dict):
                raise _fail(sp, "signal entry must be an object", "fix signal")
            _check_keys(s, _ALLOWED_SIGNAL_KEYS, sp, "signal")
            sname = s.get("name")
            if not isinstance(sname, str) or not _PLAIN_NAME_RE.fullmatch(sname):
                raise _fail(f"{sp}.name", f"invalid signal name {sname!r}", "use a plain identifier")
            if sname == "cursor" and "value" in s:
                _check_cursor_value(s["value"], f"{sp}.value")
            elif "value" in s and isinstance(s["value"], str):
                _check_no_url_func(s["value"], f"{sp}.value")
            if "update" in s:
                if not isinstance(s["update"], str):
                    raise _fail(f"{sp}.update", "signal update must be a string", "fix signal update")
                _check_expr(s["update"], f"{sp}.update", **ekw(sname))
            if "on" in s:
                if not isinstance(s["on"], list):
                    raise _fail(f"{sp}.on", "signal on must be a list", "fix signal triggers")
                for oi, on in enumerate(s["on"]):
                    op = f"{sp}.on[{oi}]"
                    if not isinstance(on, dict):
                        raise _fail(op, "signal trigger must be an object", "fix signal trigger")
                    _check_keys(on, _ALLOWED_SIGNAL_ON_KEYS, op, "signal trigger")
                    if "events" in on:
                        _check_events(on["events"], f"{op}.events", **ekw(sname))
                    if "update" in on:
                        if not isinstance(on["update"], str):
                            raise _fail(f"{op}.update", "signal trigger update must be a string", "fix signal update")
                        _check_expr(on["update"], f"{op}.update", **ekw(sname))

    def check_data(data_list: Any, path: str) -> None:
        if not isinstance(data_list, list):
            raise _fail(path, "data must be a list", "use inline datasets only")
        for i, ds in enumerate(data_list):
            dp = f"{path}[{i}]"
            if not isinstance(ds, dict):
                raise _fail(dp, "data entry must be an object", "use inline datasets only")
            _check_keys(ds, _ALLOWED_DATA_KEYS, dp, "data")
            if "values" in ds and not isinstance(ds["values"], list):
                raise _fail(f"{dp}.values", "data.values must be a list", "pass inline row objects")
            if "format" in ds:
                _check_data_format(ds["format"], f"{dp}.format")
            if "transform" in ds:
                txs = ds["transform"]
                if not isinstance(txs, list):
                    raise _fail(f"{dp}.transform", "transform must be a list", "fix transform list")
                is_facet_seq_ds = isinstance(ds.get("name"), str) and bool(_FACET_SEQ_NAME_RE.fullmatch(ds["name"]))
                for ti, tx in enumerate(txs):
                    tp = f"{dp}.transform[{ti}]"
                    if not isinstance(tx, dict):
                        raise _fail(tp, "transform must be an object", "fix transform")
                    _check_keys(tx, _ALLOWED_TX_KEYS, tp, "transform")
                    ttype = tx.get("type")
                    if ttype not in _ALLOWED_TX_TYPES:
                        raise _fail(f"{tp}.type", f"disallowed data transform {ttype!r}", "compute in run_sql instead")
                    if ttype == "sequence" and not is_facet_seq_ds:
                        raise _fail(f"{tp}.type", "disallowed data transform 'sequence'", "compute in run_sql instead")
                    if ttype == "lookup":
                        src = tx.get("from")
                        if not isinstance(src, str) or src not in declared_datasets:
                            raise _fail(
                                f"{tp}.from",
                                f"lookup source {src!r} is not a declared dataset",
                                "lookup only datasets declared in the same spec",
                            )
                    for tk, tv in tx.items():
                        if tk == "expr":
                            if isinstance(tv, str):
                                _check_expr(tv, f"{tp}.expr", **ekw())
                        elif tk == "signal":
                            if isinstance(tv, str):
                                _check_expr(tv, f"{tp}.signal", **ekw())
                        else:
                            _check_transform_value(tv, f"{tp}.{tk}", expr_kw=ekw())

    def check_scales(scales: Any, path: str) -> None:
        if not isinstance(scales, list):
            raise _fail(path, "scales must be a list", "fix scales")
        for i, sc in enumerate(scales):
            sp = f"{path}[{i}]"
            if not isinstance(sc, dict):
                raise _fail(sp, "scale must be an object", "fix scale")
            _check_keys(sc, _ALLOWED_SCALE_KEYS, sp, "scale")
            sname = sc.get("name")
            if sname is not None and not _is_plain_scale_name(sname):
                raise _fail(f"{sp}.name", f"scale name {sname!r} must be a plain identifier", "use a plain scale name")
            is_color = isinstance(sname, str) and (sname in color_scales or sname in _COLOR_ENCODE_KEYS)
            if is_color and "range" in sc:
                rng = sc["range"]
                if isinstance(rng, list):
                    for ri, rc in enumerate(rng):
                        _check_color(rc, allowed_colors, f"{sp}.range[{ri}]")
                elif isinstance(rng, str) and rng in _CONFIG_RANGE_NAMES:
                    pass
                else:
                    raise _fail(
                        f"{sp}.range",
                        "disallowed colour scale range",
                        "use a list of theme colours or a configured theme range name",
                    )
            for sk, sv in sc.items():
                if sk == "range" and is_color:
                    continue
                _check_transform_value(sv, f"{sp}.{sk}", expr_kw=ekw())

    def check_axes(axes: Any, path: str) -> None:
        if not isinstance(axes, list):
            raise _fail(path, "axes must be a list", "fix axes")
        for i, ax in enumerate(axes):
            ap = f"{path}[{i}]"
            if not isinstance(ax, dict):
                raise _fail(ap, "axis must be an object", "fix axis")
            _check_keys(ax, _ALLOWED_AXIS_KEYS, ap, "axis")
            for ak, av in ax.items():
                if ak == "encode":
                    _check_encode_block(av, f"{ap}.encode", allowed_colors=allowed_colors, expr_kw=ekw(), nested_parts=True)
                elif _COLOR_KEY_RE.search(ak):
                    _check_color(av, allowed_colors, f"{ap}.{ak}")
                else:
                    _check_transform_value(av, f"{ap}.{ak}", expr_kw=ekw())

    def check_legends(legends: Any, path: str) -> None:
        if not isinstance(legends, list):
            raise _fail(path, "legends must be a list", "fix legends")
        for i, lg in enumerate(legends):
            lp = f"{path}[{i}]"
            if not isinstance(lg, dict):
                raise _fail(lp, "legend must be an object", "fix legend")
            _check_keys(lg, _ALLOWED_LEGEND_KEYS, lp, "legend")
            for lk, lv in lg.items():
                if lk == "encode":
                    _check_encode_block(lv, f"{lp}.encode", allowed_colors=allowed_colors, expr_kw=ekw(), nested_parts=True)
                elif lk in _LEGEND_SCALE_REF_KEYS:
                    if not _is_plain_scale_name(lv):
                        raise _fail(f"{lp}.{lk}", "legend scale reference must be a plain identifier", "fix legend")
                elif _COLOR_KEY_RE.search(lk):
                    _check_color(lv, allowed_colors, f"{lp}.{lk}")
                else:
                    _check_transform_value(lv, f"{lp}.{lk}", expr_kw=ekw())

    def check_title(title: Any, path: str) -> None:
        if isinstance(title, str):
            _check_no_url_func(title, path)
            return
        if not isinstance(title, dict):
            raise _fail(path, "title must be a string or object", "fix title")
        _check_keys(title, _ALLOWED_TITLE_KEYS, path, "title")
        for tk, tv in title.items():
            if tk == "encode":
                _check_encode_block(tv, f"{path}.encode", allowed_colors=allowed_colors, expr_kw=ekw(), nested_parts=True)
            elif _COLOR_KEY_RE.search(tk):
                _check_color(tv, allowed_colors, f"{path}.{tk}")
            else:
                _check_transform_value(tv, f"{path}.{tk}", expr_kw=ekw())

    def check_layout(layout: Any, path: str) -> None:
        if not isinstance(layout, dict):
            raise _fail(path, "layout must be an object", "fix layout")
        _check_keys(layout, _ALLOWED_LAYOUT_KEYS, path, "layout")
        _check_transform_value(layout, path, expr_kw=ekw())

    def check_marks(marks: Any, path: str) -> None:
        if not isinstance(marks, list):
            raise _fail(path, "marks must be a list", "fix marks")
        for i, m in enumerate(marks):
            mp = f"{path}[{i}]"
            if not isinstance(m, dict):
                raise _fail(mp, "mark must be an object", "fix mark")
            _check_keys(m, _ALLOWED_MARK_KEYS, mp, "mark")
            mtype = m.get("type")
            if mtype not in _ALLOWED_MARK_TYPES:
                raise _fail(f"{mp}.type", f"disallowed mark type {mtype!r}", "use only allowed chart marks")
            if "cursor" in m:
                _check_cursor_value(m["cursor"], f"{mp}.cursor")
            if "encode" in m:
                _check_encode_block(m["encode"], f"{mp}.encode", allowed_colors=allowed_colors, expr_kw=ekw())
            if "data" in m:
                check_data(m["data"], f"{mp}.data")
            if "signals" in m:
                check_signals(m["signals"], f"{mp}.signals")
            if "scales" in m:
                check_scales(m["scales"], f"{mp}.scales")
            if "axes" in m:
                check_axes(m["axes"], f"{mp}.axes")
            if "legends" in m:
                check_legends(m["legends"], f"{mp}.legends")
            if "title" in m:
                check_title(m["title"], f"{mp}.title")
            if "layout" in m:
                check_layout(m["layout"], f"{mp}.layout")
            if "marks" in m:
                check_marks(m["marks"], f"{mp}.marks")
            if "transform" in m:
                mtxs = m["transform"]
                if not isinstance(mtxs, list):
                    raise _fail(f"{mp}.transform", "mark transform must be a list", "fix mark transform")
                for ti, tx in enumerate(mtxs):
                    tp = f"{mp}.transform[{ti}]"
                    if not isinstance(tx, dict):
                        raise _fail(tp, "mark transform must be an object", "fix mark transform")
                    _check_keys(tx, _ALLOWED_MARK_TRANSFORM_KEYS, tp, "mark transform")
                    if tx.get("type") != "voronoi":
                        raise _fail(f"{tp}.type", f"disallowed mark transform {tx.get('type')!r}", "use only supported mark transforms")
            if "description" in m and isinstance(m["description"], str):
                _check_no_url_func(m["description"], f"{mp}.description")
            if "name" in m and (not isinstance(m["name"], str) or not _PLAIN_EVENT_TOKEN_RE.fullmatch(m["name"])):
                raise _fail(f"{mp}.name", "mark name must be a plain identifier", "fix mark name")
            if "role" in m and (not isinstance(m["role"], str) or not _PLAIN_EVENT_TOKEN_RE.fullmatch(m["role"])):
                raise _fail(f"{mp}.role", "mark role must be a plain identifier", "fix mark role")
            if "key" in m:
                if not isinstance(m["key"], str):
                    raise _fail(f"{mp}.key", "mark key must be a field name or expression string", "fix mark key")
                if not _PLAIN_NAME_RE.fullmatch(m["key"]):
                    _check_expr(m["key"], f"{mp}.key", **ekw())
            if "from" in m:
                fr = m["from"]
                if not isinstance(fr, dict):
                    raise _fail(f"{mp}.from", "mark from must be an object", "fix mark from")
                if "facet" in fr:
                    fd = fr["facet"]
                    if not isinstance(fd, dict):
                        raise _fail(f"{mp}.from.facet", "mark facet source must be an object", "fix mark from")
                    if "name" in fd and (not isinstance(fd["name"], str) or not _PLAIN_NAME_RE.fullmatch(fd["name"])):
                        raise _fail(f"{mp}.from.facet.name", "mark facet name must be a plain identifier", "fix mark from")
                    if "data" in fd and (not isinstance(fd["data"], str) or not _PLAIN_NAME_RE.fullmatch(fd["data"])):
                        raise _fail(f"{mp}.from.facet.data", "mark facet data must be a plain identifier", "fix mark from")
                    if "groupby" in fd:
                        gb = fd["groupby"]
                        gitems = gb if isinstance(gb, list) else [gb]
                        for gi, gval in enumerate(gitems):
                            if not isinstance(gval, str) or not _PLAIN_NAME_RE.fullmatch(gval):
                                gp = f"{mp}.from.facet.groupby[{gi}]" if isinstance(gb, list) else f"{mp}.from.facet.groupby"
                                raise _fail(gp, "mark facet groupby must be plain field names", "fix mark from")
            if "sort" in m:
                sort_val = m["sort"]
                if isinstance(sort_val, dict) and "field" in sort_val:
                    fields = sort_val["field"] if isinstance(sort_val["field"], list) else [sort_val["field"]]
                    for fi, fval in enumerate(fields):
                        if not isinstance(fval, str):
                            raise _fail(f"{mp}.sort.field[{fi}]", "mark sort field must be an expression string", "fix mark sort")
                        _check_expr(fval, f"{mp}.sort.field[{fi}]" if isinstance(sort_val["field"], list) else f"{mp}.sort.field", **ekw())
                else:
                    _check_transform_value(sort_val, f"{mp}.sort", expr_kw=ekw())

    _check_keys(vega, _ALLOWED_TOP_KEYS, "vega", "spec")
    if "background" in vega:
        _check_color(vega["background"], allowed_colors, "background")
    if "description" in vega and isinstance(vega["description"], str):
        _check_no_url_func(vega["description"], "description")
    if "data" in vega:
        check_data(vega["data"], "data")
    if "signals" in vega:
        check_signals(vega["signals"], "signals")
    if "scales" in vega:
        check_scales(vega["scales"], "scales")
    if "axes" in vega:
        check_axes(vega["axes"], "axes")
    if "legends" in vega:
        check_legends(vega["legends"], "legends")
    if "title" in vega:
        check_title(vega["title"], "title")
    if "layout" in vega:
        check_layout(vega["layout"], "layout")
    if "encode" in vega:
        _check_encode_block(vega["encode"], "encode", allowed_colors=allowed_colors, expr_kw=ekw())
    if "marks" in vega:
        check_marks(vega["marks"], "marks")
    if "config" in vega:
        _check_config(vega["config"], "config", allowed_colors)

    def _check_numeric_value(val: Any, path: str, key: str) -> None:
        if val is None or isinstance(val, (bool, int, float)):
            return
        if isinstance(val, dict):
            if "signal" in val or "expr" in val:
                return
            for sub_k, sub_v in val.items():
                _check_numeric_value(sub_v, f"{path}.{sub_k}", sub_k if isinstance(sub_k, str) else key)
            return
        if isinstance(val, list):
            for idx, item in enumerate(val):
                _check_numeric_value(item, f"{path}[{idx}]", key)
            return
        raise _fail(
            path,
            f"{key!r} must be a number, a boolean, or a checked signal",
            "use a numeric literal or {'signal': '<expression>'}",
        )

    def walk_all(node: Any, path: str, *, in_data_entry: bool = False) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                cp = f"{path}.{key}" if path else str(key)
                if not isinstance(key, str):
                    continue
                if key == "signal":
                    if not isinstance(val, str):
                        raise _fail(cp, "signal must be a string", "fix signal")
                    else:
                        _check_expr(val, cp, **ekw())
                    continue
                if key == "expr":
                    if not isinstance(val, str):
                        raise _fail(cp, "expr must be a string", "fix expr")
                    else:
                        _check_expr(val, cp, **ekw())
                    continue
                if key in ("scale", "gridScale"):
                    if not _is_plain_scale_name(val):
                        raise _fail(cp, "scale reference must be a plain identifier", "use a declared scale name")
                    continue
                if key in _LEGEND_SCALE_REF_KEYS and isinstance(val, str) and (path.startswith("legends[") or ".legends[" in path):
                    # checked by check_legends; skip the numeric-key rule for a string scale reference
                    continue
                if key in _BOOL_KEYS and isinstance(val, str):
                    raise _fail(cp, f"{key!r} must be a boolean or a checked signal", "use true, false, or {'signal': '<expression>'}")
                if key == "offset" and val in ("zero", "center", "normalize"):
                    continue
                if key == "tickCount" and isinstance(val, str) and val in TIME_TICK_INTERVALS:
                    continue
                if (key not in _NON_NUMERIC_KEYS and (_NUMERIC_KEY_RE.search(key) or key in _EXTRA_NUMERIC_KEYS)) and not _is_encode_entry_container(val):
                    _check_numeric_value(val, cp, key)
                if key == "values" and in_data_entry:
                    continue
                if key == "data" and isinstance(val, list):
                    for idx, entry in enumerate(val):
                        walk_all(entry, f"{cp}[{idx}]", in_data_entry=True)
                    continue
                walk_all(val, cp, in_data_entry=in_data_entry)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk_all(item, f"{path}[{idx}]", in_data_entry=in_data_entry)

    walk_all(vega, "")
