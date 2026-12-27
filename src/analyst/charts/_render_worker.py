"""Isolated Vega-Lite -> compiled Vega check -> scenegraph -> PNG worker.

Invoked via ``sys.executable -I _render_worker.py`` with spec JSON on stdin.
Makes the process undumpable first (no crash records), then sets RLIMIT_CPU (15 s), imports vl_convert and warms up on a tiny constant
chart, sets RLIMIT_DATA to VmData + 1 GB (when /proc/self/status is readable),
and only then reads the untrusted spec from stdin.
"""

from __future__ import annotations

import json
import math
import re
import resource
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

_DATA_HEADROOM_BYTES = 1_000_000_000
_MAX_CPU_S = 15
_MAX_LAYOUT_PX = 4_000
_MAX_PNG_WIDTH = 1_024
_MAX_PNG_HEIGHT = 2_048
# Measured max L-infinity distance of Vega sequential ramp interpolation is 0.8929.
_RAMP_TOLERANCE = 1.5
_RGB_RE = re.compile(
    r"^rgba?\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*[\d.]+)?\s*\)$",
    re.IGNORECASE,
)
_EXTRA_ALLOWED_COLORS = frozenset({"transparent", "none"})
_PROC_STATUS = Path("/proc/self/status")
_WARMUP_SPEC: dict[str, Any] = {
    "data": {"values": [{"x": 1, "y": 1}]},
    "mark": "point",
    "encoding": {
        "x": {"field": "x", "type": "quantitative"},
        "y": {"field": "y", "type": "quantitative"},
    },
}


def _make_undumpable() -> None:
    """PR_SET_DUMPABLE = 0, so an abort (a V8 out-of-memory at the data limit) leaves no crash record.

    /proc/self/status stays readable, which the VmData read below relies on. Quietly skipped where
    prctl is missing (non-Linux); nothing else depends on it.
    """
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)
    except (AttributeError, OSError):
        return


def _apply_cpu_limit() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (_MAX_CPU_S, _MAX_CPU_S))


def _read_vm_data_bytes() -> int | None:
    try:
        text = _PROC_STATUS.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmData:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def _warmup_and_apply_data_limit() -> int | None:
    import vl_convert as vlc

    fonts_dir = Path(__file__).with_name("fonts")
    if fonts_dir.is_dir():
        vlc.register_font_directory(str(fonts_dir))

    warm_vg = vlc.vegalite_to_vega(_WARMUP_SPEC, vl_version="6.4")
    vlc.vega_to_png(warm_vg, scale=1.0, allowed_base_urls=[])

    vm_data = _read_vm_data_bytes()
    if vm_data is None:
        return None
    limit = vm_data + _DATA_HEADROOM_BYTES
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    return limit


def _optional_mark_names(vg_spec: dict[str, Any]) -> set[str]:
    names: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            style = node.get("style")
            styles = style if isinstance(style, list) else ([style] if isinstance(style, str) else [])
            if "boxplot-outliers" in styles and isinstance(node.get("name"), str):
                names.add(node["name"])
            marks = node.get("marks")
            if isinstance(marks, list):
                for m in marks:
                    walk(m)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(vg_spec)
    return names


def _is_placed_item(item: Any, marktype: str | None) -> bool:
    if not isinstance(item, dict):
        return False
    if marktype in ("line", "area", "trail") and item.get("defined", True) is False:
        return False
    # A rect/bar outside the scale domain loses its own coordinate but keeps its size: it has no position.
    if "width" in item and "x" not in item and "xc" not in item and "x2" not in item:
        return False
    if "height" in item and "y" not in item and "yc" not in item and "y2" not in item:
        return False
    for key in ("x", "y", "x2", "y2"):
        if key not in item:
            continue
        val = item[key]
        if val is None or isinstance(val, bool):
            return False
        if isinstance(val, int | float):
            if not math.isfinite(float(val)):
                return False
        elif isinstance(val, str):
            try:
                if not math.isfinite(float(val)):
                    return False
            except ValueError:
                return False
        else:
            return False
    return True


def _clipped_mark_names(vg_spec: dict[str, Any]) -> set[str]:
    names: set[str] = set()

    def walk(node: Any, parent_clip: bool = False) -> None:
        if isinstance(node, dict):
            is_clip = parent_clip or bool(node.get("clip"))
            if is_clip and isinstance(node.get("name"), str):
                names.add(node["name"])
            marks = node.get("marks")
            if isinstance(marks, list):
                for m in marks:
                    walk(m, is_clip)
        elif isinstance(node, list):
            for item in node:
                walk(item, parent_clip)

    walk(vg_spec)
    return names


def _num_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | float):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _is_within_clip(item: dict[str, Any], gw: float, gh: float) -> bool:
    xs = [v for k in ("x", "x2") if k in item and (v := _num_or_none(item[k])) is not None]
    ys = [v for k in ("y", "y2") if k in item and (v := _num_or_none(item[k])) is not None]
    if xs and (max(xs) < 0 or min(xs) > gw):
        return False
    return not (ys and (max(ys) < 0 or min(ys) > gh))


def _count_drawn(sg: dict[str, Any], vg_spec: dict[str, Any]) -> tuple[dict[str, int], int, int]:
    """Return (drawn items per mark name, raw item count, unplaced item count)."""
    optional = _optional_mark_names(vg_spec)
    clipped = _clipped_mark_names(vg_spec)
    counts: dict[str, int] = {}
    total_raw = 0
    unplaced = 0
    root_w = _num_or_none(sg.get("width"))
    root_h = _num_or_none(sg.get("height"))

    def walk(node: Any, gw: float | None, gh: float | None) -> None:
        nonlocal total_raw, unplaced
        if isinstance(node, dict):
            next_w = _num_or_none(node.get("width")) if node.get("marktype") == "group" or node.get("role") == "frame" else None
            next_h = _num_or_none(node.get("height")) if node.get("marktype") == "group" or node.get("role") == "frame" else None
            cur_w = next_w if next_w is not None and next_w > 0 else gw
            cur_h = next_h if next_h is not None and next_h > 0 else gh
            if node.get("role") == "mark" and node.get("marktype") != "group":
                name = str(node.get("name") or node.get("marktype") or "mark")
                if not name.endswith(("_brush", "_brush_bg")) and name not in optional:
                    mt = node.get("marktype")
                    items = node.get("items") or []
                    is_clipped = name in clipped or bool(node.get("clip"))
                    placed_drawn = 0
                    for it in items:
                        total_raw += 1
                        if not _is_placed_item(it, mt):
                            unplaced += 1
                            continue
                        if is_clipped and cur_w is not None and cur_h is not None and not _is_within_clip(it, cur_w, cur_h):
                            continue
                        placed_drawn += 1
                    counts[name] = counts.get(name, 0) + placed_drawn
            for val in node.values():
                walk(val, cur_w, cur_h)
        elif isinstance(node, list):
            for item in node:
                walk(item, gw, gh)

    walk(sg, root_w if root_w and root_w > 0 else None, root_h if root_h and root_h > 0 else None)
    return counts, total_raw, unplaced


def _check_scenegraph_data(sg: dict[str, Any], vg_spec: dict[str, Any]) -> list[str]:
    counts, total_raw, unplaced = _count_drawn(sg, vg_spec)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("the chart draws no data")
    warnings: list[str] = []
    if unplaced > 0:
        warnings.append(
            f"{unplaced} of {total_raw} items have no position (for example null values, or zero or negative values on a log scale)"
        )
    warnings.extend(f"layer/mark '{name}' draws no data" for name, cnt in counts.items() if cnt == 0)
    return warnings


def _on_sequential_ramp(rgb: tuple[float, float, float], ramps: tuple[tuple[tuple[int, int, int], ...], ...]) -> bool:
    for stops in ramps:
        for (r0, g0, b0), (r1, g1, b1) in pairwise(stops):
            dr, dg, db = r1 - r0, g1 - g0, b1 - b0
            denom = dr * dr + dg * dg + db * db
            t = 0.0 if denom == 0 else max(0.0, min(1.0, ((rgb[0] - r0) * dr + (rgb[1] - g0) * dg + (rgb[2] - b0) * db) / denom))
            pr, pg, pb = r0 + t * dr, g0 + t * dg, b0 + t * db
            if max(abs(rgb[0] - pr), abs(rgb[1] - pg), abs(rgb[2] - pb)) <= _RAMP_TOLERANCE:
                return True
    return False


def _check_scenegraph_colors(sg: dict[str, Any], *, allow_predicted: bool) -> None:
    from analyst.charts.theme import sequential_ramps, theme_colors

    allowed = theme_colors(include_predicted=allow_predicted) | _EXTRA_ALLOWED_COLORS
    ramps = sequential_ramps()

    def _check_one(val: Any, key: str) -> None:
        if val is None:
            return
        if isinstance(val, dict) and val.get("gradient") == "linear" and isinstance(val.get("stops"), list) and val["stops"]:
            for stop in val["stops"]:
                if not isinstance(stop, dict) or "color" not in stop:
                    raise ValueError(f"scenegraph {key} colour {val!r} is outside the Survey Sheet theme")
                _check_one(stop["color"], key)
            return
        if not isinstance(val, str):
            raise ValueError(f"scenegraph {key} colour {val!r} is outside the Survey Sheet theme")  # noqa: TRY004 - worker maps ValueError
        low = val.strip().lower()
        if low in allowed:
            return
        m = _RGB_RE.fullmatch(low)
        if m is not None:
            rgb = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            if _on_sequential_ramp(rgb, ramps):
                return
        raise ValueError(f"scenegraph {key} colour {val!r} is outside the Survey Sheet theme")

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("fill", "stroke"):
                if key in node:
                    _check_one(node[key], key)
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(sg)


def _vl_independent(node: dict[str, Any], ch: str) -> bool:
    resolve = node.get("resolve") if isinstance(node.get("resolve"), dict) else {}
    raw_scale = resolve.get("scale") if isinstance(resolve.get("scale"), dict) else {}
    return isinstance(raw_scale, dict) and raw_scale.get(ch) == "independent"


def _vl_channel_item(encoding: dict[str, Any], ch: str) -> dict[str, Any] | None:
    defn = encoding.get(ch)
    items = defn if isinstance(defn, list) else ([defn] if isinstance(defn, dict) else [])
    for item in items:
        if (
            isinstance(item, dict)
            and isinstance(item.get("field"), str)
            and item.get("type") in (None, "nominal", "ordinal")
        ):
            return item
    return None


def _vl_merge_encoding(node: dict[str, Any], inherited: dict[str, Any]) -> dict[str, Any]:
    enc = dict(inherited)
    if isinstance(node.get("encoding"), dict):
        enc.update(node["encoding"])
    return enc


def _vl_collect_group(
    node: dict[str, Any],
    inherited_enc: dict[str, Any],
    ch: str,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    enc = _vl_merge_encoding(node, inherited_enc)
    contributors: list[dict[str, Any]] = []
    independent_children: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if isinstance(node.get("layer"), list):
        for child in node["layer"]:
            if not isinstance(child, dict) or not ("mark" in child or "layer" in child):
                continue
            if "layer" in child and _vl_independent(child, ch):
                independent_children.append((child, enc))
                continue
            child_contribs, child_independent = _vl_collect_group(child, enc, ch)
            contributors.extend(child_contribs)
            independent_children.extend(child_independent)
    elif "mark" in node:
        contributors.append(enc)
    return contributors, independent_children


def _has_stateful_sort(item: dict[str, Any]) -> bool:
    return "sort" in item and item.get("sort") != "ascending"


def _scale_domain_fields(domain: Any) -> list[str]:
    if not isinstance(domain, dict):
        return []
    if isinstance(domain.get("field"), str):
        return [domain["field"]]
    fields = domain.get("fields")
    if isinstance(fields, list):
        return [
            entry["field"]
            for entry in fields
            if isinstance(entry, dict) and isinstance(entry.get("field"), str)
        ]
    return []


def _compiled_axis_scale_sort_true(
    vg_spec: dict[str, Any], field: str, ch: str
) -> bool:
    for scale in vg_spec.get("scales", []):
        if not isinstance(scale, dict):
            continue
        name = scale.get("name")
        if not isinstance(name, str):
            continue
        if not (name == ch or name.endswith(f"_{ch}")):
            continue
        domain = scale.get("domain")
        if field not in _scale_domain_fields(domain):
            continue
        if isinstance(domain, dict) and domain.get("sort") is True:
            return True
    return False


def _sort_warning_text(ep: str, ch: str) -> str:
    return (
        f"{ep}.{ch}: layers sharing this {ch} axis have sorts that cannot combine, "
        "so Vega-Lite drops every sort; use the same sort list or the same sort in "
        f"every layer that has this channel (over the same handle), or leave {ch} "
        "off the label layer. The same sort list in every layer always works "
        "when the column has the same name in all of them."
    )


def _check_sort_warnings(vl_spec: dict[str, Any], vg_spec: dict[str, Any]) -> list[str]:
    warnings: list[str] = []

    def add(ep: str, ch: str) -> None:
        msg = _sort_warning_text(ep, ch)
        if msg not in warnings:
            warnings.append(msg)

    def walk(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        if isinstance(node.get("layer"), list):
            ep = f"{path}.encoding" if path else "encoding"
            for ch in ("x", "y"):
                if _vl_independent(node, ch):
                    continue
                contributors, _ = _vl_collect_group(node, {}, ch)
                items = [i for enc in contributors if (i := _vl_channel_item(enc, ch))]
                # Layers may name the shared column differently: judge the axis as a whole.
                if len(items) < 2:
                    continue
                if any(
                    _has_stateful_sort(item)
                    and _compiled_axis_scale_sort_true(vg_spec, item["field"], ch)
                    for item in items
                ):
                    add(ep, ch)
            for index, child in enumerate(node["layer"]):
                child_path = f"{path}.layer[{index}]" if path else f"layer[{index}]"
                walk(child, child_path)
        for key in ("hconcat", "vconcat", "concat"):
            children = node.get(key)
            if isinstance(children, list):
                for index, child in enumerate(children):
                    child_path = f"{path}.{key}[{index}]" if path else f"{key}[{index}]"
                    walk(child, child_path)
        if isinstance(node.get("spec"), dict):
            spec_path = f"{path}.spec" if path else "spec"
            walk(node["spec"], spec_path)

    walk(vl_spec, "")
    return warnings



_QUANTITATIVE_SCALE_TYPES = frozenset({"linear", "log", "pow", "sqrt", "symlog"})
_AXIS_ORIENT_CHANNELS = {"bottom": "x", "top": "x", "left": "y", "right": "y"}


def _collect_scale_types_and_axes(
    node: Any, scale_types: dict[str, str], axes: list[dict[str, Any]]
) -> None:
    if isinstance(node, dict):
        scales = node.get("scales")
        if isinstance(scales, list):
            for scale in scales:
                if not isinstance(scale, dict):
                    continue
                name = scale.get("name")
                if not isinstance(name, str):
                    continue
                scale_type = scale.get("type")
                scale_types[name] = scale_type if isinstance(scale_type, str) else "linear"
        axis_list = node.get("axes")
        if isinstance(axis_list, list):
            axes.extend(axis for axis in axis_list if isinstance(axis, dict))
        for value in node.values():
            if isinstance(value, (dict, list)):
                _collect_scale_types_and_axes(value, scale_types, axes)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _collect_scale_types_and_axes(item, scale_types, axes)


def _axis_group_orient(node: Any) -> str | None:
    if isinstance(node, dict):
        orient = node.get("orient")
        if isinstance(orient, str) and orient in _AXIS_ORIENT_CHANNELS:
            return orient
        for value in node.values():
            if isinstance(value, (dict, list)):
                found = _axis_group_orient(value)
                if found is not None:
                    return found
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                found = _axis_group_orient(item)
                if found is not None:
                    return found
    return None


def _axis_part_texts(node: Any, role: str) -> list[str]:
    texts: list[str] = []
    if isinstance(node, dict):
        if node.get("role") == role:
            for item in node.get("items") or []:
                if isinstance(item, dict) and item.get("text") is not None:
                    texts.append(str(item["text"]))
        for value in node.values():
            if isinstance(value, (dict, list)):
                texts.extend(_axis_part_texts(value, role))
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                texts.extend(_axis_part_texts(item, role))
    return texts


def _iter_sg_axis_groups(node: Any) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("role") == "axis":
            groups.append(node)
        for value in node.values():
            if isinstance(value, (dict, list)):
                groups.extend(_iter_sg_axis_groups(value))
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                groups.extend(_iter_sg_axis_groups(item))
    return groups


def _check_axis_label_repeats(sg: dict[str, Any], vg_spec: dict[str, Any]) -> list[str]:
    """Warn when a quantitative axis prints the same tick label twice in a row."""
    scale_types: dict[str, str] = {}
    axes: list[dict[str, Any]] = []
    _collect_scale_types_and_axes(vg_spec, scale_types, axes)

    # Map (channel, title) to the scale types of the compiled axes that draw labels.
    spec_axes: dict[tuple[str, str | None], set[str]] = {}
    for axis in axes:
        if axis.get("labels") is False:
            continue
        orient = axis.get("orient")
        if not isinstance(orient, str) or orient not in _AXIS_ORIENT_CHANNELS:
            continue
        scale_name = axis.get("scale")
        if not isinstance(scale_name, str):
            continue
        scale_type = scale_types.get(scale_name, "linear")
        title_obj = axis.get("title")
        title = title_obj if isinstance(title_obj, str) and title_obj != "" else None
        key = (_AXIS_ORIENT_CHANNELS[orient], title)
        spec_axes.setdefault(key, set()).add(scale_type)

    warnings: list[str] = []
    axes_by_channel: dict[str, set[str]] = {}
    for (channel, _title), types in spec_axes.items():
        axes_by_channel.setdefault(channel, set()).update(types)

    for group in _iter_sg_axis_groups(sg):
        orient = _axis_group_orient(group)
        if orient is None:
            continue
        channel = _AXIS_ORIENT_CHANNELS[orient]
        labels = [text for text in _axis_part_texts(group, "axis-label") if text != ""]
        if len(labels) < 2:
            continue
        title_parts = _axis_part_texts(group, "axis-title")
        title = " ".join(title_parts).strip() or None
        types = spec_axes.get((channel, title))
        if types is None:
            # A title may be formatted differently in the scene; accept only an
            # unambiguous channel whose axes are all quantitative.
            channel_types = axes_by_channel.get(channel, set())
            if len(channel_types) != 1:
                continue
            types = channel_types
        if not types or not all(st in _QUANTITATIVE_SCALE_TYPES for st in types):
            continue
        if any(a == b for a, b in pairwise(labels)):
            message = f"{channel}: the tick format repeats labels; use a finer format or tickMinStep"
            if message not in warnings:
                warnings.append(message)
    return warnings

def main() -> int:
    # First, before any limit: a crash here must not be recorded as a desktop crash notice.
    _make_undumpable()
    _apply_cpu_limit()
    src_root = str(Path(__file__).resolve().parents[2])
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    try:
        import vl_convert as vlc

        from analyst.charts.compiled import check_compiled

        _warmup_and_apply_data_limit()

        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        vl_spec = payload["spec"]
        req_width = int(payload.get("width", _MAX_PNG_WIDTH))
        allow_predicted = bool(payload.get("allow_predicted", True))

        vg_spec = vlc.vegalite_to_vega(vl_spec, vl_version="6.4")
        check_compiled(vg_spec, allow_predicted=allow_predicted)
        warnings = _check_sort_warnings(vl_spec, vg_spec)
        sg = vlc.vega_to_scenegraph(vg_spec, allowed_base_urls=[])
        w = float(sg.get("width", 0))
        h = float(sg.get("height", 0))
        if w > _MAX_LAYOUT_PX or h > _MAX_LAYOUT_PX:
            raise ValueError(
                f"laid-out chart size {int(w)}x{int(h)}px exceeds limit {_MAX_LAYOUT_PX}x{_MAX_LAYOUT_PX}px"
            )
        _check_scenegraph_colors(sg, allow_predicted=allow_predicted)
        warnings.extend(_check_scenegraph_data(sg, vg_spec))
        warnings.extend(_check_axis_label_repeats(sg, vg_spec))
        for msg in warnings:
            sys.stderr.write(f"WARNING: {msg}\n")
        if w > 0 and h > 0:
            scale = min(min(req_width, _MAX_PNG_WIDTH) / w, _MAX_PNG_HEIGHT / h, 2.0)
        else:
            scale = 1.0
        png = vlc.vega_to_png(vg_spec, scale=scale, allowed_base_urls=[])
        sys.stdout.buffer.write(png)
        sys.stdout.buffer.flush()
        return 0
    except MemoryError:
        sys.stderr.write("chart needs too much memory\n")
        return 1
    except Exception as exc:  # noqa: BLE001 - worker top-level boundary formats error line for parent
        line = str(exc).splitlines()[0].strip() if str(exc).strip() else type(exc).__name__
        sys.stderr.write(f"{line}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
