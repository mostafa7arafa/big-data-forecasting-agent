"""Chart version history in the Agent Server Store.

The Store namespace ``("charts", thread_id)`` is shared with the dashboard:

- append-only version items, key ``<root>:<created_at ISO>:<chart_id>`` and
  value ``{"root", "chart_id", "kind", "title", "segment", "created_at", "by"}``;
- one selection item per lineage, key ``<root>:selected`` and value
  ``{"root", "chart_id"}``.

Order, root and id always come from the value, never from splitting the key,
and any item that does not fit the shape is skipped: the browser writes here
too. The ledger (``ChartStore``) stays immutable; this module only records
which chart ids belong to a chart's history and which one is selected. Chart
files are never rewritten.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from langgraph.store.base import BaseStore

from analyst.charts.spec import ChartSpec
from analyst.charts.store import CHART_ID_RE, ChartStore, StoredChart
from analyst.errors import AnalystError, InvalidRequestError

logger = logging.getLogger(__name__)

__all__ = [
    "CHARTS_NAMESPACE",
    "Lineage",
    "VersionItem",
    "VersionResult",
    "add_version",
    "add_version_with_status",
    "charts_namespace",
    "lineage_for_chart",
    "list_versions",
    "segment_of",
    "thread_lock",
]

CHARTS_NAMESPACE = "charts"
By = Literal["agent", "user"]
_PAGE = 500
_MAX_ITEMS = 5_000
_FUTURE_TOLERANCE = timedelta(days=1)
_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


@dataclass(frozen=True)
class VersionItem:
    """One append-only version record of a chart."""

    root: str
    chart_id: str
    kind: str
    title: str
    segment: str
    created_at: str
    by: str


@dataclass
class Lineage:
    """One chart's versions, oldest first, and the selected chart id."""

    root: str
    versions: list[VersionItem] = field(default_factory=list)
    selected: str = ""
    selected_at: datetime | None = None


@dataclass(frozen=True)
class VersionResult:
    """Outcome of recording a chart version."""

    root: str
    #: 1-based version number when ``revises`` was None and an existing version was re-selected.
    reselected_version: int | None = None


def charts_namespace(thread_id: str) -> tuple[str, str]:
    """Store namespace for one thread's chart versions."""
    return (CHARTS_NAMESPACE, thread_id)


def thread_lock(thread_id: str) -> asyncio.Lock:
    """Lock around changes to one thread's chart versions."""
    lock = _LOCKS.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[thread_id] = lock
    return lock


def segment_of(cutoff: date | None) -> str:
    """The dashboard's segment name for a cutoff (``full`` when there is none)."""
    return cutoff.isoformat() if cutoff is not None else "full"


def _is_chart_id(value: object) -> bool:
    return isinstance(value, str) and bool(CHART_ID_RE.fullmatch(value))


def _parse_created(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        parsed = parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    if parsed > datetime.now(UTC) + _FUTURE_TOLERANCE:
        return None
    return parsed


def _version_item(value: object) -> VersionItem | None:
    if not isinstance(value, Mapping):
        return None
    root = value.get("root")
    chart_id = value.get("chart_id")
    kind = value.get("kind")
    title = value.get("title")
    segment = value.get("segment")
    created_at = value.get("created_at")
    by = value.get("by")
    if not (_is_chart_id(root) and _is_chart_id(chart_id)):
        return None
    if not all(isinstance(part, str) for part in (kind, title, segment, created_at)):
        return None
    if by not in ("agent", "user"):
        return None
    if _parse_created(created_at) is None:
        return None
    return VersionItem(
        root=root,
        chart_id=chart_id,
        kind=kind,
        title=title,
        segment=segment,
        created_at=created_at,
        by=by,
    )


def _selection(value: object) -> tuple[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    version_keys = {"kind", "title", "segment", "created_at", "by"}
    if any(key in value for key in version_keys):
        return None
    root = value.get("root")
    chart_id = value.get("chart_id")
    if not (_is_chart_id(root) and _is_chart_id(chart_id)):
        return None
    return root, chart_id


async def _items(store: BaseStore, thread_id: str) -> list[Any]:
    namespace = charts_namespace(thread_id)
    items: list[Any] = []
    seen_keys: set[str] = set()
    offset = 0
    raw = 0
    stopped = False
    while True:
        page = await store.asearch(namespace, limit=_PAGE, offset=offset)
        if not page:
            break
        raw += len(page)
        for item in page:
            if item.key in seen_keys:
                continue
            seen_keys.add(item.key)
            items.append(item)
        if len(page) < _PAGE:
            break
        offset += len(page)
        if raw >= _MAX_ITEMS:
            stopped = True
            break
    if stopped:
        logger.warning(
            "chart version items for thread %s reached the %d-item limit; ignoring the rest",
            thread_id,
            _MAX_ITEMS,
        )
    return items


def _updated_at(item: Any) -> datetime | None:
    value = getattr(item, "updated_at", None)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        try:
            return value.astimezone(UTC)
        except (ValueError, OverflowError):
            return None
    return None


async def list_versions(store: BaseStore, thread_id: str) -> dict[str, Lineage]:
    """Read every chart lineage in one thread, skipping items that do not fit."""
    versions: dict[str, list[VersionItem]] = {}
    selections: dict[str, tuple[str, datetime | None]] = {}
    for item in await _items(store, thread_id):
        value = item.value
        record = _version_item(value)
        if record is not None:
            versions.setdefault(record.root, []).append(record)
            continue
        selection = _selection(value)
        if selection is not None:
            root, chart_id = selection
            selections[root] = (chart_id, _updated_at(item))

    out: dict[str, Lineage] = {}
    for root in sorted(versions):
        ordered = sorted(
            versions[root],
            key=lambda v: (
                _parse_created(v.created_at) or datetime.min.replace(tzinfo=UTC),
                v.chart_id,
            ),
        )
        # The first occurrence of a chart id in a lineage counts (M5).
        first_by_id: dict[str, VersionItem] = {}
        for version in ordered:
            first_by_id.setdefault(version.chart_id, version)
        ordered = list(first_by_id.values())
        ids = {v.chart_id for v in ordered}
        selection = selections.get(root)
        selected = selection[0] if selection is not None else None
        selected_at = None
        if selected not in ids:
            selected = ordered[-1].chart_id
        else:
            selected_at = selection[1] if selection is not None else None
        out[root] = Lineage(
            root=root,
            versions=ordered,
            selected=selected,
            selected_at=selected_at,
        )
    return out


def lineage_for_chart(
    lineages: Mapping[str, Lineage], chart_id: str
) -> Lineage | None:
    """The lineage a chart id belongs to; when several hold it, the last one it was added to."""
    best: Lineage | None = None
    best_key: tuple[datetime, str] | None = None
    for lineage in lineages.values():
        for version in lineage.versions:
            if version.chart_id != chart_id:
                continue
            key = (
                _parse_created(version.created_at)
                or datetime.min.replace(tzinfo=UTC),
                version.root,
            )
            if best_key is None or key > best_key:
                best_key = key
                best = lineage
    return best


def _format_created(value: datetime) -> str:
    value = value.astimezone(UTC)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def _next_created(after: datetime | None) -> datetime:
    now = datetime.now(UTC)
    now = now.replace(microsecond=(now.microsecond // 1000) * 1000)
    if after is not None and now <= after:
        now = after + timedelta(milliseconds=1)
    return now


def _last_created(lineage: Lineage | None) -> datetime | None:
    if lineage is None or not lineage.versions:
        return None
    parsed = _parse_created(lineage.versions[-1].created_at)
    return parsed or None


async def _write_version(
    store: BaseStore,
    thread_id: str,
    *,
    root: str,
    chart_id: str,
    kind: str,
    title: str,
    segment: str,
    by: str,
    created: datetime,
) -> VersionItem:
    created_at = _format_created(created)
    item = VersionItem(
        root=root,
        chart_id=chart_id,
        kind=kind,
        title=title,
        segment=segment,
        created_at=created_at,
        by=by,
    )
    await store.aput(
        charts_namespace(thread_id),
        f"{root}:{created_at}:{chart_id}",
        {
            "root": root,
            "chart_id": chart_id,
            "kind": kind,
            "title": title,
            "segment": segment,
            "created_at": created_at,
            "by": by,
        },
    )
    return item


async def _select(
    store: BaseStore, thread_id: str, root: str, chart_id: str
) -> None:
    await store.aput(
        charts_namespace(thread_id),
        f"{root}:selected",
        {"root": root, "chart_id": chart_id},
    )


def _chart_fields(chart: StoredChart) -> tuple[str, str, str]:
    spec: ChartSpec = chart.spec
    return spec.kind, spec.title, segment_of(chart.cutoff)


async def add_version_with_status(
    store: BaseStore,
    thread_id: str,
    *,
    chart: StoredChart,
    revises: str | None,
    by: By,
    charts: ChartStore | None = None,
) -> VersionResult:
    """Record ``chart`` as a version and report whether an existing version was re-selected."""
    if by not in ("agent", "user"):
        raise ValueError(f"invalid version author {by!r}")
    async with thread_lock(thread_id):
        lineages = await list_versions(store, thread_id)
        seed: StoredChart | None = None

        if revises is None:
            existing = lineage_for_chart(lineages, chart.chart_id)
            if existing is not None:
                version_num = next(
                    i + 1
                    for i, v in enumerate(existing.versions)
                    if v.chart_id == chart.chart_id
                )
                await _select(store, thread_id, existing.root, chart.chart_id)
                return VersionResult(root=existing.root, reselected_version=version_num)
            root = chart.chart_id
            target = lineages.get(root)
        else:
            lineage = lineage_for_chart(lineages, revises)
            if lineage is not None:
                root = lineage.root
                target = lineage
            else:
                root = revises
                old_chart = _old_chart(charts, revises)
                if old_chart is None:
                    raise InvalidRequestError(
                        f"cannot revise unknown chart {revises!r}",
                        hint="use a chart id returned by make_chart, draw_chart or make_table in this segment",
                    )
                seed = old_chart
                target = lineages.get(root)

        if target is not None and any(
            version.chart_id == chart.chart_id for version in target.versions
        ):
            await _select(store, thread_id, root, chart.chart_id)
            return VersionResult(root=root)

        entries: list[tuple[str, str, str, str, str]] = []
        if seed is not None:
            kind, title, segment = _chart_fields(seed)
            entries.append((seed.chart_id, kind, title, segment, "agent"))
        if seed is None or seed.chart_id != chart.chart_id:
            kind, title, segment = _chart_fields(chart)
            entries.append((chart.chart_id, kind, title, segment, by))

        last = _last_created(target)
        for chart_id, kind, title, segment, author in entries:
            created = _next_created(last)
            await _write_version(
                store,
                thread_id,
                root=root,
                chart_id=chart_id,
                kind=kind,
                title=title,
                segment=segment,
                by=author,
                created=created,
            )
            last = created
        await _select(store, thread_id, root, chart.chart_id)
        return VersionResult(root=root)


async def add_version(
    store: BaseStore,
    thread_id: str,
    *,
    chart: StoredChart,
    revises: str | None,
    by: By,
    charts: ChartStore | None = None,
) -> str:
    """Record ``chart`` as a version (v1 or the next of ``revises``'s lineage).

    Returns the lineage root. An id already in the target lineage is selected
    without adding a duplicate version. A chart with no records yet becomes v1
    of its own lineage, using its kind and title from ``charts`` when an older
    chart is being revised. One Store read per call.
    """
    result = await add_version_with_status(
        store,
        thread_id,
        chart=chart,
        revises=revises,
        by=by,
        charts=charts,
    )
    return result.root


def _old_chart(charts: ChartStore | None, chart_id: str) -> StoredChart | None:
    if charts is None:
        return None
    try:
        return charts.get(chart_id)
    except (AnalystError, ValueError):
        return None

