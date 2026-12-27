from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

from analyst.charts.spec import ChartSpec
from analyst.errors import InvalidRequestError, UnknownNameError

CHART_ID_RE = re.compile(r"^c_[0-9a-f]{10}$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FULL_PNG_WIDTH = 1_024


@dataclass(frozen=True)
class RenderedChart:
    """Verified PNG render bound to the hash of its originating custom chart spec."""

    png: bytes
    warnings: tuple[str, ...]
    spec_hash: str
    width: int = FULL_PNG_WIDTH


def custom_spec_hash(spec: ChartSpec) -> str:
    """Return SHA-256 hex digest covering everything that decides a custom chart's picture."""
    canonical = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_complete_png(data: bytes) -> bool:
    if not isinstance(data, bytes) or len(data) < 33 or not data.startswith(_PNG_SIGNATURE):
        return False
    pos = 8
    total = len(data)
    first_chunk = True
    while pos + 8 <= total:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > total:
            return False
        if first_chunk:
            if ctype != b"IHDR" or length != 13:
                return False
            first_chunk = False
        if ctype == b"IEND":
            return length == 0 and chunk_end == total
        pos = chunk_end
    return False


class StoredChart(BaseModel):
    chart_id: str
    dataset: str
    cutoff: date | None
    spec: ChartSpec
    created_at: datetime


class ChartStore:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._charts_dir = self._root / "charts"
        self._charts_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        spec: ChartSpec,
        *,
        dataset: str,
        cutoff: date | None,
        picture: RenderedChart | None = None,
    ) -> StoredChart:
        if spec.kind == "custom":
            if not isinstance(picture, RenderedChart):
                raise InvalidRequestError(
                    "custom chart requires a RenderedChart picture from render_custom",
                    hint="render the chart with render_custom and pass picture=<RenderedChart>",
                )
            if picture.spec_hash != custom_spec_hash(spec):
                raise InvalidRequestError(
                    "rendered picture hash does not match the chart spec",
                    hint="re-render this exact chart spec with render_custom before saving",
                )
            if not _is_complete_png(picture.png):
                raise InvalidRequestError(
                    "rendered picture is not a complete valid PNG",
                    hint="re-render the chart with render_custom",
                )
            if picture.width != FULL_PNG_WIDTH:
                raise InvalidRequestError(
                    f"rendered picture width {picture.width} is not the full width {FULL_PNG_WIDTH}",
                    hint=f"render the chart at full width ({FULL_PNG_WIDTH}) with render_custom before saving",
                )
        chart_id = _chart_id(spec, dataset=dataset, cutoff=cutoff)
        path = self._charts_dir / f"{chart_id}.json"
        if path.is_file():
            return self.get(chart_id)
        created_at = datetime.now(UTC)
        stored = StoredChart(
            chart_id=chart_id,
            dataset=dataset,
            cutoff=cutoff,
            spec=spec,
            created_at=created_at,
        )
        tag = uuid.uuid4().hex
        if spec.kind == "custom" and picture is not None:
            png_path = self._charts_dir / f"{chart_id}.png"
            png_tmp = self._charts_dir / f"{chart_id}.png.{tag}.tmp"
            try:
                png_tmp.write_bytes(picture.png)
                os.replace(png_tmp, png_path)
            finally:
                png_tmp.unlink(missing_ok=True)
        tmp = self._charts_dir / f"{chart_id}.json.{tag}.tmp"
        try:
            tmp.write_text(
                json.dumps(stored.model_dump(mode="json"), indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return stored

    def get(self, chart_id: str) -> StoredChart:
        self._validate_chart_id(chart_id)
        path = self._charts_dir / f"{chart_id}.json"
        if not path.is_file():
            raise _unknown_chart(chart_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        return StoredChart.model_validate(data)

    def exists(self, chart_id: str) -> bool:
        self._validate_chart_id(chart_id)
        return (self._charts_dir / f"{chart_id}.json").is_file()

    def png_path(self, chart_id: str) -> Path:
        """Path of the stored full-width PNG of a custom chart."""
        self._validate_chart_id(chart_id)
        return self._charts_dir / f"{chart_id}.png"

    def _validate_chart_id(self, chart_id: str) -> None:
        if not CHART_ID_RE.fullmatch(chart_id):
            raise _unknown_chart(chart_id)


def _chart_id(spec: ChartSpec, *, dataset: str, cutoff: date | None) -> str:
    spec_json = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    cutoff_part = cutoff.isoformat() if cutoff is not None else ""
    digest = hashlib.sha256((spec_json + dataset + cutoff_part).encode()).hexdigest()[:10]
    return f"c_{digest}"


def _unknown_chart(chart_id: str) -> UnknownNameError:
    return UnknownNameError(
        f"unknown chart {chart_id}",
        hint="use a chart id returned by make_chart, draw_chart or make_table",
    )
