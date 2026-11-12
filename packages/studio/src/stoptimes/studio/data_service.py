"""The Data area's reads and catalog edits (docs/UI_DESIGN.md §3.2, §4).

Listing, registering and removing are catalog edits, called directly. Coverage reads the data,
so it runs in a thread and is cached per dataset fingerprint. Diagnosis is whatever the last
`data.diagnose` job stored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.core.catalog.store import Catalog, DatasetExistsError
from stoptimes.core.config import sources_search_path
from stoptimes.studio.config import data_dir, diagnosis_dir, spool_dir
from stoptimes.studio.coverage import CoverageError, compute_coverage
from stoptimes.studio.schemas import (
    DATASET_NAME_PATTERN,
    DataOptions,
    DatasetDetail,
    DatasetDiagnosis,
    DatasetList,
    DatasetRegister,
    DatasetSummary,
    DiagnosisReport,
    FindingGroup,
)

log = logging.getLogger(__name__)
CACHE_TTL_S = 300.0
SEVERITY_ORDER = ("blocker", "degraded", "info")
FORMATS = ["gtfsrt_json", "gtfsrt_pb", "archive_parquet", "avl_csv"]
KINDS = ["observations", "arrivals", "static", "frame"]
COMPACT_FEEDS = ["mbta_vp", "bucr_navsat"]


class DataError(RuntimeError):
    """A failure the API reports with `status_code` and `detail` (a string or a 422 list)."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def summary_of(entry: DatasetEntry) -> DatasetSummary:
    extra = entry.extra
    derived = {k: v for k, v in extra.items() if k.startswith(("derived_", "static", "live"))}
    return DatasetSummary(
        name=entry.name,
        source_id=entry.source_id,
        kind=entry.kind.value,  # type: ignore[arg-type]
        location=entry.location,
        date_start=entry.date_start,
        date_end=entry.date_end,
        row_count=entry.row_count,
        added_at=entry.added_at,
        format=extra.get("format") if entry.kind is DatasetKind.OBSERVATIONS else None,
        observation_kind=(
            extra.get("observation_kind") if entry.kind is DatasetKind.OBSERVATIONS else None
        ),
        derived_from=derived,
    )


def _catalog() -> Catalog:
    return Catalog()


def _entries() -> list[DatasetEntry]:
    try:
        return _catalog().list()
    except (OSError, ValueError) as exc:
        raise DataError(500, f"the data catalog cannot be read: {exc}") from exc


def _entry(name: str) -> DatasetEntry:
    if not _valid_name(name):
        raise DataError(422, [_problem("name", f"{name!r} is not a valid dataset name")])
    try:
        entry = _catalog().get(name)
    except (OSError, ValueError) as exc:
        raise DataError(500, f"the data catalog cannot be read: {exc}") from exc
    if entry is None:
        raise DataError(404, f"no dataset named {name!r}")
    return entry


def _valid_name(name: str) -> bool:
    return re.fullmatch(DATASET_NAME_PATTERN, name) is not None


def _problem(field_name: str, message: str) -> dict[str, Any]:
    return {"loc": ["body", field_name], "msg": message, "type": "value_error"}


def _stat(location: str) -> tuple[int, int] | None:
    try:
        st = Path(location).stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def fingerprint(entry: DatasetEntry, static: DatasetEntry | None, gap: float) -> str:
    """Changes when the catalog row, the file's mtime/size or the options change."""
    parts = [entry.model_dump_json(), repr(_stat(entry.location)), repr(gap)]
    if static is not None:
        parts += [static.model_dump_json(), repr(_stat(static.location))]
    return "|".join(parts)


@dataclass
class DataService:
    """Datasets, coverage (cached), diagnosis and the form options."""

    _cache: dict[str, tuple[str, float, DatasetDetail]] = field(default_factory=dict)

    def list_datasets(self) -> DatasetList:
        return DatasetList(datasets=[summary_of(e) for e in _entries()])

    async def detail(self, name: str, static: str | None, gap: float) -> DatasetDetail:
        entry = _entry(name)
        static_entry = self._static(static) if static else None
        key = f"{name}|{static}|{gap}"
        current = fingerprint(entry, static_entry, gap)
        hit = self._cache.get(key)
        if hit is not None and hit[0] == current and time.monotonic() - hit[1] < CACHE_TTL_S:
            return hit[2].model_copy(update={"cached": True})
        started = time.monotonic()
        try:
            coverage = await asyncio.to_thread(compute_coverage, entry, static_entry, gap)
        except CoverageError as exc:
            raise DataError(exc.status_code, exc.detail) from None
        detail = DatasetDetail(
            dataset=summary_of(entry),
            coverage=coverage,
            static=static,
            gap_threshold_s=gap,
            computed_at=datetime.now(UTC),
            cached=False,
            compute_seconds=round(time.monotonic() - started, 3),
        )
        self._cache[key] = (current, time.monotonic(), detail)
        return detail

    @staticmethod
    def _static(name: str) -> DatasetEntry:
        entry = _entry(name)
        if entry.kind is not DatasetKind.STATIC:
            raise DataError(422, [_problem("static", f"{name!r} is not a static dataset")])
        return entry

    async def register(self, body: DatasetRegister) -> DatasetSummary:
        from stoptimes.core.api import add_dataset

        if "://" not in body.location and not Path(body.location).exists():
            raise DataError(422, [_problem("location", f"{body.location!r} does not exist")])
        mapping = body.mapping
        if mapping is not None and not Path(mapping).is_file():
            raise DataError(422, [_problem("mapping", f"mapping file {mapping!r} not found")])
        try:
            entry = await asyncio.to_thread(
                add_dataset,
                body.name,
                body.location,
                source=body.source,
                kind=body.kind,
                format=body.format,
                observation_kind=body.observation_kind,
                mapping=mapping,
                start_date=body.start_date,
                end_date=body.end_date,
                overwrite=body.overwrite,
            )
        except DatasetExistsError as exc:
            raise DataError(409, f"{exc} (pass overwrite to replace it)") from None
        except (ValueError, ImportError, OSError) as exc:
            raise DataError(422, [_problem("location", f"cannot register: {exc}")]) from None
        self._cache = {k: v for k, v in self._cache.items() if not k.startswith(f"{body.name}|")}
        return summary_of(entry)

    def remove(self, name: str) -> None:
        """Remove the catalog entry only; the data files are never touched."""
        _entry(name)
        _catalog().remove(name)
        self._cache = {k: v for k, v in self._cache.items() if not k.startswith(f"{name}|")}

    def diagnosis(self, name: str) -> DatasetDiagnosis:
        _entry(name)
        path = diagnosis_dir() / f"{name}.json"
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return DatasetDiagnosis(dataset=name)
        except (OSError, ValueError) as exc:
            raise DataError(500, f"the stored report for {name!r} cannot be read: {exc}") from exc
        try:
            return DatasetDiagnosis(dataset=name, report=_report_of(stored))
        except (ValidationError, KeyError, TypeError) as exc:
            log.warning("stored diagnosis %s is malformed: %s", path, exc)
            raise DataError(500, f"the stored report for {name!r} is malformed") from None

    def options(self) -> DataOptions:
        entries = _entries()

        def names(kind: DatasetKind) -> list[str]:
            return [e.name for e in entries if e.kind is kind]

        return DataOptions(
            sources=_source_ids(),
            observations=names(DatasetKind.OBSERVATIONS),
            static=names(DatasetKind.STATIC),
            arrivals=names(DatasetKind.ARRIVALS),
            frames=names(DatasetKind.FRAME),
            formats=FORMATS,  # type: ignore[arg-type]
            kinds=KINDS,  # type: ignore[arg-type]
            recorder_feeds=COMPACT_FEEDS,
            spool_dir=spool_dir() is not None,
            data_dir=str(data_dir()),
        )


def _report_of(stored: dict[str, Any]) -> DiagnosisReport:
    report = dict(stored["report"])
    findings = report.pop("findings", [])
    groups = [
        FindingGroup(severity=s, findings=[f for f in findings if f.get("severity") == s])  # type: ignore[arg-type]
        for s in SEVERITY_ORDER
    ]
    window = report.pop("window", {})
    return DiagnosisReport(
        job_id=stored["job_id"],
        generated_at=stored["generated_at"],
        window=window,
        groups=[g for g in groups if g.findings],
        **{k: report[k] for k in _REPORT_KEYS if k in report},
    )


_REPORT_KEYS = (
    "verdict",
    "verdict_severity",
    "static_present",
    "vp_present",
    "tu_present",
    "static_tables",
    "vp_rows",
    "tu_rows",
    "params",
)


def _source_ids() -> list[str]:
    found: set[str] = set()
    for directory in sources_search_path(os.environ.get("STOPTIMES_SOURCES")):
        if Path(directory).is_dir():
            found.update(p.stem for p in Path(directory).glob("*.yaml"))
    return sorted(found)
