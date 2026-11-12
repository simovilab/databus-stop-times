"""`data.diagnose`: build `stoptimes diagnose … --json`, and keep the latest report per dataset.

The collector runs when the job ends. It stores the CLI's report as
`<diagnosis dir>/<dataset>.json` (atomically) so `GET /api/datasets/{name}/diagnosis` finds it,
and returns a short summary as the job's result.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from stoptimes.core.catalog.models import DatasetKind
from stoptimes.studio.config import diagnosis_dir
from stoptimes.studio.jobs.data_common import (
    dataset,
    field_errors,
    log_json_object,
    parse_config,
)
from stoptimes.studio.jobs.files import CONFIG_FILENAME
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand, JobConfigError
from stoptimes.studio.jobs.val_replay import _check_when
from stoptimes.studio.schemas import DataDiagnoseConfig, DiagnoseResult

log = logging.getLogger(__name__)
SEVERITIES = ("blocker", "degraded", "info")


def stored_name(cfg: DataDiagnoseConfig) -> str | None:
    """The dataset a report is filed under."""
    return cfg.dataset or cfg.trip_updates or cfg.static


def _check_window(cfg: DataDiagnoseConfig) -> None:
    for field in ("start", "end"):
        try:
            _check_when(getattr(cfg, field))
        except ValueError as exc:
            raise JobConfigError(field_errors(field, str(exc))) from None


def build_data_diagnose(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    cfg = parse_config(DataDiagnoseConfig, config)
    if stored_name(cfg) is None:
        raise JobConfigError(
            field_errors("dataset", "give at least one of dataset, trip_updates or static")
        )
    _check_window(cfg)
    argv = [*CLI_PREFIX, "diagnose", "--json"]
    if cfg.dataset is not None:
        entry = dataset(ctx, cfg.dataset, {DatasetKind.OBSERVATIONS}, "dataset")
        argv += ["--vehicle-positions", entry.name]
    if cfg.trip_updates is not None:
        entry = dataset(ctx, cfg.trip_updates, {DatasetKind.OBSERVATIONS}, "trip_updates")
        argv += ["--trip-updates", entry.name]
    if cfg.static is not None:
        argv += ["--static", dataset(ctx, cfg.static, {DatasetKind.STATIC}, "static").location]
    for flag, value in (("--from", cfg.start), ("--to", cfg.end)):
        if value is not None:
            argv += [flag, value]
    argv += [
        "--gap-threshold-s", str(cfg.gap_threshold_s),
        "--stale-threshold-s", str(cfg.stale_threshold_s),
        "--majority-threshold", str(cfg.majority_threshold),
        "--max-samples", str(cfg.max_samples),
    ]  # fmt: skip
    return BuiltCommand(argv=argv, config=cfg.model_dump(mode="json", exclude_defaults=True))


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _config_of(job_dir: Path) -> DataDiagnoseConfig | None:
    try:
        raw = yaml.safe_load((job_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
        return DataDiagnoseConfig.model_validate(raw or {})
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        log.warning("cannot read the diagnose config in %s: %s", job_dir, exc)
        return None


def collect_data_diagnose(job_dir: Path) -> dict[str, Any] | None:
    report = log_json_object(job_dir, "verdict")
    cfg = _config_of(Path(job_dir))
    name = stored_name(cfg) if cfg is not None else None
    if report is None or name is None:
        return None
    stored = {
        "job_id": Path(job_dir).name,
        "generated_at": datetime.now(UTC).isoformat(),
        "report": report,
    }
    _write_atomic(diagnosis_dir() / f"{name}.json", stored)
    counts = {s: 0 for s in SEVERITIES}
    for finding in report.get("findings", []):
        counts[finding.get("severity", "info")] = counts.get(finding.get("severity", "info"), 0) + 1
    return DiagnoseResult(
        dataset=name,
        verdict=str(report.get("verdict", "")),
        verdict_severity=report.get("verdict_severity", "info"),
        counts=counts,
    ).model_dump(mode="json")
