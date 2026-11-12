"""`data.frame`: build `stoptimes data frame … --register <name> --json`.

The frame is written to `<data dir>/<name>.parquet` (plus `<name>.parquet.assets/` with
`--live`) and registered as kind `frame`: an experiment's `data.datasets: [<name>]` then loads
it through the catalog, with no path in the experiment.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

from stoptimes.core.catalog.models import DatasetKind
from stoptimes.studio.jobs.data_arrivals import collect_build
from stoptimes.studio.jobs.data_common import (
    dataset,
    field_errors,
    output_path,
    parse_config,
    require_source,
)
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand, JobConfigError
from stoptimes.studio.schemas import DataFrameConfig

__all__ = ["build_data_frame", "collect_build"]


def _check_days(field: str, spec: str | None) -> tuple[date, date] | None:
    if spec is None:
        return None
    start, end = spec.split(":")
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        raise JobConfigError(field_errors(field, "expected START:END as YYYY-MM-DD")) from None
    if last < first:
        raise JobConfigError(field_errors(field, "the end is before the start"))
    return first, last


def _check_mode(cfg: DataFrameConfig) -> None:
    if cfg.live:
        if cfg.train_days is None:
            raise JobConfigError(field_errors("train_days", "required with live"))
        if cfg.arrivals is not None:
            raise JobConfigError(
                field_errors("arrivals", "not used with live (arrivals come from the pings)")
            )
    else:
        if cfg.arrivals is None:
            raise JobConfigError(field_errors("arrivals", "required unless live"))
        for field in ("train_days", "val_days", "rows_per_day", "arrival_radius_m"):
            if getattr(cfg, field) is not None:
                raise JobConfigError(field_errors(field, "only used with live"))
    train = _check_days("train_days", cfg.train_days)
    val = _check_days("val_days", cfg.val_days)
    if train and val and val[0] <= train[1]:
        raise JobConfigError(
            field_errors("val_days", f"must start after the training days end ({train[1]})")
        )


def _live_args(cfg: DataFrameConfig) -> list[str]:
    args = ["--live", "--train-days", str(cfg.train_days), "--seed", str(cfg.seed)]
    if cfg.val_days is not None:
        args += ["--val-days", cfg.val_days]
    if cfg.rows_per_day is not None:
        args += ["--rows-per-day", str(cfg.rows_per_day)]
    if cfg.arrival_radius_m is not None:
        args += ["--arrival-radius-m", str(cfg.arrival_radius_m)]
    return args


def build_data_frame(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    cfg = parse_config(DataFrameConfig, config)
    _check_mode(cfg)
    obs = dataset(ctx, cfg.observations, {DatasetKind.OBSERVATIONS}, "observations")
    static = dataset(ctx, cfg.static, {DatasetKind.STATIC}, "static")
    require_source(cfg.source)
    out = output_path(ctx, cfg.name, cfg.overwrite)
    argv = [
        *CLI_PREFIX, "data", "frame",
        "--observations", obs.name,
        "--static", static.location,
        "--source", cfg.source,
        "--out", str(out),
        "--register", cfg.name,
        "--json",
    ]  # fmt: skip
    if cfg.live:
        argv += _live_args(cfg)
    else:
        arrivals = dataset(ctx, str(cfg.arrivals), {DatasetKind.ARRIVALS}, "arrivals")
        argv += ["--arrivals", arrivals.name, "--max-stops-ahead", str(cfg.max_stops_ahead)]
        if cfg.keep_unlabeled:
            argv.append("--keep-unlabeled")
    if cfg.overwrite:
        argv.append("--overwrite")
    return BuiltCommand(argv=argv, config=cfg.model_dump(mode="json", exclude_defaults=True))
