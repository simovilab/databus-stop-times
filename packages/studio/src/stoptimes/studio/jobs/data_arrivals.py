"""`data.arrivals`: build `stoptimes data arrivals … --register <name> --json`.

Observations and the static feed are named as registered datasets; the output parquet goes to
`<data dir>/<name>.parquet` and is registered under `name` (kind `arrivals`), so a following
`data.frame` job can name it (docs/UI_DESIGN.md §2 rule 5).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from stoptimes.core.catalog.models import DatasetKind
from stoptimes.studio.jobs.data_common import (
    dataset,
    log_json_object,
    output_path,
    parse_config,
    require_source,
)
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand
from stoptimes.studio.schemas import BuildResult, DataArrivalsConfig


def build_data_arrivals(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    cfg = parse_config(DataArrivalsConfig, config)
    obs = dataset(ctx, cfg.observations, {DatasetKind.OBSERVATIONS}, "observations")
    static = dataset(ctx, cfg.static, {DatasetKind.STATIC}, "static")
    require_source(cfg.source)
    out = output_path(ctx, cfg.name, cfg.overwrite)
    argv = [
        *CLI_PREFIX, "data", "arrivals",
        "--observations", obs.name,
        "--static", static.location,
        "--source", cfg.source,
        "--out", str(out),
        "--register", cfg.name,
        "--json",
    ]  # fmt: skip
    if cfg.overwrite:
        argv.append("--overwrite")
    return BuiltCommand(argv=argv, config=cfg.model_dump(mode="json"))


def collect_build(job_dir: Path) -> dict[str, Any] | None:
    """The CLI's `--json` summary of `data arrivals` / `data frame`."""
    value = log_json_object(job_dir, "out")
    if value is None:
        return None
    try:
        return BuildResult.model_validate(value).model_dump(mode="json", exclude_none=True)
    except ValidationError:
        return None
