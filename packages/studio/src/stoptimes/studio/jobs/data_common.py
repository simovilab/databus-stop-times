"""Shared pieces of the Data job builders: field errors, dataset and source checks, output
paths, and reading a pretty-printed `--json` object out of a job log."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from stoptimes.core.catalog.models import DatasetEntry, DatasetKind
from stoptimes.core.config import sources_search_path
from stoptimes.studio.config import data_dir
from stoptimes.studio.jobs.files import LOG_FILENAME
from stoptimes.studio.jobs.registry import BuildContext, JobConfigError


def field_errors(field: str, message: str) -> list[dict[str, Any]]:
    """A 422 `detail` list for one field, shaped like FastAPI's."""
    return [{"loc": [field], "msg": message, "type": "value_error"}]


M = TypeVar("M", bound=BaseModel)


def parse_config(model: type[M], config: Any) -> M:
    try:
        return model.model_validate(dict(config))
    except ValidationError as exc:
        raise JobConfigError(exc.errors(include_url=False, include_context=False)) from exc


def dataset(ctx: BuildContext, name: str, kinds: set[DatasetKind], field: str) -> DatasetEntry:
    entry = ctx.dataset_lookup(name)
    if entry is None:
        raise JobConfigError(field_errors(field, f"no registered dataset named {name!r}"))
    if entry.kind not in kinds:
        wanted = " or ".join(sorted(k.value for k in kinds))
        message = f"dataset {name!r} is {entry.kind.value}, expected {wanted}"
        raise JobConfigError(field_errors(field, message))
    return entry


def require_source(source: str, field: str = "source") -> None:
    """The agency file `<source>.yaml` must exist where the CLI will look for it."""
    directories = sources_search_path(os.environ.get("STOPTIMES_SOURCES"))
    if any((Path(d) / f"{source}.yaml").is_file() for d in directories):
        return
    searched = ", ".join(str(d) for d in directories)
    raise JobConfigError(
        field_errors(field, f"no agency file {source}.yaml (searched: {searched})")
    )


def output_path(ctx: BuildContext, name: str, overwrite: bool) -> Path:
    """`<data dir>/<name>.parquet`, refusing a taken catalog name or file unless `overwrite`."""
    if not overwrite:
        if ctx.dataset_lookup(name) is not None:
            raise JobConfigError(
                field_errors("name", f"a dataset named {name!r} is already registered")
            )
        if (data_dir() / f"{name}.parquet").exists():
            raise JobConfigError(field_errors("name", f"{name}.parquet already exists"))
    return data_dir() / f"{name}.parquet"


def log_json_object(job_dir: Path, required_key: str) -> dict[str, Any] | None:
    """The last top-level JSON object in the job log that has `required_key`.

    The CLI prints `--json` indented, so it spans lines; stderr noise may surround it."""
    try:
        text = (Path(job_dir) / LOG_FILENAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    decoder = json.JSONDecoder()
    found: dict[str, Any] | None = None
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict) and required_key in value:
            found = value
        position = text.find("{", end)
    return found
