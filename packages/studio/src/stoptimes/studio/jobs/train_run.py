"""`train.run`: build `stoptimes train run <experiment copy> --registry <dir> --json`.

The config names a saved experiment (never a path). The builder hands the runner its YAML to
write into the job folder so the run is reproducible after the experiment is edited, and
always passes `--track` (empty when off) so `$STOPTIMES_TRACKING` can never cause an
unrequested network write.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from stoptimes.core.registry import FilesystemRegistry, open_registry
from stoptimes.core.tracking import tracking_uri
from stoptimes.studio import experiments, train_datasets
from stoptimes.studio.config import experiments_dir
from stoptimes.studio.jobs.files import LOG_FILENAME
from stoptimes.studio.jobs.registry import CLI_PREFIX, BuildContext, BuiltCommand, JobConfigError
from stoptimes.studio.schemas import TrainResult, TrainRunConfig

EXPERIMENT_COPY = "experiment.yaml"
TRAIN_UNAVAILABLE = "not available: the train package (stoptimes.train) is not installed"
NEEDS_DIRECTORY = "training from Studio needs a directory registry (set STOPTIMES_REGISTRY)"
NO_TRACKING = "track: no tracking server is configured (STOPTIMES_TRACKING is not set)"

log = logging.getLogger(__name__)


def train_installed() -> bool:
    try:
        return importlib.util.find_spec("stoptimes.train") is not None
    except (ImportError, ValueError):
        return False


def _registry_directory(ctx: BuildContext) -> Path:
    try:
        reg = (ctx.registry_factory or open_registry)()
    except Exception as exc:  # noqa: BLE001 - the URI may hold credentials: type only
        raise JobConfigError(
            f"the model registry could not be opened ({type(exc).__name__})"
        ) from None
    if not isinstance(reg, FilesystemRegistry):
        raise JobConfigError(NEEDS_DIRECTORY)
    return reg.root


def _track_args(track: bool) -> list[str]:
    if not track:
        return ["--track", ""]
    uri = tracking_uri()
    if uri is None:
        raise JobConfigError(NO_TRACKING)
    return ["--track", uri]


def _read_experiment(ctx: BuildContext, name: str) -> str:
    try:
        source = experiments.path_of(name, ctx.experiments_dir or experiments_dir())
    except experiments.ExperimentError as exc:
        raise JobConfigError(f"experiment: {name!r} is not a valid experiment name") from exc
    if not source.is_file():
        raise JobConfigError(f"experiment: no saved experiment named {name!r}")
    return source.read_text(encoding="utf-8")


def _check_features(text: str) -> None:
    """Refuse features the experiment's live frame lacks, before a job is created."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError:
        return  # the CLI reports a file it cannot read
    if not isinstance(raw, dict):
        return
    try:
        train_datasets.check_features(raw)
    except experiments.ExperimentError as exc:
        raise JobConfigError(exc.detail) from None


def build_train_run(config: Mapping[str, Any], ctx: BuildContext) -> BuiltCommand:
    try:
        cfg = TrainRunConfig.model_validate(dict(config))
    except ValidationError as exc:
        raise JobConfigError(exc.errors(include_url=False, include_context=False)) from exc
    root = _registry_directory(ctx)
    track = _track_args(cfg.track)
    text = _read_experiment(ctx, cfg.experiment)
    _check_features(text)
    copy = Path(ctx.job_dir) / EXPERIMENT_COPY
    argv = [*CLI_PREFIX, "train", "run", str(copy), "--registry", str(root), "--json", *track]
    if cfg.overwrite:
        argv.append("--overwrite")
    return BuiltCommand(
        argv=argv, config=cfg.model_dump(mode="json"), files={EXPERIMENT_COPY: text}
    )


def collect_train_run(job_dir: Path) -> dict[str, Any] | None:
    """The CLI's `{"artifact_id","family","metrics"}` line: the last such JSON object in the log."""
    try:
        text = (Path(job_dir) / LOG_FILENAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(text.splitlines()):
        value = _json_object(line.strip())
        if value is None or "artifact_id" not in value:
            continue
        try:
            return TrainResult.model_validate(value).model_dump(mode="json")
        except ValidationError as exc:
            log.warning("the train result line is malformed: %s", exc)
            return None
    return None


def _json_object(line: str) -> dict[str, Any] | None:
    if not line.startswith("{"):
        return None
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
