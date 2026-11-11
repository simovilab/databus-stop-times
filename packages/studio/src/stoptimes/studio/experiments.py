"""Saved experiments (docs/UI_DESIGN.md §4): `<experiments dir>/<name>.yaml`.

The file is what `stoptimes train run` takes. `put` validates with the real `Experiment`
contract and the feature registry, then writes atomically with `dump_experiment`. Paths are
only ever built from a name that matches `EXPERIMENT_NAME_PATTERN`.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from stoptimes.core.contracts.experiment import Experiment, dump_experiment, load_experiment
from stoptimes.core.features import registry as feature_registry
from stoptimes.studio.config import experiments_dir
from stoptimes.studio.schemas import (
    EXPERIMENT_NAME_PATTERN,
    ExperimentDoc,
    ExperimentSummary,
)

SUFFIX = ".yaml"
_NAME = re.compile(EXPERIMENT_NAME_PATTERN)


class ExperimentError(RuntimeError):
    """A failure the API reports with `status_code` and `detail` (a string or a 422 list)."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def problem(loc: list[str | int], msg: str, kind: str = "value_error") -> dict[str, Any]:
    return {"loc": loc, "msg": msg, "type": kind}


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise ExperimentError(422, [problem(["name"], f"{name!r} is not a valid experiment name")])
    return name


def path_of(name: str, directory: Path | None = None) -> Path:
    return (
        directory if directory is not None else experiments_dir()
    ) / f"{check_name(name)}{SUFFIX}"


def _modified(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _summary(path: Path) -> ExperimentSummary:
    name = path.name[: -len(SUFFIX)]
    modified = _modified(path)
    try:
        exp = load_experiment(path)
    except (ValidationError, yaml.YAMLError, OSError, ValueError) as exc:
        text = " ".join(str(exc).split())[:300]
        return ExperimentSummary(name=name, modified_at=modified, valid=False, problem=text)
    return ExperimentSummary(
        name=name,
        family=exp.model.family,
        target=exp.target,
        sources=list(exp.data.sources),
        datasets=list(exp.data.datasets),
        n_features=len(exp.features),
        split_kind=exp.split.kind,
        modified_at=modified,
    )


def list_experiments(directory: Path | None = None) -> list[ExperimentSummary]:
    """Every saved experiment, newest first; a file that no longer loads has `valid=False`."""
    root = directory if directory is not None else experiments_dir()
    if not root.is_dir():
        return []
    paths = [
        p
        for p in root.glob(f"*{SUFFIX}")
        if p.is_file() and _NAME.fullmatch(p.name[: -len(SUFFIX)])
    ]
    paths.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return [_summary(p) for p in paths]


def get_experiment(name: str, directory: Path | None = None) -> ExperimentDoc:
    path = path_of(name, directory)
    try:
        text = path.read_text(encoding="utf-8")
        experiment = load_experiment(path)
        modified = _modified(path)
    except FileNotFoundError:
        raise ExperimentError(404, f"no experiment named {name!r}") from None
    except (ValidationError, yaml.YAMLError, OSError, ValueError) as exc:
        raise ExperimentError(409, f"experiment {name!r} no longer loads: {exc}") from None
    return ExperimentDoc(
        name=name,
        experiment=experiment.model_dump(mode="json"),
        yaml=text,
        modified_at=modified,
    )


def _pydantic_problems(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        problem(list(err["loc"]), err["msg"], err["type"])
        for err in exc.errors(include_url=False, include_context=False, include_input=False)
    ]


def _feature_problems(features: list[str]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for index, feature in enumerate(features):
        try:
            feature_registry.get(feature)
        except feature_registry.FeatureNotFoundError:
            found.append(problem(["features", index], f"unknown feature {feature!r}"))
    return found


def validate(name: str, raw: dict[str, Any]) -> Experiment:
    """The `Experiment` for `raw`, or an `ExperimentError(422, [...])` listing every problem."""
    try:
        experiment = Experiment.model_validate(raw)
    except ValidationError as exc:
        raise ExperimentError(422, _pydantic_problems(exc)) from None
    found = _feature_problems(experiment.features)
    if experiment.name != name:
        msg = f"name must equal the path name {name!r}, got {experiment.name!r}"
        found.insert(0, problem(["name"], msg))
    if found:
        raise ExperimentError(422, found)
    return experiment


def put_experiment(name: str, raw: dict[str, Any], directory: Path | None = None) -> ExperimentDoc:
    path = path_of(name, directory)
    experiment = validate(name, raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        dump_experiment(experiment, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return get_experiment(name, directory)


def delete_experiment(name: str, directory: Path | None = None) -> None:
    try:
        path_of(name, directory).unlink()
    except FileNotFoundError:
        raise ExperimentError(404, f"no experiment named {name!r}") from None
