"""Which job kinds exist, and how the server turns `kind` + `config` into argv.

Clients send a kind and a config; a builder validates the config and returns
the exact command line (docs/UI_DESIGN.md §2 rule 5, §3.3). Clients never send
argv or filesystem paths. A kind without a builder is registered as "not
available yet" so `/api/capabilities` can say so and `POST /api/jobs` refuses it.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stoptimes.core.catalog.models import DatasetEntry
from stoptimes.core.catalog.store import Catalog
from stoptimes.core.registry import RegistryBackend
from stoptimes.studio.schemas import JobKind

# `python -m stoptimes.cli.main` is the `stoptimes` console script
# (`[project.scripts] stoptimes = "stoptimes.cli.main:app"`), run with the
# interpreter the API itself runs on so the job sees the same environment.
CLI_PREFIX: tuple[str, ...] = (sys.executable, "-m", "stoptimes.cli.main")

# Training and frame building use every core; these run one at a time by default.
HEAVY_KINDS = frozenset(
    {
        JobKind.TRAIN_RUN,
        JobKind.DATA_ARRIVALS,
        JobKind.DATA_FRAME,
        JobKind.RECORD_COMPACT,
        JobKind.VAL_REPLAY,
        JobKind.VAL_WALK_FORWARD,
    }
)


class JobConfigError(ValueError):
    """The config cannot be turned into a command. `detail` is safe to show a client."""

    def __init__(self, detail: Any) -> None:
        super().__init__(str(detail))
        self.detail = detail


def _catalog_lookup(name: str) -> DatasetEntry | None:
    return Catalog().get(name)


@dataclass(frozen=True)
class BuildContext:
    """What a builder may use besides the client's config."""

    job_dir: Path
    dataset_lookup: Callable[[str], DatasetEntry | None] = _catalog_lookup
    """Resolve a registered dataset name (the data catalog by default)."""
    experiments_dir: Path | None = None
    """Where saved experiments live; None = `<stoptimes_root()>/experiments`."""
    registry_factory: Callable[[], RegistryBackend] | None = None
    """Opens the model registry; None = `open_registry()` (`$STOPTIMES_REGISTRY`)."""


@dataclass(frozen=True)
class BuiltCommand:
    argv: list[str]
    config: dict[str, Any]
    """The validated, normalised config stored with the job (`config.yaml`)."""
    files: Mapping[str, str] = field(default_factory=dict)
    """Text files (name -> content) the runner writes into the job folder once it exists."""


Builder = Callable[[Mapping[str, Any], BuildContext], BuiltCommand]
Collector = Callable[[Path], "dict[str, Any] | None"]
"""Reads a finished job's folder and returns its `result`, or None when there is none."""


@dataclass(frozen=True)
class JobSpec:
    kind: JobKind
    heavy: bool
    builder: Builder | None = None
    collector: Collector | None = None
    """Optional: builds `result` from files the command left in the job folder."""
    reason: str | None = None
    """Why the kind is unavailable; `None` when it has a builder."""

    @property
    def available(self) -> bool:
        return self.builder is not None


Registry = Mapping[JobKind, JobSpec]


def not_available(kind: JobKind, reason: str = "not available yet") -> JobSpec:
    return JobSpec(kind=kind, heavy=kind in HEAVY_KINDS, builder=None, reason=reason)


def _train_spec() -> JobSpec:
    from stoptimes.studio.jobs.train_run import (
        TRAIN_UNAVAILABLE,
        build_train_run,
        collect_train_run,
        train_installed,
    )

    if not train_installed():
        return not_available(JobKind.TRAIN_RUN, TRAIN_UNAVAILABLE)
    return JobSpec(
        kind=JobKind.TRAIN_RUN, heavy=True, builder=build_train_run, collector=collect_train_run
    )


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _data_specs() -> dict[JobKind, JobSpec]:
    """The Data area's kinds (phase 4): build, diagnose and compact."""
    from stoptimes.studio.jobs.data_arrivals import build_data_arrivals, collect_build
    from stoptimes.studio.jobs.data_diagnose import build_data_diagnose, collect_data_diagnose
    from stoptimes.studio.jobs.data_frame import build_data_frame
    from stoptimes.studio.jobs.record_compact import build_record_compact

    def spec(kind: JobKind, builder: Builder, collector: Collector | None = None) -> JobSpec:
        return JobSpec(kind=kind, heavy=kind in HEAVY_KINDS, builder=builder, collector=collector)

    compact = (
        spec(JobKind.RECORD_COMPACT, build_record_compact)
        if _installed("stoptimes.record")
        else not_available(JobKind.RECORD_COMPACT, "not available: stoptimes.record is missing")
    )
    return {
        JobKind.DATA_ARRIVALS: spec(JobKind.DATA_ARRIVALS, build_data_arrivals, collect_build),
        JobKind.DATA_FRAME: spec(JobKind.DATA_FRAME, build_data_frame, collect_build),
        JobKind.DATA_DIAGNOSE: spec(
            JobKind.DATA_DIAGNOSE, build_data_diagnose, collect_data_diagnose
        ),
        JobKind.RECORD_COMPACT: compact,
    }


def default_registry() -> dict[JobKind, JobSpec]:
    """Every `JobKind`; `val.replay`, the Data kinds and `train.run` (if installed) run."""
    from stoptimes.studio.jobs.val_replay import build_val_replay, collect_val_replay

    registry = {kind: not_available(kind, "not available yet (later phase)") for kind in JobKind}
    return {
        **registry,
        JobKind.VAL_REPLAY: JobSpec(
            kind=JobKind.VAL_REPLAY,
            heavy=True,
            builder=build_val_replay,
            collector=collect_val_replay,
        ),
        **_data_specs(),
        JobKind.TRAIN_RUN: _train_spec(),
    }


def with_spec(registry: Registry, spec: JobSpec) -> dict[JobKind, JobSpec]:
    """A copy of `registry` with `spec` added or replaced (used by tests)."""
    return {**registry, spec.kind: spec}
