"""The Train area's reads (docs/UI_DESIGN.md §4): the experiment plan and the builder's options.

The plan is what `stoptimes train run <file> --dry-run` prints (the real CLI, so it matches by
construction). Options come from `stoptimes.train.tui.registries`, imported lazily and cached.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stoptimes.core.registry import RegistryBackend, open_registry
from stoptimes.core.tracking import tracking_uri
from stoptimes.studio import experiments, models_cli, train_datasets
from stoptimes.studio.jobs.registry import CLI_PREFIX
from stoptimes.studio.jobs.train_run import train_installed
from stoptimes.studio.models_service import registry_info
from stoptimes.studio.schemas import (
    DatasetCheck,
    ExperimentPlan,
    FamilyOption,
    NamedOption,
    ParamOption,
    RegistryInfo,
    TrainDatasets,
    TrainOptions,
)

PLAN_TIMEOUT_S = 60.0
NO_TRAIN = "the train package (stoptimes.train) is not installed on this server"
NEEDS_DIRECTORY = "training from Studio needs a directory registry; set STOPTIMES_REGISTRY to one"
_ID_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._=-]*$")


def artifact_id_for(name: str) -> str:
    """The artifact id a run of `name` writes (mirrors `_sanitize_artifact_id` in train)."""
    if _ID_OK.match(name):
        return name
    sanitized = re.sub(r"[^A-Za-z0-9._=-]", "-", name).lstrip("._=-") or "experiment"
    return sanitized if sanitized[0].isalnum() else f"a-{sanitized}"


def run_blocker(info: RegistryInfo) -> str | None:
    """Why a run cannot start from Studio, or None."""
    if not train_installed():
        return NO_TRAIN
    return None if info.kind == "directory" else NEEDS_DIRECTORY


def plan_argv(path: Path) -> list[str]:
    return [*CLI_PREFIX, "train", "run", str(path), "--dry-run"]


def _parse_plan(stdout: str) -> dict[str, Any]:
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        raise models_cli.CliError(502, "the CLI did not print the expected plan")
    return value


def _dataset_paths(name: str) -> list[Path]:
    try:
        from stoptimes.models.common.data import _default_dataset_search_paths
    except ImportError:
        return []
    return [Path(p) for p in _default_dataset_search_paths(name)]


def check_datasets(names: list[str]) -> list[DatasetCheck]:
    """Best effort, loading nothing: the data catalog first, then the dataset directories."""
    from stoptimes.core.catalog.store import Catalog

    checks: list[DatasetCheck] = []
    for name in names:
        where: str | None = None
        try:
            if Catalog().get(name) is not None:
                where = "catalog"
            elif any(p.exists() for p in _dataset_paths(name)):
                where = "dataset dir"
        except Exception:  # noqa: BLE001 - a check never fails the plan
            where = None
        checks.append(DatasetCheck(name=name, found=where is not None, where=where))
    return checks


def _named(items: Any) -> list[NamedOption]:
    return [
        NamedOption(
            name=i.name,
            description=getattr(i, "description", ""),
            tags=list(getattr(i, "tags", ())),
        )
        for i in items
    ]


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return repr(value)
    return value


def _family(info: Any) -> FamilyOption:
    params = [
        ParamOption(
            name=p.name,
            default=_jsonable(p.default),
            type_hint=p.type_hint,
            description=p.description,
            tunable=p.tunable,
        )
        for p in info.params
    ]
    return FamilyOption(name=info.name, description=info.description, params=params)


def _load_options() -> TrainOptions:
    """The builder's choices; `available=False` with a reason when train cannot be imported."""
    placeholder = RegistryInfo(uri="", kind="directory", can_promote=False)
    try:
        from stoptimes.core.contracts.experiment import DEFAULT_BASELINES
        from stoptimes.train.tui import registries
    except Exception as exc:  # noqa: BLE001 - a missing optional dependency, whatever its type
        reason = NO_TRAIN if not train_installed() else f"train options failed to load: {exc}"
        return TrainOptions(available=False, reason=reason, registry=placeholder, can_run=False)
    return TrainOptions(
        available=True,
        targets=_named(registries.list_targets()),
        families=[_family(f) for f in registries.list_model_families()],
        baselines=_named(registries.list_baselines()),
        default_baselines=list(DEFAULT_BASELINES),
        features=_named(registries.list_features()),
        registry=placeholder,
        can_run=False,
    )


@dataclass
class TrainService:
    """Plan and options; the registry is opened per request like the Models service."""

    registry_factory: Callable[[], RegistryBackend] = open_registry
    _options: TrainOptions | None = None

    async def _registry(self) -> RegistryBackend:
        try:
            return await asyncio.to_thread(self.registry_factory)
        except Exception as exc:  # noqa: BLE001 - the URI may carry credentials: type only
            detail = f"the model registry could not be opened ({type(exc).__name__})"
            raise experiments.ExperimentError(502, detail) from None

    async def plan(self, name: str) -> ExperimentPlan:
        path = experiments.path_of(name)
        doc = experiments.get_experiment(name)  # 404 / 409 before spawning anything
        await asyncio.to_thread(train_datasets.check_features, doc.experiment)
        try:
            outcome = await models_cli.run_cli(plan_argv(path), PLAN_TIMEOUT_S)
            plan = _parse_plan(outcome.stdout)
        except models_cli.CliError as exc:
            raise experiments.ExperimentError(exc.status_code, exc.detail) from None
        reg = await self._registry()
        info = registry_info(reg)
        artifact_id = artifact_id_for(name)
        exists = await asyncio.to_thread(reg.exists, artifact_id)
        data = plan.get("data") or {}
        # As `resolve_dataset`: named datasets win; sources are only read without them.
        names = list(data.get("datasets") or data.get("sources") or [])
        reason = run_blocker(info)
        return ExperimentPlan(
            plan=plan,
            artifact_id=artifact_id,
            artifact_exists=exists,
            registry=info,
            can_run=reason is None,
            reason=reason,
            datasets=await asyncio.to_thread(check_datasets, names),
        )

    async def options(self) -> TrainOptions:
        reg = await self._registry()
        info = registry_info(reg)
        if self._options is None:
            self._options = await asyncio.to_thread(_load_options)
        reason = run_blocker(info)
        return self._options.model_copy(
            update={
                "registry": info,
                "can_run": self._options.available and reason is None,
                "tracking": tracking_uri() is not None,
            }
        )

    async def datasets(self) -> TrainDatasets:
        try:
            found = await asyncio.to_thread(train_datasets.trainable_datasets)
        except (OSError, ValueError) as exc:
            raise experiments.ExperimentError(
                500, f"the data catalog cannot be read: {exc}"
            ) from None
        return TrainDatasets(datasets=found)
