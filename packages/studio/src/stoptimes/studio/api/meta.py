"""`/api/capabilities` and `/api/me`."""

from __future__ import annotations

import importlib.util
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from stoptimes.studio.api.deps import current_user, get_runner
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import JobKind

router = APIRouter(prefix="/api", tags=["meta"])

# name shown to clients -> module whose presence means it is installed
PACKAGES: dict[str, str] = {
    "core": "stoptimes.core",
    "models": "stoptimes.models",
    "record": "stoptimes.record",
    "train": "stoptimes.train",
    "serve": "stoptimes.serve",
    "val": "stoptimes.val",
    "cli": "stoptimes.cli",
    "studio": "stoptimes.studio",
}
EXTRAS: dict[str, str] = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "mlflow": "mlflow",
    "tui": "textual",
}


class KindCapability(BaseModel):
    kind: JobKind
    available: bool
    heavy: bool
    reason: str | None = None


class Capabilities(BaseModel):
    packages: dict[str, bool]
    extras: dict[str, bool]
    jobs: list[KindCapability]


class Me(BaseModel):
    name: str
    role: str


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # a missing parent package
        return False


@router.get("/capabilities", response_model=Capabilities)
async def capabilities(runner: Annotated[JobRunner, Depends(get_runner)]) -> Capabilities:
    jobs = []
    for kind in JobKind:
        spec = runner.spec(kind)
        jobs.append(
            KindCapability(
                kind=kind,
                available=spec is not None and spec.available,
                heavy=spec.heavy if spec is not None else True,
                reason=None
                if spec is not None and spec.available
                else (spec.reason if spec is not None else "unknown job kind"),
            )
        )
    return Capabilities(
        packages={name: _installed(mod) for name, mod in PACKAGES.items()},
        extras={name: _installed(mod) for name, mod in EXTRAS.items()},
        jobs=jobs,
    )


@router.get("/me", response_model=Me)
async def me(user: Annotated[dict[str, str], Depends(current_user)]) -> Me:
    return Me(**user)
