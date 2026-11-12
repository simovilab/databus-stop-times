"""`/api/capabilities` and `/api/me`."""

from __future__ import annotations

import importlib.util
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from stoptimes.studio import agencies
from stoptimes.studio.api.deps import current_user, get_runner
from stoptimes.studio.config import get_settings
from stoptimes.studio.jobs.runner import JobRunner
from stoptimes.studio.schemas import JobKind, Me, SourcesCapability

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
    sources: SourcesCapability
    max_upload_mb: int
    max_fetch_mb: int


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # a missing parent package
        return False


@router.get("/capabilities", response_model=Capabilities)
async def capabilities(
    request: Request, runner: Annotated[JobRunner, Depends(get_runner)]
) -> Capabilities:
    settings = get_settings()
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
        sources=agencies.capability(agencies.write_dir(request.app.state)),
        max_upload_mb=settings.max_upload_mb,
        max_fetch_mb=settings.max_fetch_mb,
    )


@router.get("/me", response_model=Me)
async def me(user: Annotated[Me, Depends(current_user)]) -> Me:
    return user
