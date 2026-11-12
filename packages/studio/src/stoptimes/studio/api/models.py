"""`/api/models…` and `/api/pins…` (docs/UI_DESIGN.md §4): registry, cards, pins, promote, rollback.

Roles are enforced centrally by `auth.AuthMiddleware` (POSTs need an operator).
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Annotated, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request
from stoptimes.studio.api.deps import current_user
from stoptimes.studio.models_service import ModelsError, ModelsService
from stoptimes.studio.schemas import (
    CurveResponse,
    Me,
    ModelDetail,
    ModelList,
    PinList,
    PromoteRequest,
    PromoteResult,
    RollbackRequest,
    RollbackResult,
)

router = APIRouter(prefix="/api", tags=["models"])

T = TypeVar("T")


def get_models(request: Request) -> ModelsService:
    service = getattr(request.app.state, "models_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="the models service is not running")
    return service


Service = Annotated[ModelsService, Depends(get_models)]
User = Annotated[Me, Depends(current_user)]


async def _answer(call: Awaitable[T]) -> T:
    try:
        return await call
    except ModelsError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None


@router.get("/models", response_model=ModelList)
async def list_models(
    service: Service,
    source: str | None = None,
    route: str | None = None,
    family: str | None = None,
    refresh: bool = False,
) -> ModelList:
    return await _answer(service.list_models(source, route, family, refresh))


@router.get("/models/{artifact_id}", response_model=ModelDetail)
async def get_model(artifact_id: str, service: Service) -> ModelDetail:
    return await _answer(service.detail(artifact_id))


@router.get("/models/{artifact_id}/curve", response_model=CurveResponse)
async def get_curve(artifact_id: str, service: Service) -> CurveResponse:
    return await _answer(service.curve(artifact_id))


@router.post("/models/{artifact_id}/promote", response_model=PromoteResult)
async def promote(
    artifact_id: str, body: PromoteRequest, service: Service, user: User
) -> PromoteResult:
    return await _answer(service.promote(artifact_id, body, user.name))


@router.get("/pins", response_model=PinList)
async def list_pins(service: Service, source: str | None = None) -> PinList:
    return await _answer(service.pins(source))


@router.post("/pins/rollback", response_model=RollbackResult)
async def rollback(body: RollbackRequest, service: Service, user: User) -> RollbackResult:
    return await _answer(service.rollback(body, user.name))
