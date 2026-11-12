"""`/api/datasets…`, `/api/recorders…` and `/api/data/options` (docs/UI_DESIGN.md §4).

Roles are enforced centrally by `auth.AuthMiddleware` (POST and DELETE need an operator).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from stoptimes.studio import recorders
from stoptimes.studio.api.deps import current_user
from stoptimes.studio.data_service import DataError, DataService
from stoptimes.studio.schemas import (
    DataOptions,
    DatasetDetail,
    DatasetDiagnosis,
    DatasetList,
    DatasetRegister,
    DatasetSummary,
    Me,
    RecorderList,
    RecorderStatus,
)

router = APIRouter(prefix="/api", tags=["data"])
logger = logging.getLogger(__name__)


def get_data(request: Request) -> DataService:
    service = getattr(request.app.state, "data_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="the data service is not running")
    return service


Service = Annotated[DataService, Depends(get_data)]
User = Annotated[Me, Depends(current_user)]


def _fail(exc: DataError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.get("/datasets", response_model=DatasetList)
def list_datasets(service: Service) -> DatasetList:
    try:
        return service.list_datasets()
    except DataError as exc:
        raise _fail(exc) from None


@router.get("/datasets/{name}", response_model=DatasetDetail)
async def dataset_detail(
    name: str,
    service: Service,
    static: Annotated[str | None, Query(description="static dataset for trip match")] = None,
    gap_threshold_s: Annotated[float, Query(gt=0)] = 300.0,
) -> DatasetDetail:
    try:
        return await service.detail(name, static, gap_threshold_s)
    except DataError as exc:
        raise _fail(exc) from None


@router.get("/datasets/{name}/diagnosis", response_model=DatasetDiagnosis)
def dataset_diagnosis(name: str, service: Service) -> DatasetDiagnosis:
    try:
        return service.diagnosis(name)
    except DataError as exc:
        raise _fail(exc) from None


@router.post("/datasets", response_model=DatasetSummary, status_code=201)
async def register_dataset(body: DatasetRegister, service: Service, user: User) -> DatasetSummary:
    try:
        summary = await service.register(body)
    except DataError as exc:
        raise _fail(exc) from None
    logger.info("dataset %s registered by %s", body.name, user.name)
    return summary


@router.delete("/datasets/{name}", status_code=204)
def remove_dataset(name: str, service: Service, user: User) -> Response:
    try:
        service.remove(name)
    except DataError as exc:
        raise _fail(exc) from None
    logger.info("dataset %s removed from the catalog by %s", name, user.name)
    return Response(status_code=204)


@router.get("/data/options", response_model=DataOptions)
def data_options(service: Service) -> DataOptions:
    try:
        return service.options()
    except DataError as exc:
        raise _fail(exc) from None


@router.get("/recorders", response_model=RecorderList)
async def list_recorders() -> RecorderList:
    try:
        return await asyncio.to_thread(recorders.list_recorders)
    except DataError as exc:
        raise _fail(exc) from None


@router.get("/recorders/{name}", response_model=RecorderStatus)
async def recorder_status(name: str) -> RecorderStatus:
    try:
        return await asyncio.to_thread(recorders.recorder_status, name)
    except DataError as exc:
        raise _fail(exc) from None
