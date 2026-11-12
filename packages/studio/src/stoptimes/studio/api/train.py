"""`/api/experiments…` and `/api/train/options` (docs/UI_DESIGN.md §4): experiments, plan, options.

Roles are enforced centrally by `auth.AuthMiddleware` (PUT and DELETE need an operator).
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from stoptimes.studio import experiments
from stoptimes.studio.api.deps import current_user
from stoptimes.studio.schemas import (
    ExperimentDoc,
    ExperimentList,
    ExperimentPlan,
    ExperimentPut,
    Me,
    TrainDatasets,
    TrainOptions,
)
from stoptimes.studio.train_service import TrainService

router = APIRouter(prefix="/api", tags=["train"])
logger = logging.getLogger(__name__)


def get_train(request: Request) -> TrainService:
    service = getattr(request.app.state, "train_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="the train service is not running")
    return service


Service = Annotated[TrainService, Depends(get_train)]
User = Annotated[Me, Depends(current_user)]


def _fail(exc: experiments.ExperimentError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.get("/experiments", response_model=ExperimentList)
def list_experiments() -> ExperimentList:
    return ExperimentList(experiments=experiments.list_experiments())


@router.get("/experiments/{name}", response_model=ExperimentDoc)
def get_experiment(name: str) -> ExperimentDoc:
    try:
        return experiments.get_experiment(name)
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None


@router.put("/experiments/{name}", response_model=ExperimentDoc)
def put_experiment(name: str, body: ExperimentPut, user: User) -> ExperimentDoc:
    try:
        doc = experiments.put_experiment(name, body.experiment)
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None
    logger.info("experiment %s saved by %s", name, user.name)
    return doc


@router.delete("/experiments/{name}", status_code=204)
def delete_experiment(name: str, user: User) -> Response:
    try:
        experiments.delete_experiment(name)
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None
    logger.info("experiment %s deleted by %s", name, user.name)
    return Response(status_code=204)


@router.get("/experiments/{name}/plan", response_model=ExperimentPlan)
async def experiment_plan(name: str, service: Service) -> ExperimentPlan:
    try:
        return await service.plan(name)
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None


@router.get("/train/options", response_model=TrainOptions)
async def train_options(service: Service) -> TrainOptions:
    try:
        return await service.options()
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None


@router.get("/train/datasets", response_model=TrainDatasets)
async def train_datasets(service: Service) -> TrainDatasets:
    try:
        return await service.datasets()
    except experiments.ExperimentError as exc:
        raise _fail(exc) from None
