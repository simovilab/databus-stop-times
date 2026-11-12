"""`/api/sources/{name}` (agency files) and `/api/sources/check` (docs/UI_DESIGN.md §4).

`GET /api/sources` (the list) is val's and unchanged. Roles are enforced centrally by
`auth.AuthMiddleware`: POST, PUT and DELETE need an operator; a viewer may read a source, with
header and auth values hidden.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from stoptimes.studio import agencies, feed_check
from stoptimes.studio.api.deps import current_user
from stoptimes.studio.fetch import FetchError
from stoptimes.studio.schemas import FeedCheck, FeedCheckRequest, Me, Role, SourceDoc

router = APIRouter(prefix="/api", tags=["sources"])
logger = logging.getLogger(__name__)
User = Annotated[Me, Depends(current_user)]


def _fail(exc: agencies.AgencyError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/sources/check", response_model=FeedCheck)
async def check_source(body: FeedCheckRequest, user: User) -> FeedCheck:
    try:
        result = await asyncio.to_thread(feed_check.check_feed, body.url, body.kind)
    except FetchError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from None
    logger.info("feed checked by %s (host %s)", user.name, result.host)
    return result


@router.get("/sources/{name}", response_model=SourceDoc)
def get_source(name: str, request: Request, user: User) -> SourceDoc:
    try:
        return agencies.get(request.app.state, name, reveal=user.role is Role.OPERATOR)
    except agencies.AgencyError as exc:
        raise _fail(exc) from None


@router.post("/sources", response_model=SourceDoc, status_code=201)
def create_source(body: dict[str, Any], request: Request, user: User) -> SourceDoc:
    try:
        doc = agencies.create(request.app.state, body)
    except agencies.AgencyError as exc:
        raise _fail(exc) from None
    logger.info("source %s created by %s", doc.name, user.name)
    return doc


@router.put("/sources/{name}", response_model=SourceDoc)
def put_source(name: str, body: dict[str, Any], request: Request, user: User) -> SourceDoc:
    try:
        doc = agencies.replace(request.app.state, name, body)
    except agencies.AgencyError as exc:
        raise _fail(exc) from None
    logger.info("source %s saved by %s", name, user.name)
    return doc


@router.delete("/sources/{name}", status_code=204)
def delete_source(name: str, request: Request, user: User) -> Response:
    try:
        agencies.delete(request.app.state, name)
    except agencies.AgencyError as exc:
        raise _fail(exc) from None
    logger.info("source %s deleted by %s", name, user.name)
    return Response(status_code=204)
