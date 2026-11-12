"""The Models area (docs/UI_DESIGN.md §4): registry reads in-process, pin changes via the CLI.

The registry is `stoptimes.core.registry.open_registry()` (`$STOPTIMES_REGISTRY`), opened per
request so the environment is read at request time. Listings run in a worker thread (an MLflow
registry does network I/O) and are cached for `CACHE_TTL_S` per registry URI.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from stoptimes.core.contracts.artifact import METADATA_FILENAME, ArtifactMetadata, artifact_dir
from stoptimes.core.registry import FilesystemRegistry, RegistryBackend, open_registry
from stoptimes.studio import models_cli, profiles
from stoptimes.studio.schemas import (
    CurveResponse,
    HorizonScoreOut,
    ModelDetail,
    ModelList,
    ModelSummary,
    Pin,
    PinList,
    PinRef,
    PromoteRequest,
    PromoteResult,
    RegistryInfo,
    RollbackRequest,
    RollbackResult,
    TrainingCurve,
)

logger = logging.getLogger(__name__)

CACHE_TTL_S = 30.0
CURVE_FILENAME = "training_curve.json"  # written by stoptimes.train.curve
MLFLOW_PREFIX = "mlflow+"
NOT_A_DIRECTORY = (
    "promote and rollback edit agency profiles next to a registry directory, like the CLI; "
    "this server uses an MLflow registry, so set STOPTIMES_REGISTRY to a directory to promote here"
)


class ModelsError(RuntimeError):
    """A failure the API reports with `status_code` and `detail`."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class Listing:
    info: RegistryInfo
    metas: tuple[ArtifactMetadata, ...]
    skipped: tuple[str, ...]
    at: float

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(m.artifact_id for m in self.metas)


@cache
def _artifact_id_re() -> re.Pattern[str]:
    pattern = ArtifactMetadata.model_json_schema()["properties"]["artifact_id"]["pattern"]
    return re.compile(pattern)


def check_artifact_id(artifact_id: str) -> None:
    if not _artifact_id_re().match(artifact_id):
        raise ModelsError(422, f"{artifact_id!r} is not a valid artifact id")


def _redact(uri: str) -> str:
    """Drop any user:password from an MLflow URI before it is shown to a client."""
    prefix = MLFLOW_PREFIX if uri.startswith(MLFLOW_PREFIX) else ""
    parts = urlsplit(uri[len(prefix) :])
    if parts.username is None and parts.password is None:
        return uri
    host = parts.hostname or ""
    netloc = f"{host}:{parts.port}" if parts.port else host
    return prefix + urlunsplit(parts._replace(netloc=netloc))


def registry_info(reg: RegistryBackend) -> RegistryInfo:
    if isinstance(reg, FilesystemRegistry):
        return RegistryInfo(uri=reg.uri, kind="directory", can_promote=True)
    return RegistryInfo(
        uri=_redact(reg.uri), kind="mlflow", can_promote=False, reason=NOT_A_DIRECTORY
    )


def summary(meta: ArtifactMetadata, pinned: dict[str, list[PinRef]]) -> ModelSummary:
    return ModelSummary(
        artifact_id=meta.artifact_id,
        family=meta.family,
        scope=meta.scope.level.value,
        source_id=meta.scope.source_id,
        routes=list(meta.scope.route_ids),
        metric=meta.metrics.get("test_mae_seconds"),
        created=meta.provenance.created_at,
        pinned_as=pinned.get(meta.artifact_id, []),
    )


def _matches(
    meta: ArtifactMetadata, source: str | None, route: str | None, family: str | None
) -> bool:
    """The filters of `stoptimes models list`."""
    if family and meta.family != family:
        return False
    if source and meta.scope.source_id not in (None, source):
        return False
    return not (route and route not in meta.scope.route_ids)


def _pinned_as() -> dict[str, list[PinRef]]:
    pinned: dict[str, list[PinRef]] = {}
    for row in profiles.current_pins(profiles.sources_dir()):
        if row.artifact_id is not None:
            pinned.setdefault(str(row.artifact_id), []).append(
                PinRef(source=row.source, pin=row.pin)
            )
    return pinned


def _detail(meta: ArtifactMetadata, reg: RegistryBackend) -> ModelDetail:
    return ModelDetail(
        summary=summary(meta, _pinned_as()),
        target=meta.target,
        format=meta.format.value,
        features=list(meta.features),
        params=dict(meta.params),
        data=meta.data.model_dump(mode="json"),
        provenance=meta.provenance.model_dump(mode="json"),
        metrics=dict(meta.metrics),
        scores_by_horizon=[HorizonScoreOut(**s.model_dump()) for s in meta.scores_by_horizon],
        tags=list(meta.tags),
        card=reg.card(meta.artifact_id),
        location=reg.describe(meta.artifact_id),
        registry=registry_info(reg),
    )


@dataclass
class ModelsService:
    """Owns the listing cache and the lock that serializes promote and rollback."""

    registry_factory: Callable[[], RegistryBackend] = open_registry
    ttl: float = CACHE_TTL_S
    clock: Callable[[], float] = time.monotonic
    _cache: dict[str, Listing] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def invalidate(self) -> None:
        self._cache = {}

    async def _call(self, fn: Callable[[], object], what: str) -> object:
        try:
            return await asyncio.to_thread(fn)
        except ModelsError:
            raise
        except Exception as exc:  # noqa: BLE001 - a remote registry fails in many ways
            logger.warning("registry %s failed: %r", what, exc)
            # The exception text can carry the tracking URI (and its credentials): keep it
            # in the server log and give the client only its type.
            detail = f"the model registry could not be read ({what}: {type(exc).__name__})"
            raise ModelsError(502, detail) from None

    async def registry(self) -> RegistryBackend:
        return await self._call(self.registry_factory, "open")  # type: ignore[return-value]

    async def listing(self, *, refresh: bool = False) -> tuple[RegistryBackend, Listing]:
        reg = await self.registry()
        cached = self._cache.get(reg.uri)
        if cached is not None and not refresh and self.clock() - cached.at < self.ttl:
            return reg, cached
        skipped: list[str] = []

        def _list() -> list[ArtifactMetadata]:
            return reg.list(
                strict=False, on_skip=lambda name, exc: skipped.append(f"{name}: {exc}")
            )

        metas = await self._call(_list, "list")
        listing = Listing(registry_info(reg), tuple(metas), tuple(skipped), self.clock())  # type: ignore[arg-type]
        self._cache = {**self._cache, reg.uri: listing}
        return reg, listing

    async def list_models(
        self, source: str | None, route: str | None, family: str | None, refresh: bool
    ) -> ModelList:
        _, listing = await self.listing(refresh=refresh)
        pinned = await asyncio.to_thread(_pinned_as)
        rows = [summary(m, pinned) for m in listing.metas if _matches(m, source, route, family)]
        return ModelList(registry=listing.info, models=rows, skipped=list(listing.skipped))

    async def detail(self, artifact_id: str) -> ModelDetail:
        check_artifact_id(artifact_id)
        reg = await self.registry()
        meta = await self._call(lambda: reg.get(artifact_id), "get")
        if meta is None:
            raise ModelsError(404, f"no artifact {artifact_id!r} in the registry")
        return await self._call(lambda: _detail(meta, reg), "card")  # type: ignore[arg-type,return-value]

    async def curve(self, artifact_id: str) -> CurveResponse:
        """The training curve saved with the artifact; `curve` is null when it has none."""
        check_artifact_id(artifact_id)
        reg = await self.registry()
        meta = await self._call(lambda: reg.get(artifact_id), "get")
        if meta is None:
            raise ModelsError(404, f"no artifact {artifact_id!r} in the registry")

        def _read() -> CurveResponse:
            path = artifact_dir(reg.local_root(meta), artifact_id) / CURVE_FILENAME  # type: ignore[arg-type]
            try:
                raw = json.loads(path.read_text("utf-8"))
                return CurveResponse(curve=TrainingCurve.model_validate(raw))
            except (OSError, ValueError):  # absent (another family, an older run) or unreadable
                return CurveResponse()

        return await self._call(_read, "curve")  # type: ignore[return-value]

    async def pins(self, source: str | None) -> PinList:
        directory = profiles.sources_dir()
        sources = profiles.list_sources(directory)
        if source is not None and source not in sources:
            raise ModelsError(404, f"no agency profile {source!r} in the profile directory")
        reg, listing = await self.listing()
        rows: list[Pin] = []
        for name in [source] if source is not None else sources:
            try:
                found = profiles.pin_rows(directory, name)
            except profiles.ProfileError as exc:
                if source is not None:
                    raise ModelsError(409, str(exc)) from None
                logger.warning("skipping pins of %s: %s", name, exc)
                continue
            rows.extend(_pin(row, reg, listing) for row in found)
        return PinList(sources=sources, pins=rows)

    def _directory(self, reg: RegistryBackend) -> Path:
        if not isinstance(reg, FilesystemRegistry):
            raise ModelsError(409, NOT_A_DIRECTORY)
        return reg.root

    async def promote(self, artifact_id: str, body: PromoteRequest, who: str) -> PromoteResult:
        check_artifact_id(artifact_id)
        if body.confirm != artifact_id:
            raise ModelsError(422, "confirm must equal the artifact id")
        root = self._directory(await self.registry())
        argv = models_cli.promote_argv(
            artifact_id, body.pin, body.source, root, profiles.sources_dir()
        )
        outcome = await self._mutate(argv)
        logger.info("promote %s as %s for %s by %s", artifact_id, body.pin, body.source, who)
        return PromoteResult.model_validate(outcome.json())

    async def rollback(self, body: RollbackRequest, who: str) -> RollbackResult:
        if body.confirm != body.pin:
            raise ModelsError(422, "confirm must equal the pin")
        root = self._directory(await self.registry())
        argv = models_cli.rollback_argv(body.pin, body.source, root, profiles.sources_dir())
        outcome = await self._mutate(argv)
        logger.info("rollback %s for %s by %s", body.pin, body.source, who)
        return RollbackResult.model_validate({**outcome.json(), "warning": outcome.warning()})

    async def _mutate(self, argv: list[str]) -> models_cli.CliOutcome:
        async with self._lock:
            try:
                return await models_cli.run_cli(argv)
            except models_cli.CliError as exc:
                raise ModelsError(exc.status_code, exc.detail) from None
            finally:
                self.invalidate()


def _pin(row: profiles.PinRow, reg: RegistryBackend, listing: Listing) -> Pin:
    artifact_id = None if row.artifact_id is None else str(row.artifact_id)
    return Pin(
        source=row.source,
        pin=row.pin,
        artifact_id=artifact_id,
        promotions=row.promotions,
        can_rollback=row.promotions >= 2,
        previous_artifact_id=row.previous_artifact_id,
        artifact_exists=artifact_id is not None and _exists(artifact_id, reg, listing),
    )


def _exists(artifact_id: str, reg: RegistryBackend, listing: Listing) -> bool:
    """The CLI's own check for a directory (`artifact.json` present), else the cached listing."""
    if isinstance(reg, FilesystemRegistry):
        if not _artifact_id_re().match(artifact_id):
            return False
        return (artifact_dir(reg.root, artifact_id) / METADATA_FILENAME).is_file()
    return artifact_id in listing.ids
