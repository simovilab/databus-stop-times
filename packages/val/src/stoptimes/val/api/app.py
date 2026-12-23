"""FastAPI application factory and uvicorn runner for the etaval REST API.

Phase A: REST-only.  WebSocket streaming (Phase B) will be mounted as an
additional router on the same app — no structural changes needed here.

Entry points
------------
create_app(run_manager=None) -> FastAPI
    Build and configure the FastAPI application.  Accepts an injected
    RunManager so tests can pass a replay-backed manager without touching
    the HTTP stack.

main()
    Console script entry point — reads host/port from get_settings() and
    launches uvicorn with the factory pattern.
"""

from __future__ import annotations

import asyncio
import gzip
import logging
import threading
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import TypeAdapter

from stoptimes.val.api.config import get_settings
from stoptimes.val.api.runs import RunManager, RunState
from stoptimes.val.api.schemas import MetricsResponse, ResultRow, RunInfo, RunRequest
from stoptimes.val.api.ws import router as ws_router
from stoptimes.val.engine.assembly import (
    DEFAULT_PREDICTOR_IDS,
    PREDICTOR_REGISTRY,
    is_known_predictor_id,
    parse_duration,
)
from stoptimes.val.feeds.source_config import list_sources, load_named_source
from stoptimes.val.predictors.custom import PREFIX as CUSTOM_PREFIX
from stoptimes.val.predictors.custom import list_custom_models
from stoptimes.val.scoring.metrics import compute_metrics
from stoptimes.val.storage.sqlite import SqliteStorage

_RESULT_ROWS = TypeAdapter(list[ResultRow])

# ── Helpers ────────────────────────────────────────────────────────────────────


def _state_to_info(state: RunState) -> RunInfo:
    """Convert a RunState to the RunInfo response schema."""
    summary_dict: dict | None = None
    if state.summary is not None:
        summary_dict = state.summary.to_dict()
    provenance_dict: dict | None = None
    if state.provenance is not None:
        provenance_dict = state.provenance.to_dict()
    return RunInfo(
        id=state.id,
        params=state.params,
        status=state.status,
        summary=summary_dict,
        provenance=provenance_dict,
        db_path=state.db_path,
        started_at=state.started_at,
        ended_at=state.ended_at,
        error=state.error,
    )


# ── MLflow predictors ──────────────────────────────────────────────────────────

log = logging.getLogger(__name__)

#: How long `/api/predictors` waits for the MLflow listing before answering without it. The listing
#: keeps loading in the background and fills the registry's cache, so the next request has it.
MLFLOW_LIST_TIMEOUT_S = 30.0


def _configured_mlflow_registry() -> Any:
    """The MLflow registry `mlflow:` predictors use, or None (none configured, or mlflow missing)."""
    from stoptimes.core.registry import mlflow_registry

    try:
        return mlflow_registry()
    except Exception as exc:  # noqa: BLE001 - the API must still list the other predictors
        log.warning("MLflow registry unavailable: %s", exc)
        return None


async def _mlflow_predictor_ids(timeout_s: float = MLFLOW_LIST_TIMEOUT_S) -> list[str]:
    """`mlflow:<model>@<alias>` / `mlflow:<model>/<version>` ids, or [] if MLflow is off, down or slow."""
    from stoptimes.val.predictors.mlflow_models import mlflow_predictor_ids

    registry = _configured_mlflow_registry()
    if registry is None:
        return []
    try:
        versions = await asyncio.wait_for(asyncio.to_thread(registry.listing), timeout_s)
    except TimeoutError:
        log.warning("MLflow listing took over %.0fs; answering without mlflow: predictors", timeout_s)
        return []
    except Exception as exc:  # noqa: BLE001 - an unreachable server must not break the predictor list
        log.warning("MLflow listing failed: %s", exc)
        return []
    return mlflow_predictor_ids(versions)


def _warm_mlflow_listing() -> None:
    """Load the MLflow listing in the background at startup, so the first page load needn't wait."""
    registry = _configured_mlflow_registry()
    if registry is None:
        return

    def _load() -> None:
        try:
            registry.listing()
        except Exception as exc:  # noqa: BLE001 - logged; /api/predictors retries on demand
            log.warning("MLflow listing failed at startup: %s", exc)

    threading.Thread(target=_load, name="mlflow-listing", daemon=True).start()


# ── Application factory ────────────────────────────────────────────────────────


def create_app(
    run_manager: RunManager | None = None,
    sources_dir: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        run_manager: Optional pre-constructed RunManager.  When None the
            manager is built from the current settings data_dir.  Inject
            a replay-backed manager for offline tests.
        sources_dir: Directory of agency source-config YAMLs, searched
            exclusively (passed through to ``list_sources``/``load_named_source``
            as ``config_dir``). Defaults to ``get_settings().sources_dir``
            (``ETAVAL_SOURCES_DIR``), which itself defaults to ``None`` — i.e.
            the normal ``sources_search_path()`` order. Pass this explicitly
            (rather than relying on the process's current working directory)
            in tests and in any deployment that doesn't run from the repo root.

    Returns:
        A configured FastAPI instance ready to serve requests.
    """
    settings = get_settings()
    resolved_sources_dir = sources_dir if sources_dir is not None else settings.sources_dir

    app = FastAPI(
        title="stoptimes val REST API",
        description="ETA Prediction Validation — Phase A REST layer",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if run_manager is None:
        run_manager = RunManager(data_dir=Path(settings.data_dir), sources_dir=resolved_sources_dir)

    # Expose on app.state so middleware / lifespan hooks can reach it.
    app.state.run_manager = run_manager
    _warm_mlflow_listing()

    # ── WebSocket routes (Phase B) ─────────────────────────────────────────────
    app.include_router(ws_router)

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.get("/api/health")
    async def health() -> dict:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/api/sources")
    async def sources() -> list[dict]:
        """List all configured GTFS-RT sources."""
        result = []
        for name in list_sources(config_dir=resolved_sources_dir):
            try:
                cfg = load_named_source(name, config_dir=resolved_sources_dir)
            except Exception:  # noqa: BLE001
                continue
            result.append(
                {
                    "name": cfg.name,
                    "poll_interval_s": cfg.poll_interval_s,
                    "vehicle_positions_url": cfg.vehicle_positions_url,
                    "trip_updates_url": cfg.trip_updates_url,
                    "gtfs_static_url": cfg.gtfs_static_url,
                }
            )
        return result

    @app.get("/api/predictors")
    async def predictors() -> list[str]:
        """Return the IDs of all registered predictors, then one `stoptimes:<artifact_id>`
        per artifact in the model registry (scanned per request, so a newly trained
        model appears without restarting the API), then one `custom:<name>` per custom
        model folder, then the `mlflow:` ids of the MLflow
        server in `$STOPTIMES_MLFLOW`, if one is set (cached for a minute; left out if
        the server doesn't answer within `MLFLOW_LIST_TIMEOUT_S`)."""
        from stoptimes.val.predictors.artifact import load_registry_candidates

        ids = list(PREDICTOR_REGISTRY.keys())
        for meta in await asyncio.to_thread(load_registry_candidates, None):
            pid = f"stoptimes:{meta.artifact_id}"
            if pid not in ids:
                ids.append(pid)
        models = await asyncio.to_thread(list_custom_models)
        ids.extend(f"{CUSTOM_PREFIX}{model.name}" for model in models)
        ids.extend(pid for pid in await _mlflow_predictor_ids() if pid not in ids)
        return ids

    @app.get("/api/custom-models")
    async def custom_models() -> list[dict]:
        """What each custom model's `model.yaml` says about it."""
        return [model.to_dict() for model in await asyncio.to_thread(list_custom_models)]

    @app.post("/api/runs")
    async def create_run(body: RunRequest) -> dict:
        """Start a new validation run.  Returns ``{run_id}`` immediately."""
        known_sources = list_sources(config_dir=resolved_sources_dir)
        if body.source not in known_sources:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown source {body.source!r}. Known: {known_sources}",
            )

        bad_pids = [p for p in body.predictors if not is_known_predictor_id(p)]
        if bad_pids:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown predictor(s): {bad_pids}. Known: {list(PREDICTOR_REGISTRY)}",
            )

        duration_s = parse_duration(body.duration)
        predictor_ids = body.predictors if body.predictors else list(DEFAULT_PREDICTOR_IDS)

        run_id = await run_manager.start_run(
            source=body.source,
            predictor_ids=predictor_ids,
            routes=body.routes,
            duration_s=duration_s,
            seed=body.seed,
        )
        return {"run_id": run_id}

    @app.get("/api/runs")
    async def list_runs() -> list[RunInfo]:
        """Return all known runs (live + persisted from index.json)."""
        return [_state_to_info(s) for s in run_manager.list_runs()]

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> RunInfo:
        """Return the current state of a run."""
        state = run_manager.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return _state_to_info(state)

    @app.get("/api/runs/{run_id}/metrics", response_model_exclude_unset=True)
    async def get_metrics(
        run_id: str,
        stats: Annotated[int, Query()] = 0,
    ) -> MetricsResponse:
        """Compute and return the full metrics report for a completed run.

        With ``?stats=1`` (only valid for finished runs: DONE, or ERROR with the results scored before it stopped), the response is
        augmented with a per-predictor ``mae_ci``/``latency`` and top-level
        ``significance``/``calibration``/``seed`` — see
        :mod:`stoptimes.val.api.stats_ext` for the full contract. The augmentation
        is computed once per run and cached on the RunManager. Without
        ``stats``, the response is byte-identical to the pre-stats contract
        (``response_model_exclude_unset=True`` keeps the three new top-level
        fields out of the payload entirely when they were never set).
        """
        state = run_manager.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        if stats and state.status not in ("done", "error"):
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id!r} is still {state.status!r}; "
                "?stats=1 requires a finished run (done, or ended early with an error)",
            )
        # Loading and scoring a large run takes seconds of CPU: off the event loop, so
        # every other request (run list, telemetry, the UI's other pages) isn't stalled.
        return await asyncio.to_thread(_metrics_response, run_id, state.db_path, bool(stats))

    def _metrics_response(run_id: str, db_path: str, stats: bool) -> MetricsResponse:
        storage = SqliteStorage(db_path)
        try:
            results = storage.load_results()
        finally:
            storage.close()
        report = compute_metrics(results)
        s = report.summary()

        if not stats:
            return MetricsResponse(**s)

        ext = run_manager.get_stats_extension(run_id, results)
        per_predictor_ext = ext["per_predictor_ext"]

        per_predictor = [dict(row) for row in s["per_predictor"]]
        for row in per_predictor:
            pred_ext = per_predictor_ext.get(row.get("predictor_id"), {})
            row["mae_ci"] = pred_ext.get("mae_ci")
            row["latency"] = pred_ext.get("latency")

        return MetricsResponse(
            per_predictor=per_predictor,
            horizon_buckets=s["horizon_buckets"],
            convergence=s["convergence"],
            head_to_head=s["head_to_head"],
            significance=ext["significance"],
            calibration=ext["calibration"],
            seed=ext["seed"],
        )

    @app.get("/api/runs/{run_id}/results", response_model=list[ResultRow])
    async def get_results(
        request: Request,
        run_id: str,
        predictor: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=100_000)] = 1000,
    ) -> Response:
        """Return raw ValidationResult rows for client-side analytics.

        Query params:
            predictor: filter by predictor_id
            limit:     max rows returned (default 1000). A run with more is sampled evenly by
                       stop visit, not cut to its first rows (those are all short horizons).
        """
        state = run_manager.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        # A whole run is tens of MB of JSON: encode and compress it off the event loop too.
        gzipped = "gzip" in request.headers.get("accept-encoding", "")
        body = await asyncio.to_thread(_results_body, state.db_path, predictor, limit, gzipped)
        headers = {"Vary": "Accept-Encoding"} | ({"Content-Encoding": "gzip"} if gzipped else {})
        return Response(body, media_type="application/json", headers=headers)

    def _results_body(db_path: str, predictor: str | None, limit: int, gzipped: bool) -> bytes:
        body = _RESULT_ROWS.dump_json(_result_rows(db_path, predictor, limit))
        return gzip.compress(body, compresslevel=1) if gzipped else body

    def _result_rows(db_path: str, predictor: str | None, limit: int) -> list[ResultRow]:
        storage = SqliteStorage(db_path)
        try:
            results = storage.load_results_sample(limit, predictor_id=predictor)
        finally:
            storage.close()
        return [ResultRow(**r.model_dump()) for r in results]

    @app.get("/api/telemetry")
    async def telemetry() -> dict:
        """Process-wide + per-run telemetry snapshot ("no silent failures")."""
        snap = run_manager.telemetry.snapshot()
        states = {s.id: s for s in run_manager.list_runs()}
        per_run = []
        for run_id, rt in snap["per_run"].items():
            state = states.get(run_id)
            per_run.append(
                {
                    "run_id": run_id,
                    "status": state.status if state is not None else None,
                    "ticks": rt["ticks"],
                    "tick_rate": rt["tick_rate"],
                    "last_tick_age_s": rt["last_tick_age_s"],
                    "feed": rt["feed"],
                    "predictor_errors": rt["predictor_errors"],
                }
            )
        return {
            "api_uptime_s": snap["api_uptime_s"],
            "active_runs": sum(1 for s in states.values() if s.status == "running"),
            "per_run": per_run,
        }

    @app.get("/api/telemetry/events")
    async def telemetry_events(
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[dict]:
        """Return the *limit* most-recent telemetry events, newest-last."""
        return run_manager.telemetry.events(limit=limit)

    @app.delete("/api/runs/{run_id}")
    async def delete_run(run_id: str) -> dict:
        """Cancel a running run (if active) and remove all its data."""
        found = await run_manager.delete_run(run_id)
        if not found:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return {"deleted": run_id}

    return app


# ── Console script entry point ─────────────────────────────────────────────────


def main() -> None:
    """Launch the uvicorn server using settings from environment variables."""
    settings = get_settings()
    uvicorn.run(
        "stoptimes.val.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
    )
