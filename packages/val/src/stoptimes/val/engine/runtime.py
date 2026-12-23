"""Engine runtime (asyncio tick loop). Phase P5.

Feed-source seam
----------------
The engine never calls httpx directly.  Instead it consumes FeedSnapshot objects
from a FeedSource async iterator.  Two implementations are provided:

- LiveFeedSource: wraps VehiclePositionsPoller + TripUpdatesPoller (real HTTP).
- ReplayFeedSource: iterates an in-memory list of pre-built FeedSnapshots with no
  real sleeping, so test_engine_replay.py runs fully offline.

Tick loop
---------
Each tick:
1. Get next FeedSnapshot (parsed VP records + TU records).
2. tracker.update(vp_records, now=header_timestamp).
3. For each active trip: lazily build & cache geometry (polyline + stop progress_m).
4. Enrich position history: project each raw VehicleState onto the polyline to
   obtain a progress_m-annotated history.
5. Run every configured predictor → StopPredictions → PredictionSamples.
   Persist via storage.save_samples; keep in-memory for incremental scoring.
6. Run every configured detector → ActualArrivals.
   Deduplicate by (trip_key, stop_id, method); persist new arrivals.
7. For primary-method arrivals that newly resolved, score all stored samples for
   that (trip_key, stop_id) → ValidationResults; persist.
8. tracker.expire(now, max_age_s=300).

Public API
----------
    summary = await run_engine(feed_source, static_loader, predictors, detectors,
                                storage, source_name="mbta")
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from stoptimes.core.domain.models import (
    ActualArrival,
    PredictionSample,
    ValidationResult,
    VehicleState,
)
from stoptimes.core.realtime.gtfsrt_json import (
    TripUpdateRecord,
    TripUpdatesPoller,
    VehiclePositionRecord,
    VehiclePositionsPoller,
)
from stoptimes.core.gtfs.static import GtfsStaticLoader
from stoptimes.val.feeds.tracker import ActiveTripTracker
from stoptimes.val.groundtruth.forward_track import ArrivalOrderGuard, ForwardTrack
from stoptimes.val.predictors.gtfsrt_tripupdates import TripUpdateInput
from stoptimes.val.provenance import LatencyRecorder, LatencyStats, RunProvenance
from stoptimes.val.scoring.scorer import Scorer
from stoptimes.core.spatial.polyline import (
    PolylinePoint,
    assign_stops_monotonic,
    build_polyline,
    project_point_to_polyline,
    upcoming_stops,
)
from stoptimes.val.storage.sqlite import SqliteStorage

# ── Feed-source seam ──────────────────────────────────────────────────────────


# Slack for feeds that stamp predictions slightly after the vehicle ping.
_HELD_GRACE_S = 60.0

@dataclass(frozen=True)
class FeedSnapshot:
    """One tick's worth of parsed feed data — the unit passed through the seam.

    Using already-parsed records (rather than raw JSON dicts) keeps the engine
    testable without needing to re-parse inside the loop and lets
    ReplayFeedSource build snapshots directly from parse_vp_feed / parse_tu_feed.
    """

    header_timestamp: float            # canonical tick time (from VP feed)
    vp_records: list[VehiclePositionRecord]
    tu_header_timestamp: float
    tu_records: list[TripUpdateRecord]


#: How long a live feed may stay unreachable before the run fails (transient errors are retried).
DEFAULT_MAX_FEED_OUTAGE_S = 600.0

_logger = logging.getLogger(__name__)


def is_transient_feed_error(exc: BaseException) -> bool:
    """A fetch failure worth retrying: network/DNS errors, timeouts, HTTP 5xx and 429."""
    import httpx

    if isinstance(exc, (httpx.TransportError, asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status >= 500 or status == 429
    return False


class LiveFeedSource:
    """Async iterator that polls live GTFS-RT HTTP feeds each iteration.

    Usage::

        source = LiveFeedSource(
            VehiclePositionsPoller(vp_url),
            TripUpdatesPoller(tu_url),
        )
        async for snapshot in source:
            ...
    """

    def __init__(
        self,
        vp_poller: VehiclePositionsPoller,
        tu_poller: TripUpdatesPoller,
        *,
        max_outage_s: float = DEFAULT_MAX_FEED_OUTAGE_S,
        retry_base_s: float = 2.0,
        retry_max_s: float = 30.0,
    ) -> None:
        """
        Args:
            max_outage_s: a transient fetch failure (network error, timeout, HTTP 5xx/429) is
                retried with exponential backoff; the run only fails once the feed has been
                unreachable for longer than this. Any other error fails at once.
        """
        self._vp = vp_poller
        self._tu = tu_poller
        self._max_outage_s = max_outage_s
        self._retry_base_s = retry_base_s
        self._retry_max_s = retry_max_s
        self.feed_errors = 0
        """Transient fetch failures retried so far in this run."""
        self.last_error: str | None = None

    def __aiter__(self) -> LiveFeedSource:
        return self

    async def __anext__(self) -> FeedSnapshot:
        outage_started: float | None = None
        attempt = 0
        while True:
            try:
                vp_result, tu_result = await asyncio.gather(
                    self._vp.poll(),
                    self._tu.poll(),
                )
                break
            except Exception as exc:  # noqa: BLE001 - classified below; non-transient re-raised
                if not is_transient_feed_error(exc):
                    raise
                now = time.monotonic()
                outage_started = now if outage_started is None else outage_started
                outage = now - outage_started
                self.feed_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                if outage >= self._max_outage_s:
                    raise
                delay = min(self._retry_base_s * (2**attempt), self._retry_max_s)
                attempt += 1
                _logger.warning(
                    "feed fetch failed (%s); retry %d in %.0fs, unreachable for %.0fs of %.0fs allowed",
                    self.last_error,
                    attempt,
                    delay,
                    outage,
                    self._max_outage_s,
                )
                await asyncio.sleep(delay)
        return FeedSnapshot(
            header_timestamp=vp_result.header_timestamp,
            vp_records=vp_result.records,
            tu_header_timestamp=tu_result.header_timestamp,
            tu_records=tu_result.records,
        )


class ReplayFeedSource:
    """Async iterator that replays a pre-built sequence of FeedSnapshots.

    Consumes the snapshot list to exhaustion with no real sleeping — the engine
    loop runs fully offline and deterministically, which is what
    test_engine_replay.py depends on.

    Usage::

        source = ReplayFeedSource(snapshots)
        async for snapshot in source:
            ...
    """

    def __init__(self, snapshots: list[FeedSnapshot]) -> None:
        self._snapshots = list(snapshots)
        self._idx = 0

    def __aiter__(self) -> ReplayFeedSource:
        return self

    async def __anext__(self) -> FeedSnapshot:
        if self._idx >= len(self._snapshots):
            raise StopAsyncIteration
        snap = self._snapshots[self._idx]
        self._idx += 1
        return snap


# ── Engine output ─────────────────────────────────────────────────────────────


@dataclass
class RunSummary:
    """Counts returned by run_engine on completion."""

    ticks: int = 0
    samples_saved: int = 0
    arrivals_saved: int = 0
    results_saved: int = 0
    predictor_errors: dict[str, int] = field(default_factory=dict)
    detector_errors: dict[str, int] = field(default_factory=dict)
    # First exception per predictor_id, as "ExcType: message" -- one representative
    # cause per predictor, not a traceback per failure. Populated whenever
    # predictor_errors has an entry; see run_engine's per-predictor try/except.
    predictor_first_error: dict[str, str] = field(default_factory=dict)
    # Total predict() attempts per predictor_id (success + failure), so callers can
    # tell "failed once" from "failed every single time" (predictor_errors[pid] ==
    # predictor_attempts[pid]).
    predictor_attempts: dict[str, int] = field(default_factory=dict)
    # Arrivals (trip, stop) not recorded because they contradicted the stop order of
    # ones already recorded for the trip.
    rejected_arrivals: int = 0
    provenance: RunProvenance | None = None
    inference_latency: dict[str, LatencyStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict representation for persistence / API / CLI serialization."""
        return {
            "ticks": self.ticks,
            "samples_saved": self.samples_saved,
            "arrivals_saved": self.arrivals_saved,
            "results_saved": self.results_saved,
            "predictor_errors": dict(self.predictor_errors),
            "detector_errors": dict(self.detector_errors),
            "predictor_first_error": dict(self.predictor_first_error),
            "predictor_attempts": dict(self.predictor_attempts),
            "rejected_arrivals": self.rejected_arrivals,
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
            "inference_latency": {
                pid: stats.to_dict() for pid, stats in self.inference_latency.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSummary:
        """Reconstruct a RunSummary from :meth:`to_dict` output (round-trip safe)."""
        provenance_raw = data.get("provenance")
        provenance = (
            RunProvenance.from_dict(provenance_raw) if provenance_raw is not None else None
        )
        latency_raw = data.get("inference_latency") or {}
        inference_latency = {
            pid: LatencyStats.from_dict(stats) for pid, stats in latency_raw.items()
        }
        return cls(
            ticks=data.get("ticks", 0),
            samples_saved=data.get("samples_saved", 0),
            arrivals_saved=data.get("arrivals_saved", 0),
            results_saved=data.get("results_saved", 0),
            predictor_errors=dict(data.get("predictor_errors") or {}),
            detector_errors=dict(data.get("detector_errors") or {}),
            predictor_first_error=dict(data.get("predictor_first_error") or {}),
            predictor_attempts=dict(data.get("predictor_attempts") or {}),
            rejected_arrivals=data.get("rejected_arrivals", 0),
            provenance=provenance,
            inference_latency=inference_latency,
        )


@dataclass(frozen=True)
class VehiclePing:
    """Position ping for one active trip, emitted each tick."""

    trip_key: str
    route_id: str
    lat: float
    lon: float
    progress_m: float | None


@dataclass(frozen=True)
class TickEvent:
    """Event fired once per engine tick when ``on_tick`` is provided.

    Cumulative counts (``samples_saved``, ``arrivals_saved``, ``results_saved``)
    match the RunSummary totals *at the end of this tick*.  ``new_results``
    contains only the ValidationResults produced *this tick*.  ``vehicles`` is
    one VehiclePing per active trip processed this tick.
    """

    tick: int                              # 1-based tick counter
    header_timestamp: float                # VP feed header_timestamp for this tick
    samples_saved: int                     # cumulative summary.samples_saved
    arrivals_saved: int                    # cumulative summary.arrivals_saved
    results_saved: int                     # cumulative summary.results_saved
    new_results: list[ValidationResult]    # THIS tick's scored results
    vehicles: list[VehiclePing]            # one ping per active trip this tick
    # Cumulative (run-to-date) counts of swallowed predictor/detector errors,
    # keyed by predictor_id / detector method.  Kw-only with safe defaults so
    # existing positional TickEvent(...) constructions remain valid.
    predictor_errors: dict[str, int] = field(default_factory=dict, kw_only=True)
    detector_errors: dict[str, int] = field(default_factory=dict, kw_only=True)


# ── Geometry cache entry ──────────────────────────────────────────────────────

@dataclass
class _GeometryEntry:
    polyline: list[PolylinePoint]
    stops_with_progress: list[Any]  # list[Stop] with progress_m assigned


# ── Main entry point ──────────────────────────────────────────────────────────


async def run_engine(
    feed_source: LiveFeedSource | ReplayFeedSource,
    static_loader: GtfsStaticLoader,
    predictors: list[Any],
    detectors: list[Any],
    storage: SqliteStorage,
    *,
    primary_method: str = "shape_distance",
    duration_s: float | None = None,
    max_ticks: int | None = None,
    poll_interval_s: float = 15.0,
    source_name: str = "",
    on_tick: Callable[[TickEvent], Awaitable[None]] | None = None,
    on_predictor_error: Callable[[str, BaseException], Awaitable[None]] | None = None,
    seed: int | None = None,
    provenance: RunProvenance | None = None,
) -> RunSummary:
    """Run the validation engine tick loop.

    In **live** mode (LiveFeedSource) the loop sleeps ``poll_interval_s`` between
    ticks and stops after ``duration_s`` wall-clock seconds.  Pass
    ``duration_s=None`` with ``max_ticks`` to cap by tick count instead.

    In **replay** mode (ReplayFeedSource) the loop consumes the snapshot sequence
    to exhaustion (or up to ``max_ticks``) with no real sleeping.

    Args:
        feed_source:    Async iterator of FeedSnapshots.
        static_loader:  Loaded GTFS static zip (provides trip_geometry).
        predictors:     List of Predictor instances to run each tick.
        detectors:      List of GroundTruthDetector instances to run each tick.
        storage:        SqliteStorage for persistence.
        primary_method: Detector method used for scoring (default "shape_distance").
        duration_s:     Max wall-clock seconds to run (live mode).  None = unlimited.
        max_ticks:      Max ticks to process.  None = unlimited.
        poll_interval_s: Sleep between ticks in live mode.
        source_name:    Source label forwarded to ActiveTripTracker.
        on_tick:        Optional async callback invoked once per tick.
        on_predictor_error: Optional async callback invoked with
            ``(predictor_id, exc)`` whenever a predictor raises.  Called
            BEFORE the exception is swallowed — existing swallow behavior
            (the loop continues to the next predictor) is unchanged.
        seed: Optional run seed, recorded/threaded only — there is no RNG
            in the tick loop today, so this does not affect execution.
        provenance: Optional pre-built :class:`~stoptimes.val.provenance.RunProvenance`
            for this run, carried through unchanged into the returned
            RunSummary.

    Returns:
        :class:`RunSummary` with counts of saved rows.
    """
    is_live = isinstance(feed_source, LiveFeedSource)
    scorer = Scorer(primary_method=primary_method)
    tracker = ActiveTripTracker(source=source_name)

    # Geometry cache keyed by trip_id (shape_id starts "" in tracker).
    _geo_cache: dict[str, _GeometryEntry] = {}

    # In-memory samples for incremental scoring.
    # Key: (trip_key, stop_id)
    _samples: dict[tuple[str, str], list[PredictionSample]] = {}

    # Seen arrivals: (trip_key, stop_id, method) — dedup across ticks.
    _seen_arrivals: set[tuple[str, str, str]] = set()

    # Ground truth only: forward-only tracks per tracker key, and the stop-order guard.
    _tracks: dict[tuple[str, str], ForwardTrack] = {}
    _order_guard = ArrivalOrderGuard()
    _rejected: set[tuple[str, str]] = set()  # (trip_key, stop_id)

    # Route-id map for ValidationResult enrichment.
    _route_id_map: dict[str, str] = {}

    # Cumulative counts of swallowed predictor/detector errors, keyed by
    # predictor_id / detector method.  Shared across ticks; threaded into
    # both RunSummary (final) and TickEvent (per-tick cumulative snapshot).
    predictor_errors: dict[str, int] = {}
    detector_errors: dict[str, int] = {}
    # First exception per predictor_id (never overwritten after the first),
    # plus a total-attempts count so a caller can tell "failed once" from
    # "failed every tick it ran" -- see RunSummary.predictor_first_error.
    predictor_first_error: dict[str, str] = {}
    predictor_attempts: dict[str, int] = {}

    # Per-predictor inference-latency tracking.
    latency_recorder = LatencyRecorder()

    summary = RunSummary()
    start_wall = time.monotonic()

    async for snapshot in feed_source:
        # ── Duration / tick cap ───────────────────────────────────────────────
        if max_ticks is not None and summary.ticks >= max_ticks:
            break
        if is_live and duration_s is not None:
            if time.monotonic() - start_wall >= duration_s:
                break

        now = snapshot.header_timestamp

        # ── 1. Update tracker ─────────────────────────────────────────────────
        tracker.update(snapshot.vp_records, now=now)

        # ── 2. Index TU records by trip_id ────────────────────────────────────
        tu_by_trip_id: dict[str, TripUpdateRecord] = {
            r.trip_id: r for r in snapshot.tu_records
        }

        # ── 3–7. Per-trip processing ──────────────────────────────────────────
        tick_samples: list[PredictionSample] = []
        tick_arrivals: list[ActualArrival] = []
        tick_results = []
        tick_vehicles: list[VehiclePing] = []

        for trip in tracker.active_trips():
            tracker_key = (trip.trip_id, trip.vehicle_id)

            # Keep route_id map current.
            _route_id_map[trip.trip_key] = trip.route_id

            # ── Geometry (lazy, cached) ───────────────────────────────────────
            if trip.trip_id not in _geo_cache:
                try:
                    shape_pts, raw_stops = static_loader.trip_geometry(trip.trip_id)
                except ValueError:
                    continue  # trip not in static data — skip gracefully
                if len(shape_pts) < 2:
                    continue
                polyline = build_polyline(shape_pts)
                stops_with_progress = assign_stops_monotonic(raw_stops, polyline)
                _geo_cache[trip.trip_id] = _GeometryEntry(
                    polyline=polyline,
                    stops_with_progress=stops_with_progress,
                )

            geo = _geo_cache[trip.trip_id]
            polyline = geo.polyline
            stops = geo.stops_with_progress

            # ── Enrich position history with progress_m ───────────────────────
            raw_history = tracker.position_history(tracker_key)
            enriched_history: list[VehicleState] = []
            for state in raw_history:
                try:
                    proj = project_point_to_polyline(state.lat, state.lon, polyline)
                    enriched = state.model_copy(update={"progress_m": proj.progress_m})
                except ValueError:
                    enriched = state
                enriched_history.append(enriched)

            if not enriched_history:
                continue

            latest = enriched_history[-1]
            tick_vehicles.append(
                VehiclePing(
                    trip_key=trip.trip_key,
                    route_id=trip.route_id,
                    lat=latest.lat,
                    lon=latest.lon,
                    progress_m=latest.progress_m,
                )
            )
            current_progress_m = latest.progress_m if latest.progress_m is not None else 0.0
            upcoming = upcoming_stops(current_progress_m, stops)

            # ── TripUpdateInput for gtfsrt predictor ──────────────────────────
            tu_record = tu_by_trip_id.get(trip.trip_id)
            trip_update_input: TripUpdateInput | None = (
                TripUpdateInput(
                    header_timestamp=snapshot.tu_header_timestamp,
                    stop_time_updates=tu_record.stop_time_updates,
                )
                if tu_record is not None
                else None
            )

            # Give the API's requests and streams a turn: a tick can take many seconds.
            await asyncio.sleep(0)

            # ── 5. Run predictors ─────────────────────────────────────────────
            for predictor in predictors:
                _predict_start = time.perf_counter()
                predictor_attempts[predictor.predictor_id] = (
                    predictor_attempts.get(predictor.predictor_id, 0) + 1
                )
                try:
                    if hasattr(predictor, "predict"):
                        # Declarative opt-in: predictors that want position
                        # history set accepts_position_history = True.
                        if getattr(predictor, "accepts_position_history", False):
                            preds = predictor.predict(
                                trip,
                                upcoming,
                                latest,
                                trip_update_input,
                                position_history=enriched_history,
                            )
                        else:
                            preds = predictor.predict(
                                trip, upcoming, latest, trip_update_input
                            )
                    else:
                        continue
                except Exception as exc:  # noqa: BLE001
                    latency_recorder.record(
                        predictor.predictor_id, time.perf_counter() - _predict_start
                    )
                    predictor_errors[predictor.predictor_id] = (
                        predictor_errors.get(predictor.predictor_id, 0) + 1
                    )
                    predictor_first_error.setdefault(
                        predictor.predictor_id, f"{type(exc).__name__}: {exc}"
                    )
                    if on_predictor_error is not None:
                        await on_predictor_error(predictor.predictor_id, exc)
                    continue
                latency_recorder.record(
                    predictor.predictor_id, time.perf_counter() - _predict_start
                )

                for pred in preds:
                    sample = pred.to_sample(
                        trip_key=trip.trip_key,
                        predictor_id=predictor.predictor_id,
                        vehicle_progress_m_at_made=current_progress_m,
                    )
                    tick_samples.append(sample)
                    # Keep in memory for incremental scoring.
                    key = (sample.trip_key, sample.stop_id)
                    _samples.setdefault(key, []).append(sample)

            # ── Forward-only history for the detectors that need it ────────────
            track = _tracks.get(tracker_key)
            if track is None:
                track = _tracks[tracker_key] = ForwardTrack(polyline)
            if track.update(raw_history):
                _order_guard.release(tracker_key)
            forward_history = track.states()

            # ── 6. Run detectors ──────────────────────────────────────────────
            for detector in detectors:
                forward = getattr(detector, "requires_forward_progress", False)
                history = forward_history if forward else enriched_history
                try:
                    arrivals = detector.detect(trip, history, stops)
                except Exception:  # noqa: BLE001
                    detector_method = getattr(detector, "method", type(detector).__name__)
                    detector_errors[detector_method] = (
                        detector_errors.get(detector_method, 0) + 1
                    )
                    continue

                for arrival in sorted(arrivals, key=lambda a: a.stop_sequence):
                    dedup_key = (arrival.trip_key, arrival.stop_id, arrival.method)
                    if dedup_key in _seen_arrivals:
                        continue
                    if forward and not _order_guard.accept(
                        arrival.trip_key,
                        tracker_key,
                        stop_sequence=arrival.stop_sequence,
                        epoch=arrival.actual_arrival_epoch,
                    ):
                        _rejected.add((arrival.trip_key, arrival.stop_id))
                        continue
                    _seen_arrivals.add(dedup_key)
                    tick_arrivals.append(arrival)

                    # ── 7. Incremental scoring for primary-method arrivals ─────
                    if arrival.method == primary_method:
                        route_id = _route_id_map.get(arrival.trip_key)
                        stored = _samples.get((arrival.trip_key, arrival.stop_id), [])
                        # An arrival held until its track was believed must not score
                        # what was predicted after the vehicle had already got there.
                        if forward and arrival.actual_arrival_epoch < history[-1].epoch:
                            latest_made = arrival.actual_arrival_epoch + _HELD_GRACE_S
                            stored = [s for s in stored if s.made_at_epoch <= latest_made]
                        new_results = scorer.score_stop(
                            trip_key=arrival.trip_key,
                            stop_id=arrival.stop_id,
                            arrival=arrival,
                            samples=stored,
                            route_id=route_id,
                        )
                        tick_results.extend(new_results)

        # ── Persist ───────────────────────────────────────────────────────────
        if tick_samples:
            storage.save_samples(tick_samples)
            summary.samples_saved += len(tick_samples)

        if tick_arrivals:
            storage.save_arrivals(tick_arrivals)
            summary.arrivals_saved += len(tick_arrivals)

        if tick_results:
            storage.save_results(tick_results)
            summary.results_saved += len(tick_results)

        # ── 8. Expire stale trips (5-minute window) ───────────────────────────
        tracker.expire(now=now, max_age_s=300.0)
        active = {(t.trip_id, t.vehicle_id) for t in tracker.active_trips()}
        _tracks = {key: track for key, track in _tracks.items() if key in active}

        summary.ticks += 1

        # ── Stream tick event (before the live sleep so events fire promptly) ──
        if on_tick is not None:
            await on_tick(
                TickEvent(
                    tick=summary.ticks,
                    header_timestamp=now,
                    samples_saved=summary.samples_saved,
                    arrivals_saved=summary.arrivals_saved,
                    results_saved=summary.results_saved,
                    new_results=tick_results,
                    vehicles=tick_vehicles,
                    predictor_errors=dict(predictor_errors),
                    detector_errors=dict(detector_errors),
                )
            )

        # Sleep between ticks only in live mode.
        if is_live:
            await asyncio.sleep(poll_interval_s)

    summary.predictor_errors = dict(predictor_errors)
    summary.detector_errors = dict(detector_errors)
    summary.predictor_first_error = dict(predictor_first_error)
    summary.predictor_attempts = dict(predictor_attempts)
    summary.rejected_arrivals = len(_rejected)
    summary.provenance = provenance
    summary.inference_latency = latency_recorder.summary()
    return summary
