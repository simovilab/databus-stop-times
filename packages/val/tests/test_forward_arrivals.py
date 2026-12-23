"""Ground-truth arrivals come from forward-only progress, so they happen in stop order."""

from __future__ import annotations

import math
from typing import Any

import pytest
from stoptimes.core.domain.models import Stop
from stoptimes.core.features.trip_state import M_PER_DEG
from stoptimes.val.engine.runtime import ReplayFeedSource, RunSummary, run_engine
from stoptimes.val.groundtruth.forward_track import ArrivalOrderGuard
from stoptimes.val.groundtruth.shape_distance import ShapeDistanceDetector
from stoptimes.val.predictors.base import StopPrediction
from stoptimes.val.storage.sqlite import SqliteStorage

from .test_engine_replay import _make_snapshot

_LAT0, _LON0 = 42.0, -71.0
_STEP_S = 100.0
_T0 = 1000.0

Point = tuple[float, float]  # metres north, metres east of the origin


def _ll(north: float, east: float) -> tuple[float, float]:
    return (
        _LAT0 + north / M_PER_DEG,
        _LON0 + east / (M_PER_DEG * math.cos(math.radians(_LAT0))),
    )


class _Loader:
    def __init__(self, shape: list[Point], stops: list[Point]) -> None:
        self._shape = [(*_ll(*p), None) for p in shape]
        self._stops = [
            Stop(stop_id=f"s{i}", stop_sequence=i, lat=_ll(*p)[0], lon=_ll(*p)[1])
            for i, p in enumerate(stops, start=1)
        ]

    def trip_geometry(self, trip_id: str) -> tuple[list, list[Stop]]:
        return self._shape, self._stops


def _straight() -> _Loader:
    """3 km due north with a stop every 500 m (s1 at 0 m ... s7 at 3000 m)."""
    return _Loader([(0, 0), (3000, 0)], [(m, 0) for m in range(0, 3001, 500)])


class _Recorder:
    """Predicts every upcoming stop and remembers exactly what it was given."""

    predictor_id = "recorder"
    accepts_position_history = True

    def __init__(self) -> None:
        self.calls: list[tuple[float, list[str], list[float]]] = []

    def predict(
        self, trip: Any, upcoming: list, state: Any, trip_updates: Any, *, position_history: list
    ) -> list[StopPrediction]:
        seen = [h.progress_m for h in position_history]
        self.calls.append((state.progress_m, [s.stop_id for s in upcoming], seen))
        return [
            StopPrediction(
                stop_id=s.stop_id,
                stop_sequence=s.stop_sequence,
                predicted_arrival_epoch=state.epoch + 100,
                made_at_epoch=state.epoch,
            )
            for s in upcoming
        ]


async def _run(
    trace: list[Point], loader: _Loader | None = None
) -> tuple[dict[str, int], RunSummary, SqliteStorage, _Recorder]:
    """Run the engine over *trace*; arrivals are returned as ``{stop_id: tick index}``."""
    snaps = [
        _make_snapshot(_T0 + i * _STEP_S, *_ll(*p), 5.0, 1, tu_predictions=[])
        for i, p in enumerate(trace)
    ]
    storage, recorder = SqliteStorage(":memory:"), _Recorder()
    summary = await run_engine(
        feed_source=ReplayFeedSource(snaps),
        static_loader=loader or _straight(),
        predictors=[recorder],
        detectors=[ShapeDistanceDetector()],
        storage=storage,
    )
    rows = storage._conn.execute("SELECT * FROM actual_arrivals ORDER BY id").fetchall()
    ticks = {r["stop_id"]: int((r["actual_arrival_epoch"] - _T0) / _STEP_S) for r in rows}
    assert len(ticks) == len(rows)
    return ticks, summary, storage, recorder


def _north(*metres: int) -> list[Point]:
    return [(m, 0) for m in metres]


_FULL = tuple(range(0, 3001, 250))


@pytest.mark.asyncio
async def test_normal_trip_arrivals_are_unchanged() -> None:
    ticks, summary, _, _ = await _run(_north(0, 0, *_FULL))
    assert ticks == {"s1": 0, "s2": 4, "s3": 6, "s4": 8, "s5": 10, "s6": 12, "s7": 14}
    assert summary.rejected_arrivals == 0


@pytest.mark.asyncio
async def test_trip_first_seen_mid_route_is_kept_once_it_moves() -> None:
    ticks, _, _, _ = await _run(_north(1000, 1250, 1500))
    assert ticks == {"s3": 0, "s4": 2}


@pytest.mark.asyncio
async def test_parked_garage_snap_does_not_record_a_mid_route_arrival() -> None:
    garage = [(1500, 0)] * 3 + [(1500, 800)]  # near s4, then off route
    ticks, _, _, _ = await _run(garage + _north(*_FULL))
    assert ticks == {f"s{i + 1}": len(garage) + 2 * i for i in range(7)}


@pytest.mark.asyncio
async def test_deadhead_against_the_route_records_nothing_until_the_trip_starts() -> None:
    deadhead = _north(1500, 1200, 1000, 600, 300)
    ticks, _, _, _ = await _run(deadhead + _north(*_FULL))
    assert ticks == {f"s{i + 1}": len(deadhead) + 2 * i for i in range(7)}


@pytest.mark.asyncio
async def test_a_bad_confirmed_track_does_not_block_the_genuine_trip() -> None:
    wrong = _north(2000, 2100)  # moving, so it is believed: s5 is recorded at tick 0
    ticks, summary, _, _ = await _run(wrong + _north(*_FULL))
    assert ticks["s5"] == 0  # already scored: it stays
    assert [ticks[s] for s in ("s1", "s2", "s3", "s4", "s6", "s7")] == [2, 4, 6, 8, 12, 14]
    assert summary.rejected_arrivals == 0


@pytest.mark.asyncio
async def test_loop_route_ends_where_it_started() -> None:
    corners = [(0, 0), (500, 0), (500, 500), (0, 500), (0, 0)]
    stops = [(0, 0), (500, 0), (500, 500), (0, 500), (0, 0)]
    trace = [(0, 0), (250, 0), (500, 0), (500, 250), (500, 500), (250, 500), (0, 500),
             (0, 250), (0, 0)]
    ticks, _, _, _ = await _run(trace, _Loader(corners, stops))
    assert ticks == {"s1": 0, "s2": 2, "s3": 4, "s4": 6, "s5": 8}


@pytest.mark.asyncio
async def test_predictors_still_see_the_global_projection() -> None:
    trace = [(1500, 0)] * 2 + _north(0, 250, 500, 750)
    _, _, _, recorder = await _run(trace)
    metres = [1500, 1500, 0, 250, 500, 750]
    assert [round(c[0]) for c in recorder.calls] == metres
    assert [[round(p) for p in c[2]] for c in recorder.calls] == [
        metres[: i + 1] for i in range(len(metres))
    ]
    assert recorder.calls[0][1] == ["s4", "s5", "s6", "s7"]
    assert recorder.calls[2][1] == [f"s{i}" for i in range(1, 8)]


@pytest.mark.asyncio
async def test_a_held_arrival_does_not_score_later_predictions() -> None:
    _, _, storage, _ = await _run(_north(1500, 1500, 1500, 1500, 1750))
    made_at = [r.made_at_epoch for r in storage.load_results() if r.stop_id == "s4"]
    assert made_at == [_T0]


def test_order_guard_rejects_inversions_until_the_track_is_abandoned() -> None:
    guard = ArrivalOrderGuard()
    assert guard.accept("t", "a", stop_sequence=5, epoch=100.0)
    assert not guard.accept("t", "b", stop_sequence=3, epoch=200.0)
    assert not guard.accept("t", "b", stop_sequence=7, epoch=50.0)
    assert guard.accept("t", "b", stop_sequence=6, epoch=100.0)
    assert guard.accept("other", "b", stop_sequence=3, epoch=200.0)
    guard.release("a")
    guard.release("b")
    assert guard.accept("t", "c", stop_sequence=3, epoch=200.0)


def test_run_summary_and_provenance_record_the_rule() -> None:
    assert RunSummary.from_dict(RunSummary(rejected_arrivals=2).to_dict()).rejected_arrivals == 2
    assert RunSummary.from_dict({}).rejected_arrivals == 0
    assert vars(ShapeDistanceDetector())["progress_rule"] == "forward_only"
