"""The single-instant path is fast (no pandas per lookup, per-day/hour caches) and unchanged.

The reference below is written from the definitions with the standard library, independently of
the implementation, and compared bit for bit.
"""

from __future__ import annotations

import datetime as dt
import math
import random
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from stoptimes.core.features import live, prior
from stoptimes.core.features.identity import RouteVocabulary
from stoptimes.core.features.live import LiveAssets, TripContext, assemble_live_features
from stoptimes.core.features.registry import build as build_registry
from stoptimes.core.features.trip_state import TripState

DATES = ["20260308", "20261101", "20260309", "20261031", "20261225", "20261126", "20260101", "20260704", "20261004"]
TZS = ["America/New_York", "America/Costa_Rica", "Australia/Lord_Howe", "America/Santiago", "Asia/Kathmandu"]
REGIONS = [None, "US_MA", "CR", "XX"]
ROUTES = ["1", "15", "unknown"]


def make_stats() -> prior.SegmentStats:
    rng = np.random.default_rng(3)
    keys = tuple(f"{r}\x1fs{i}\x1fs{i + 1}" for r in ("1", "15") for i in range(40) if i % 7)
    table = rng.uniform(20, 400, (len(keys), 3, 24)).astype(np.float32)
    table[rng.random(table.shape) < 0.1] = np.nan
    return prior.SegmentStats(keys, table, {"1": 6.3}, 5.2, 10)


def make_case(rng: random.Random) -> tuple[TripContext, TripState, float]:
    day, tz = rng.choice(DATES), rng.choice(TZS)
    n = rng.choice([2, 3, 12, 30])
    stops = tuple(float(v) for v in np.cumsum([rng.uniform(0, 700) for _ in range(n)]))
    midnight = dt.datetime.strptime(day, "%Y%m%d").replace(tzinfo=ZoneInfo(tz)).timestamp()
    start = midnight + rng.choice([0, 1, 2, 8, 23, 25]) * 3600 - rng.choice([0.0, 0.5, 900.0, 3000.0])
    sched = tuple(float("nan") if rng.random() < 0.2 else start + 90.0 * i for i in range(n))
    ctx = TripContext(
        "T", rng.choice(ROUTES), day, tz, tuple(f"s{i}" for i in range(n)), tuple(range(n)), stops, sched,
        rng.choice(REGIONS),
    )
    progress = rng.uniform(-20, stops[-1] * 0.8)
    ping = start + rng.uniform(0, 600)
    state = TripState("k", stops, ((ping, progress, True),), (None,) * n, False, ping)
    return ctx, state, rng.choice([ping, ping + rng.uniform(0, 90)])


def ref_prior(stats: prior.SegmentStats, ctx: TripContext, progress: float, t: float) -> list[float]:
    date = dt.datetime.strptime(ctx.service_date, "%Y%m%d")
    offset = date.replace(hour=12, tzinfo=ZoneInfo(ctx.tz)).utcoffset().total_seconds()
    daytype = {5: 1, 6: 2}.get(date.weekday(), 0)
    index = {k: i for i, k in enumerate(stats.keys)}
    s = ctx.stop_progress_m

    def seconds(k: int, when: float) -> float:
        row = index.get(f"{ctx.route_id}\x1f{ctx.stop_ids[k]}\x1f{ctx.stop_ids[k + 1]}")
        if row is not None:
            value = float(stats.table[row, daytype, math.floor((when + offset) / 3600.0) % 24])
            if math.isfinite(value):
                return value
        return max(s[k + 1] - s[k], 30.0) / stats.route_speed.get(ctx.route_id, stats.speed_default) + 15.0

    first = sum(1 for v in s if v <= progress)
    eta: list[float] = []
    for j in range(first, ctx.n_stops):
        if j == first:
            frac = min(max((progress - s[j - 1]) / max(s[j] - s[j - 1], 1.0), 0.0), 1.0) if j else 0.0
            eta.append((1.0 - frac) * seconds(j - 1, t) if j else 0.0)
        else:
            eta.append(eta[-1] + seconds(j - 1, t + eta[-1]))
    return eta


def ref_temporal(ctx: TripContext, t: float) -> dict[str, float]:
    frame = pd.DataFrame({"_ts": [pd.to_datetime(t, unit="s", utc=True)]})
    built = build_registry(
        list(live.TEMPORAL_FEATURES), frame,
        {"timestamp_column": "_ts", "tz": ctx.tz, "holiday_region": ctx.holiday_region},
    )
    return {c: float(built[c].iloc[0]) for c in live.TEMPORAL_FEATURES}


def assets() -> LiveAssets:
    return LiveAssets(make_stats(), RouteVocabulary(("1", "15")))


def test_single_path_equals_the_reference_bit_for_bit():
    rng, loaded = random.Random(11), assets()
    for _ in range(60):
        ctx, state, t = make_case(rng)
        frame = assemble_live_features(ctx, loaded, state, t)
        if frame.empty:
            continue
        progress = state.pings[0][1]
        np.testing.assert_array_equal(
            frame["prior_rem"].to_numpy(), np.array(ref_prior(loaded.segment_stats, ctx, progress, t))
        )
        for name, value in ref_temporal(ctx, t).items():
            assert frame[name].dtype == np.float64
            np.testing.assert_array_equal(frame[name].to_numpy(), np.full(len(frame), value), err_msg=name)


EDGES_UTC = (  # DST changes, local midnights (holiday ones too) and a quarter-hour zone
    "2026-03-08 07:00", "2026-04-05 03:00", "2026-10-03 15:30", "2026-11-26 05:00", "2026-12-31 18:15",
)


@pytest.mark.parametrize("tz", TZS)
def test_hour_cache_is_exact_one_float_step_either_side_of_a_boundary(tz):
    live._HOUR_CACHE.clear()
    for edge in (pd.Timestamp(e, tz="UTC").timestamp() for e in EDGES_UTC):
        for t in (float(np.nextafter(edge, -np.inf)), edge, float(np.nextafter(edge, np.inf))):
            ctx = TripContext("T", "1", "20260308", tz, ("a",), (1,), (1.0,), (t,), "US_MA")
            want = ref_temporal(ctx, t)
            assert dict(zip(live.TEMPORAL_FEATURES, live._temporal_row(t, tz, "US_MA"))) == want


def test_prior_remaining_asks_no_pandas_for_segment_stats(monkeypatch):
    stats = make_stats()
    ctx, state, t = make_case(random.Random(2))
    args = (ctx.route_id, ctx.stop_ids, ctx.stop_progress_m, 0.0, t, ctx.tz, ctx.service_date, range(ctx.n_stops))
    want = prior.prior_remaining(stats, *args)
    monkeypatch.setattr(prior, "pd", None)  # day values are cached; no lookup may touch pandas
    np.testing.assert_array_equal(prior.prior_remaining(stats, *args), want)


def test_prior_remaining_still_drives_a_duck_typed_stats_object():
    """Frozen models pass their own object with ``segment_ids`` and ``lookup_ids``."""
    stats, calls = make_stats(), []

    class Duck:
        def segment_ids(self, route, a, b):
            return stats.segment_ids(route, a, b)

        def lookup_ids(self, sid, daytype, hour, length, route):
            calls.append(sid)
            return float(stats.lookup_ids(sid, daytype, hour, length, route))

    ctx, _, t = make_case(random.Random(5))
    args = (ctx.route_id, ctx.stop_ids, ctx.stop_progress_m, 0.0, t, ctx.tz, ctx.service_date, range(ctx.n_stops))
    np.testing.assert_array_equal(prior.prior_remaining(Duck(), *args), prior.prior_remaining(stats, *args))
    assert calls


def test_day_and_hour_values_are_computed_once(monkeypatch):
    prior._noon_offset_s.cache_clear()
    live._HOUR_CACHE.clear()
    real, built = live.temporal_columns, []
    monkeypatch.setattr(live, "temporal_columns", lambda *a: built.append(1) or real(*a))
    ctx, state, t = make_case(random.Random(4))
    for _ in range(5):
        assemble_live_features(ctx, assets(), state, t)
    assert len(built) == 1
    assert prior._noon_offset_s.cache_info().misses == 1


def test_caches_are_bounded(monkeypatch):
    live._HOUR_CACHE.clear()
    monkeypatch.setattr(live, "_HOUR_CACHE_SIZE", 3)
    for hour in range(10):
        live._temporal_row(1_790_000_000.0 + 3600.0 * hour, "UTC", None)
    assert len(live._HOUR_CACHE) <= 3
    assert prior._noon_offset_s.cache_info().maxsize is not None
    assert prior._parse_date.cache_info().maxsize is not None
