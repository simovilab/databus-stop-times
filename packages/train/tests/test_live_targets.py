"""Target arrivals of the live frame: the validator's radius rule, kept apart from the features."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from stoptimes.core.features.live import LIVE_FEATURES, assemble_live_features
from stoptimes.core.features.trip_state import (
    ForwardMatcher,
    Ping,
    StopArrival,
    TripState,
    update_trip_state,
)
from stoptimes.core.gtfs.static import GtfsStaticLoader
from stoptimes.core.spatial.polyline import build_polyline
from stoptimes.train.live_cv import _parse_args
from stoptimes.train.live_frame import (
    TARGET_COLUMN,
    LiveFrameParams,
    arrivals_table,
    build_live_dataset,
    prepare_trip_records,
    radius_arrivals,
    write_live_assets,
)

from .test_live_frame import LAT0, M_DEG, N_STOPS, STOP_SPACING_M, TZ, _lon, _write_feed

DAY = "20261001"
OTHER_DAY = "20261002"


def _state(pings, arrivals, stops=(100.0,)) -> TripState:
    matched = tuple((e, p, True) for e, p in pings)
    return TripState("k", stops, matched, tuple(arrivals), False, matched[-1][0])


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------


def test_first_ping_within_the_radius_past_the_stop_beats_the_earlier_crossing():
    crossing = StopArrival(epoch=50.0, detect_epoch=55.0, gap_s=10.0)
    state = _state([(45.0, 40.0), (55.0, 120.0)], [crossing])
    assert radius_arrivals(state, 30.0) == (StopArrival(55.0, 55.0, 0.0),)


def test_crossing_is_kept_when_no_ping_lands_within_the_radius():
    crossing = StopArrival(epoch=50.0, detect_epoch=55.0, gap_s=10.0)
    state = _state([(45.0, 40.0), (55.0, 180.0)], [crossing])
    assert radius_arrivals(state, 30.0) == (crossing,)


def test_stops_far_behind_the_first_ping_get_no_arrival():
    state = _state([(0.0, 900.0), (10.0, 1000.0)], [None, None, None], (0.0, 600.0, 890.0))
    assert radius_arrivals(state, 30.0) == (None, None, StopArrival(0.0, 0.0, 0.0))


def test_zero_radius_means_crossing_only():
    state = _state([(0.0, 100.0)], [None])
    assert radius_arrivals(state, 0.0) == state.arrivals


# ---------------------------------------------------------------------------
# Records and frame
# ---------------------------------------------------------------------------


def _profile(start_m: float = 0.0) -> list[float]:
    """Progress every 5 s: 3 min at the start, then 10 m/s with a 150 s layover 10 m short of stop 2."""
    out = [start_m] * 37
    end = (N_STOPS - 1) * STOP_SPACING_M + 100.0
    p, waited = start_m, 0
    while p < end:
        if start_m < 1190.0 and p == 1190.0 and waited < 30:
            waited += 1
        else:
            step = p + 50.0
            p = 1190.0 if start_m < 1190.0 and p < 1190.0 <= step else min(step, end)
        out.append(p)
    return out


def _rows(service_date: str, profile: list[float]) -> pd.DataFrame:
    t0 = pd.Timestamp(service_date, tz=TZ).timestamp() + 8 * 3600
    return pd.DataFrame(
        {
            "kind": "vehicle_position",
            "ts": pd.to_datetime([t0 + 5 * k for k in range(len(profile))], unit="s", utc=True),
            "lat": LAT0 + 2.0 / M_DEG,
            "lon": [_lon(p) for p in profile],
            "trip_id": "t_day",
            "route_id": "rA",
            "vehicle_id": "v1",
        }
    )


@pytest.fixture(scope="module")
def feed(tmp_path_factory):
    return GtfsStaticLoader(_write_feed(tmp_path_factory.mktemp("targets") / "gtfs.zip"))


def _records(feed, rows: pd.DataFrame, radius: float = 30.0):
    by_day, _ = prepare_trip_records(
        rows,
        feed,
        config_timezone=TZ,
        holiday_region=None,
        params=LiveFrameParams(arrival_radius_m=radius),
    )
    return by_day


def test_the_state_keeps_crossings_and_targets_are_carried_apart(feed):
    rows = _rows(DAY, _profile())
    rec = _records(feed, rows)[DAY][0]
    crossing = _records(feed, rows, radius=0.0)[DAY][0]
    assert rec.state.arrivals == crossing.state.arrivals
    assert crossing.target_arrivals == crossing.state.arrivals
    # the layover 10 m short of stop 2: reached on arrival there, not when the bus leaves
    assert rec.target_arrivals[2].epoch < rec.state.arrivals[2].epoch - 100.0


def test_a_trip_first_seen_mid_route_fabricates_nothing(feed):
    profile = _profile(start_m=2390.0)  # 10 m short of stop 4
    rec = _records(feed, _rows(DAY, profile))[DAY][0]
    first = rec.state.pings[0][0]
    assert rec.target_arrivals[:4] == (None,) * 4
    assert rec.target_arrivals[4].epoch == first  # the validator records it at the first ping
    table = arrivals_table([rec])
    # ...but "was already there when first seen" is no arrival time for the segment statistics
    assert table["arrival_epoch"].iloc[:5].isna().all()
    assert table["arrival_epoch"].iloc[5:].notna().all()


def _dataset(feed, radius: float):
    rows = pd.concat([_rows(DAY, _profile()), _rows(OTHER_DAY, _profile())], ignore_index=True)
    by_day = _records(feed, rows, radius)
    params = LiveFrameParams(arrival_radius_m=radius)
    data = build_live_dataset(
        [DAY], [OTHER_DAY], lambda d: by_day[d], tz=TZ, holiday_region=None, params=params
    )
    return data, by_day


def test_features_equal_the_serving_path_under_the_radius_rule(feed):
    data, by_day = _dataset(feed, 30.0)
    rec = by_day[OTHER_DAY][0]
    matcher = ForwardMatcher(
        build_polyline(
            [(LAT0, _lon(i * 300.0)) for i in range(int(N_STOPS * STOP_SPACING_M / 300) + 2)]
        )
    )
    pings = [
        Ping(ts.timestamp(), lat, lon)
        for ts, lat, lon in _rows(OTHER_DAY, _profile())[["ts", "lat", "lon"]].itertuples(
            index=False
        )
    ]
    rows = data.frame[data.frame.day == OTHER_DAY]
    state, fed = None, 0
    for t in sorted(rows["t"].unique()):
        while fed < len(pings) and pings[fed].epoch <= t:
            state = update_trip_state(
                state,
                pings[fed],
                polyline=matcher,
                stop_progress_m=rec.ctx.stop_progress_m,
                trip_key=rec.ctx.trip_key,
            )
            fed += 1
        live = assemble_live_features(rec.ctx, data.assets, state, t)
        got = rows[rows.t == t].sort_values("stop_idx")
        served = live[live.stop_idx.isin(got.stop_idx)].sort_values("stop_idx")
        assert len(served) == len(got) > 0
        for name in LIVE_FEATURES:
            np.testing.assert_array_equal(
                served[name].to_numpy(np.float32), got[name].to_numpy(np.float32), err_msg=name
            )


def test_rows_stop_once_the_validator_would_count_the_stop_reached(feed):
    data, by_day = _dataset(feed, 30.0)
    rec = by_day[OTHER_DAY][0]
    reached = rec.target_arrivals[2].epoch
    rows = data.frame[(data.frame.day == OTHER_DAY) & (data.frame.stop_idx == 2)]
    assert (rows[TARGET_COLUMN] > 0).all() and (rows["t"] < reached).all()
    np.testing.assert_allclose(rows["t"] + rows[TARGET_COLUMN], reached)
    # the layover instants still predict the stops further on
    after = data.frame[(data.frame.day == OTHER_DAY) & (data.frame.t > reached)]
    assert 3 in set(after["stop_idx"]) and 2 not in set(after["stop_idx"])


# ---------------------------------------------------------------------------
# The radius is on by default, 0 is crossing-only, and the value is recorded
# ---------------------------------------------------------------------------


def test_the_default_is_the_validators_30_m():
    assert LiveFrameParams().arrival_radius_m == 30.0


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, None])
def test_bad_radius_is_rejected(bad):
    with pytest.raises(ValueError, match="arrival_radius_m"):
        LiveFrameParams(arrival_radius_m=bad)


@pytest.mark.parametrize("radius", [0.0, 30.0])
def test_live_json_records_the_radius(feed, tmp_path, radius):
    data, _ = _dataset(feed, radius)
    write_live_assets(tmp_path, data)
    assert json.loads((tmp_path / "live.json").read_text())["arrival_radius_m"] == radius


def test_records_built_with_another_radius_are_refused(feed):
    by_day = _records(feed, _rows(DAY, _profile()), radius=30.0)
    with pytest.raises(ValueError, match="arrival_radius_m"):
        build_live_dataset(
            [DAY],
            [],
            lambda d: by_day[d],
            tz=TZ,
            holiday_region=None,
            params=LiveFrameParams(arrival_radius_m=0.0),
        )


def test_live_cv_defaults_to_the_same_radius():
    required = "--scheme kfold --experiment e --observations o --static s --days a:b --out x"
    assert _parse_args(required.split()).arrival_radius_m == 30.0
    assert _parse_args([*required.split(), "--arrival-radius-m", "0"]).arrival_radius_m == 0.0
