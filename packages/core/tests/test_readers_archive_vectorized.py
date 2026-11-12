"""Vectorized archive reader == the per-row adapter path, plus null handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from stoptimes.core._archive_frame import observation_frame_from_raw
from stoptimes.core.contracts.adapters import observation_from_tu_row, observation_from_vp_row
from stoptimes.core.contracts.data import (
    OBSERVATION_TU_SCHEMA,
    OBSERVATION_VP_SCHEMA,
    ObservationKind,
    coerce_utc_ns,
)
from stoptimes.core.readers import read_archive_parquet

TS = pd.Timestamp("2026-01-01T08:00:00", tz="UTC")


def _vp(i: int, **kw) -> dict:
    row = {
        "feed_name": "f", "vehicle_id": f"v{i}", "ts": TS + pd.Timedelta(seconds=i),
        "lat": 42.0 + i / 100, "lon": -71.0, "bearing": 10.0 * i, "speed": 5.0,
        "trip_id": f"t{i}", "current_stop_sequence": i, "current_status": "IN_TRANSIT_TO",
        "stop_id": f"s{i}", "ingested_at": TS + pd.Timedelta(seconds=i + 5),
    }
    row.update(kw)
    return row


def _tu(i: int, **kw) -> dict:
    row = {
        "feed_name": "f", "route_id": "r1", "trip_id": f"t{i}", "start_date": "20260101",
        "direction_id": i % 2, "vehicle_id": f"v{i}", "trip_schedule_relationship": "SCHEDULED",
        "revenue": True, "stop_id": f"s{i}", "stop_sequence": i,
        "arrival_time": TS + pd.Timedelta(minutes=i), "arrival_delay": 30,
        "arrival_uncertainty": 15, "departure_time": TS + pd.Timedelta(minutes=i, seconds=30),
        "departure_delay": 30, "departure_uncertainty": 15,
        "stu_schedule_relationship": "SCHEDULED", "ts": TS + pd.Timedelta(seconds=i),
        "ingested_at": TS + pd.Timedelta(seconds=i + 5),
    }
    row.update(kw)
    return row


def _row_path(raw: pd.DataFrame, kind: ObservationKind) -> pd.DataFrame:
    """The reference: per-row adapters, as the reader used to do."""
    is_vp = kind is ObservationKind.VEHICLE_POSITION
    schema = OBSERVATION_VP_SCHEMA if is_vp else OBSERVATION_TU_SCHEMA
    adapter = observation_from_vp_row if is_vp else observation_from_tu_row
    out = pd.DataFrame([adapter(r, "src").model_dump() for r in raw.to_dict("records")])
    out = out.reindex(columns=schema.column_names)
    for col in schema.columns:
        if col.dtype.startswith("datetime"):
            out[col.name] = coerce_utc_ns(out[col.name])
        elif col.dtype == "int64":
            out[col.name] = out[col.name].astype("Int64")
    return out


def _assert_same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a.columns) == list(b.columns)
    for col in a.columns:
        assert a[col].isna().tolist() == b[col].isna().tolist(), col
        assert a[col].dropna().tolist() == b[col].dropna().tolist(), col
    pd.testing.assert_frame_equal(a, b)


def test_vp_matches_row_path_with_nulls():
    raw = pd.DataFrame([
        _vp(1),
        _vp(2, bearing=np.nan, speed=None, current_status=None, stop_id=None),
        _vp(3, current_stop_sequence=None, stop_id=np.nan),
        _vp(4, vehicle_id=pd.NA),
    ])
    kind = ObservationKind.VEHICLE_POSITION
    _assert_same(observation_frame_from_raw(raw, kind), _row_path(raw, kind))


def test_tu_matches_row_path_with_nulls():
    raw = pd.DataFrame([
        _tu(1),
        _tu(2, arrival_time=pd.NaT, arrival_delay=None, revenue=None, direction_id=None),
        _tu(3, departure_time=None, vehicle_id=np.nan, stu_schedule_relationship=None),
    ])
    kind = ObservationKind.TRIP_UPDATE
    _assert_same(observation_frame_from_raw(raw, kind), _row_path(raw, kind))


def test_null_string_nan_is_missing_not_error():
    raw = pd.DataFrame([_vp(1, stop_id=float("nan"), current_status=float("nan"))])
    out = observation_frame_from_raw(raw, ObservationKind.VEHICLE_POSITION)
    assert out["stop_id"].isna().all() and out["current_status"].isna().all()
    assert out["stop_id"].iloc[0] is None


@pytest.mark.parametrize("kind,row_fn,col", [
    (ObservationKind.VEHICLE_POSITION, _vp, "trip_id"),
    (ObservationKind.TRIP_UPDATE, _tu, "trip_id"),
    (ObservationKind.TRIP_UPDATE, _tu, "stop_id"),
    (ObservationKind.TRIP_UPDATE, _tu, "stop_sequence"),
])
def test_required_null_raises_with_count_and_example(kind, row_fn, col):
    raw = pd.DataFrame([row_fn(1), row_fn(2, **{col: None}), row_fn(3, **{col: None})])
    with pytest.raises(ValueError, match=rf"2 row\(s\) with null '{col}'.*first at row 1"):
        observation_frame_from_raw(raw, kind)


def test_missing_required_column_raises():
    raw = pd.DataFrame([_vp(1)]).drop(columns=["lat"])
    with pytest.raises(ValueError, match="missing required column"):
        observation_frame_from_raw(raw, ObservationKind.VEHICLE_POSITION)


def test_reader_derives_route_from_partition_and_filters(tmp_path: Path):
    for day, route in ((1, "10"), (1, "20")):
        d = tmp_path / f"year=2026/month=1/day={day}/route_id={route}"
        d.mkdir(parents=True)
        pd.DataFrame([_vp(1, trip_id=f"t{route}", stop_id=None)]).to_parquet(d / "a.parquet")
    kind = ObservationKind.VEHICLE_POSITION
    df = read_archive_parquet(str(tmp_path), kind, source_id="x")
    assert dict(zip(df["trip_id"], df["route_id"], strict=True)) == {"t10": "10", "t20": "20"}
    only = read_archive_parquet(str(tmp_path), kind, source_id="x", routes=["20"])
    assert only["route_id"].tolist() == ["20"]
    assert only["stop_id"].isna().all()
    assert list(only.columns) == [*OBSERVATION_VP_SCHEMA.column_names, "source_id", "kind"]


def test_summarize_archive_matches_full_read(tmp_path: Path):
    for day in (1, 2, 5):
        d = tmp_path / f"year=2026/month=1/day={day}/route_id=10"
        d.mkdir(parents=True)
        rows = [_vp(i, ts=TS + pd.Timedelta(days=day, seconds=i)) for i in range(1, 4)]
        pd.DataFrame(rows).to_parquet(d / "a.parquet")
    from stoptimes.core.readers import summarize_archive_parquet

    kind = ObservationKind.VEHICLE_POSITION
    for window in ({}, {"start_date": "2026-01-02", "end_date": "2026-01-05"}):
        df = read_archive_parquet(str(tmp_path), kind, source_id="x", **window)
        count, low, high = summarize_archive_parquet(str(tmp_path), **window)
        assert (count, low, high) == (len(df), df["ts"].min(), df["ts"].max())
        assert str(low) == str(df["ts"].min())
    assert summarize_archive_parquet(str(tmp_path), start_date="2030-01-01") == (0, None, None)
