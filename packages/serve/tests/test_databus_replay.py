"""Replay: the Redis-input path and the VehiclePositions-feed path give identical predictions.

`val` scores the model from databus's *published* VehiclePositions feed; the engine reads the
same state straight from Redis. If both paths turn the same pings into the same records and the
same `LiveSession` predictions, a `val` result is a faithful preview of what the engine writes.

Per tick, the same Redis state is read twice:

* feed path: databus's VP builder (restated in `databuskit.vehicle_positions_feed`) → JSON →
  `core.realtime.gtfsrt_json.parse_vp_feed` → records;
* Redis path: `serve.databus.ingest.read_snapshot` → records.

Both go through `observe_records` (the val feeding order) into separate sessions and are predicted
at the same instant.
"""

from __future__ import annotations

import json

import pandas as pd

from stoptimes.core.features.live import LIVE_FEATURES
from stoptimes.core.realtime.gtfsrt_json import parse_vp_feed
from stoptimes.serve.databus.engine import observe_records, rows_by_key
from stoptimes.serve.databus.ingest import read_snapshot
from stoptimes.serve.databus.publish import HorizonUncertainty, build_entries
from stoptimes.serve.live_session import LiveSession


def _session(kit):
    return LiveSession(kit.StubStatic(), kit.make_assets(), features=LIVE_FEATURES, tz=kit.TZ, holiday_region="US_MA")


def _replay(kit, dbkit, *, with_trip_hash=True, start_date="20261014"):
    r = dbkit.FakeRedis()
    dbkit.seed_run(r, "r1", trip_id="trip1", vehicle="v1", with_trip_hash=with_trip_hash, start_date=start_date)
    dbkit.seed_run(r, "r2", trip_id="trip2", vehicle="v2", with_trip_hash=with_trip_hash, start_date=start_date)
    r.hset("vehicle:v2:metadata", {"id": "v2", "label": "Bus 2"})
    a = kit.drive("trip1", seed=11, delay_s=40.0)
    b = kit.drive("trip2", seed=12)
    events = sorted([(p.epoch, "v1", "r1", p, i) for i, p in enumerate(a)] + [(p.epoch, "v2", "r2", p, i) for i, p in enumerate(b)])
    feed_session, redis_session, model = _session(kit), _session(kit), kit.SumModel()
    compared = 0
    for epoch, vehicle, run_id, ping, i in events:
        dbkit.write_position(r, vehicle, ping, speed=5.0 + (i % 3))
        dbkit.write_stop_status(r, run_id, current_stop_sequence=1 + i // 6, current_status="IN_TRANSIT_TO")
        t = epoch + 2.0

        feed_records = parse_vp_feed(json.loads(json.dumps(dbkit.vehicle_positions_feed(r, t))))[1]
        snapshot = read_snapshot(r)
        redis_records = [p.record for p in snapshot.pings]
        assert redis_records == feed_records  # identical inputs, field for field

        keys_feed = observe_records(feed_session, feed_records)
        keys_redis = observe_records(redis_session, redis_records)
        assert keys_feed == keys_redis
        f_feed = feed_session.predict(model, keys_feed, t)
        f_redis = redis_session.predict(model, keys_redis, t)
        pd.testing.assert_frame_equal(f_feed, f_redis)

        # and what gets published from them is the same too
        u = HorizonUncertainty()
        g_feed, g_redis = rows_by_key(f_feed), rows_by_key(f_redis)
        assert g_feed == g_redis
        for rec in redis_records:
            key = (rec.trip_id, "20261014", rec.vehicle_id)
            out = [
                build_entries(g.get(key, []), t, current_stop_sequence=rec.state.current_stop_sequence,
                              current_status=rec.state.current_status, max_horizon_s=1200, uncertainty=u)
                for g in (g_feed, g_redis)
            ]
            assert out[0] == out[1]
        compared += len(f_redis)
    return compared


def test_redis_and_vehicle_positions_feed_paths_predict_identically(kit, dbkit):
    assert _replay(kit, dbkit) > 500  # many (tick, stop) predictions, two concurrent vehicles


def test_parity_holds_without_trip_projection_or_start_date(kit, dbkit):
    # older databus: no run:<id>:trip and no start_date -> both paths derive the service date
    assert _replay(kit, dbkit, with_trip_hash=False, start_date=None) > 500
