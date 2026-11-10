"""The databus prediction engine end to end on the synthetic kit: Redis in, :shadow keys out."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from stoptimes.core.features.live import LIVE_FEATURES
from stoptimes.serve.databus.engine import EngineConfig, PredictionEngine
from stoptimes.serve.databus.sources import LoadedModel
from stoptimes.serve.live_session import LiveSession

SHADOW = "run:r1:stop_time_updates:shadow"


class _Meta:
    artifact_id = "stub-live"
    scores_by_horizon: list = []


class FakeModelSource:
    def __init__(self, model) -> None:
        self.current = LoadedModel("stoptimes:stub", "stub/1", "stub/1", _Meta(), None, model)
        self.next: LoadedModel | None = None
        self.checks = 0

    def load(self):
        return self.current

    def check(self):
        self.checks += 1
        if self.next is None:
            return None
        self.current, self.next = self.next, None
        return self.current


class FakeStatic:
    def __init__(self, loader) -> None:
        self.loader, self.sha256, self.refreshes = loader, "ab" * 32, 0

    def refresh(self) -> bool:
        self.refreshes += 1
        return self.refreshes == 1


class Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def rig(kit, dbkit):
    clock = Clock()
    r = dbkit.FakeRedis(clock)
    models = FakeModelSource(kit.SumModel())
    static = FakeStatic(kit.StubStatic())

    def factory(loaded, loader, previous):
        return LiveSession(
            loader, kit.make_assets(), features=LIVE_FEATURES, tz=kit.TZ, holiday_region="US_MA",
            store=previous.store if previous is not None else None,
        )

    def make(**cfg):
        config = replace(EngineConfig(), **cfg)
        engine = PredictionEngine(config, r, models, static, session_factory=factory, clock=clock)
        engine.start()
        return engine

    return type("Rig", (), {"r": r, "clock": clock, "models": models, "static": static, "make": staticmethod(make)})


def _drive_cycles(rig, dbkit, engine, pings, *, run_id="r1", vehicle="v1", offset=1.0):
    payload = None
    for ping in pings:
        dbkit.write_position(rig.r, vehicle, ping)
        rig.clock.t = ping.epoch + offset
        payload = engine.cycle()
    return payload


def test_engine_writes_shadow_projection_meta_and_heartbeat(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    engine = rig.make()
    pings = kit.drive("trip1", seed=1)[:12]
    hb = _drive_cycles(rig, dbkit, engine, pings)
    entries = json.loads(rig.r.get(SHADOW))
    assert entries and [e["stop_sequence"] for e in entries] == sorted({e["stop_sequence"] for e in entries})
    assert set(entries[0]) == {"stop_sequence", "stop_id", "arrival_time", "departure_time", "uncertainty"}
    assert all(e["arrival_time"] >= int(rig.clock.t) and e["arrival_time"] == e["departure_time"] for e in entries)
    assert all(e["uncertainty"] == 120 for e in entries)
    meta = json.loads(rig.r.get(SHADOW + ":meta"))
    assert meta == {"source_ts": int(pings[-1].epoch), "computed_at": int(rig.clock.t), "model": "stub/1"}
    assert rig.r.ttl[SHADOW] == 60 and rig.r.ttl[SHADOW + ":meta"] == 60
    assert rig.r.get("run:r1:stop_time_updates") is None  # shadow only: the real key is databus's
    beat = json.loads(rig.r.get("prediction-engine:heartbeat"))
    assert rig.r.ttl["prediction-engine:heartbeat"] == 30
    assert beat == hb and (beat["runs"], beat["published"], beat["errors"], beat["key_suffix"]) == (1, 1, 0, ":shadow")


def test_engine_never_publishes_stops_databus_says_are_passed(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    engine = rig.make()
    pings = kit.drive("trip1", seed=2)[:10]
    _drive_cycles(rig, dbkit, engine, pings[:-1])
    unrestricted = {e["stop_sequence"] for e in json.loads(rig.r.get(SHADOW))}
    # e.g. a loop section: databus's stop status says the vehicle is already at a later stop
    current = min(unrestricted) + 3
    dbkit.write_stop_status(rig.r, "r1", current_stop_sequence=current, current_status="STOPPED_AT")
    hb = _drive_cycles(rig, dbkit, engine, pings[-1:])
    published = {e["stop_sequence"] for e in json.loads(rig.r.get(SHADOW))}
    assert published and min(published) == current + 1
    assert hb["skipped"]["stops_passed"] >= 3


def test_horizon_cap_limits_what_is_published(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    engine = rig.make(max_horizon_s=150.0)
    _drive_cycles(rig, dbkit, engine, kit.drive("trip1", seed=1)[:6])
    entries = json.loads(rig.r.get(SHADOW))
    assert entries and all(e["arrival_time"] - rig.clock.t <= 150.0 + 1 for e in entries)
    assert len(entries) < 12


def test_a_stale_vehicle_keeps_its_last_good_value_until_the_ttl(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    engine = rig.make()
    pings = kit.drive("trip1", seed=1)[:6]
    _drive_cycles(rig, dbkit, engine, pings)
    last = rig.r.get(SHADOW)
    rig.r.set_calls.clear()
    rig.clock.t = pings[-1].epoch + 45.0  # newest ping now older than the 30 s training bound
    hb = engine.cycle()
    assert SHADOW not in rig.r.set_calls and rig.r.get(SHADOW) == last
    assert hb["published"] == 0 and hb["skipped"] == {"stale_or_no_rows": 1}
    rig.clock.t = pings[-1].epoch + 1.0 + 61.0
    assert rig.r.get(SHADOW) is None  # expired, as databus's builder expects


def test_unservable_trips_and_incomplete_runs_are_counted_not_fatal(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    dbkit.seed_run(rig.r, "r2", trip_id="not-in-gtfs", vehicle="v2")
    dbkit.seed_run(rig.r, "r3", trip_id="trip2", vehicle="v3")  # no position yet
    engine = rig.make()
    ping = kit.drive("trip1", seed=1)[3]
    dbkit.write_position(rig.r, "v2", ping)
    hb = _drive_cycles(rig, dbkit, engine, [ping])
    assert (hb["runs"], hb["published"], hb["errors"]) == (3, 1, 0)
    assert hb["skipped"] == {"no_position": 1, "unservable_trip": 1}


def test_alias_move_swaps_the_model_and_keeps_trip_state(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")
    engine = rig.make(model_recheck_s=30.0)
    pings = kit.drive("trip1", seed=1)
    _drive_cycles(rig, dbkit, engine, pings[:8])
    before = json.loads(rig.r.get(SHADOW))

    class Shifted(type(kit.SumModel())):
        def predict(self, x):
            return super().predict(x) + 60.0

    rig.models.next = LoadedModel("stoptimes:stub", "stub/2", "stub/2", _Meta(), None, Shifted())
    engine._next_model_check = 0.0  # the re-check is due on the next cycle
    n_pings = len(engine.session.store.get(("trip1", "20261014", "v1")).pings)
    hb = _drive_cycles(rig, dbkit, engine, pings[8:9])
    assert rig.models.checks >= 1
    assert hb["model"] == "stub/2" and json.loads(rig.r.get(SHADOW + ":meta"))["model"] == "stub/2"
    # trip state survived the swap: the new session continued the same ping history
    assert len(engine.session.store.get(("trip1", "20261014", "v1")).pings) == n_pings + 1
    after = json.loads(rig.r.get(SHADOW))
    assert before and after


def test_a_failing_model_is_an_error_count_and_the_heartbeat_still_beats(rig, kit, dbkit):
    dbkit.seed_run(rig.r, "r1", trip_id="trip1", vehicle="v1")

    class Broken(type(kit.SumModel())):
        def predict(self, x):
            raise RuntimeError("boom")

    rig.models.current = LoadedModel("stoptimes:stub", "stub/1", "stub/1", _Meta(), None, Broken())
    engine = rig.make()
    hb = _drive_cycles(rig, dbkit, engine, kit.drive("trip1", seed=1)[:4])
    assert hb["errors"] == 1 and hb["error_kinds"] == {"predict": 1} and "boom" in hb["last_error"]
    assert rig.r.get(SHADOW) is None and rig.r.get("prediction-engine:heartbeat")


def test_run_forever_keeps_a_fixed_rate(rig, kit, dbkit):
    engine = rig.make(interval_s=10.0)
    sleeps = []
    engine.run_forever(max_cycles=3, sleep=lambda s: (sleeps.append(s), setattr(rig.clock, "t", rig.clock.t + s)))
    assert engine.cycles == 3 and sleeps == [10.0, 10.0]
