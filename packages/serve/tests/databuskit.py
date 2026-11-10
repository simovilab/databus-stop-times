"""Test helpers for the databus engine: an in-memory Redis, databus-shaped seeding, and a VP-feed
builder that mirrors databus's ``schedule_engine/builders.py::build_vehicle_position_entity``.

The seeding writes exactly what databus writes (all hash values are strings):

* ``runs:in_progress`` (set), ``run:<id>`` (hash, ``vehicle`` + trip fields), ``run:<id>:trip``
  (GTFS-RT TripDescriptor projection), ``vehicle:<id>:current_run``;
* ``vehicle:<id>:position`` (``position.validate_for_write``: floats as ``str(float)``,
  ``timestamp`` as ``str(int)``), ``run:<id>:vehicle_stop_status``.
"""

from __future__ import annotations

from typing import Any


class FakeRedis:
    """The engine's slice of redis-py (``decode_responses=True``) plus the writers seeding needs.

    TTLs are recorded, and honoured against an injectable clock.
    """

    def __init__(self, clock=lambda: 0.0) -> None:
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.expiry: dict[str, float] = {}
        self.ttl: dict[str, int] = {}
        self.clock = clock
        self.set_calls: list[str] = []

    def _alive(self, name: str) -> bool:
        exp = self.expiry.get(name)
        if exp is not None and self.clock() >= exp:
            self.strings.pop(name, None)
            self.expiry.pop(name, None)
            return False
        return True

    # engine surface
    def get(self, name: str) -> str | None:
        return self.strings.get(name) if self._alive(name) else None

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        assert isinstance(value, str)
        self.strings[name] = value
        self.set_calls.append(name)
        if ex is not None:
            self.ttl[name] = int(ex)
            self.expiry[name] = self.clock() + int(ex)
        return True

    def smembers(self, name: str) -> set[str]:
        return set(self.sets.get(name, set()))

    def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    # seeding surface
    def sadd(self, name: str, *values: str) -> None:
        self.sets.setdefault(name, set()).update(values)

    def srem(self, name: str, *values: str) -> None:
        self.sets.get(name, set()).difference_update(values)

    def hset(self, name: str, mapping: dict[str, Any]) -> None:
        self.hashes.setdefault(name, {}).update({k: str(v) for k, v in mapping.items()})


def seed_run(
    r: FakeRedis,
    run_id: str,
    *,
    trip_id: str,
    vehicle: str,
    route_id: str = "R1",
    start_date: str | None = "20261014",
    direction_id: int | None = 0,
    with_trip_hash: bool = True,
) -> None:
    run = {
        "run_id": run_id,
        "route_id": route_id,
        "trip_id": trip_id,
        "direction_id": "" if direction_id is None else str(direction_id),
        "shape_id": "shp1",
        "schedule_relationship": "SCHEDULED",
        "run_lifecycle_state": "in_progress",
        "vehicle": vehicle,
    }
    if start_date:
        run["start_date"] = start_date
    r.hset(f"run:{run_id}", run)
    if with_trip_hash:
        trip = {k: v for k, v in run.items() if k in ("trip_id", "route_id", "direction_id", "schedule_relationship", "start_date") and v != ""}
        r.hset(f"run:{run_id}:trip", trip)
    r.strings[f"vehicle:{vehicle}:current_run"] = run_id
    r.sadd("runs:in_progress", run_id)


def write_position(r: FakeRedis, vehicle: str, ping, *, speed: float | None = None, with_timestamp: bool = True) -> None:
    mapping = {"latitude": str(float(ping.lat)), "longitude": str(float(ping.lon))}
    if speed is not None:
        mapping["speed"] = str(float(speed))
    if with_timestamp:
        mapping["timestamp"] = str(int(ping.epoch))
    r.hset(f"vehicle:{vehicle}:position", mapping)


def write_stop_status(r: FakeRedis, run_id: str, *, current_stop_sequence: int | None, current_status: str, stop_id: str | None = None) -> None:
    mapping: dict[str, Any] = {"current_status": current_status}
    if current_stop_sequence is not None:
        mapping["current_stop_sequence"] = str(int(current_stop_sequence))
    if stop_id:
        mapping["stop_id"] = stop_id
    r.hset(f"run:{run_id}:vehicle_stop_status", mapping)


# -- databus's VehiclePositions builder, restated (backend/schedule_engine/builders.py @ 1be2da1) ----


def _trip_from_redis(h: dict[str, str]) -> dict:
    out: dict[str, Any] = {}
    for f in ("trip_id", "route_id", "schedule_relationship", "start_time", "start_date"):
        if h.get(f) not in (None, ""):
            out[f] = h[f]
    if h.get("direction_id") not in (None, ""):
        out["direction_id"] = int(h["direction_id"])
    return out


def _position_from_redis(h: dict[str, str]) -> dict:
    out: dict[str, Any] = {}
    for f in ("latitude", "longitude", "bearing", "speed", "odometer"):
        if h.get(f) not in (None, ""):
            out[f] = float(h[f])
    if h.get("timestamp") not in (None, ""):
        out["timestamp"] = int(h["timestamp"])
    return out


def _stop_status_from_redis(h: dict[str, str]) -> dict:
    out: dict[str, Any] = {}
    if h.get("current_stop_sequence") not in (None, ""):
        out["current_stop_sequence"] = int(h["current_stop_sequence"])
    if h.get("stop_id") not in (None, ""):
        out["stop_id"] = h["stop_id"]
    if h.get("current_status"):
        out["current_status"] = h["current_status"]
    return out


def vehicle_positions_feed(r: FakeRedis, now: float) -> dict:
    """The JSON VehiclePositions FeedMessage databus would publish from *r* at *now*."""
    entities = []
    for run_id in sorted(r.smembers("runs:in_progress")):
        run = r.hgetall(f"run:{run_id}")
        vehicle_id = run.get("vehicle", "")
        trip = _trip_from_redis(r.hgetall(f"run:{run_id}:trip")) or _trip_from_redis(run)
        pos = _position_from_redis(r.hgetall(f"vehicle:{vehicle_id}:position"))
        status = r.hgetall(f"run:{run_id}:vehicle_stop_status")
        meta = r.hgetall(f"vehicle:{vehicle_id}:metadata")
        v: dict[str, Any] = {"trip": trip, "vehicle": {"id": meta.get("id", vehicle_id), "label": meta.get("label", vehicle_id)}}
        ts = pos.pop("timestamp", None)
        if pos:
            v["position"] = pos
        v["timestamp"] = ts if ts is not None else int(now)
        v.update(_stop_status_from_redis(status))
        entities.append({"id": vehicle_id, "vehicle": v})
    return {"header": {"gtfs_realtime_version": "2.0", "timestamp": int(now)}, "entity": entities}
