"""Read in-progress runs from databus Redis as the same records the VehiclePositions parser yields.

Input (b) of DATABUS_INTEGRATION §3: ``runs:in_progress`` → ``run:<id>`` (``vehicle``) →
``run:<id>:trip`` (falling back to the run hash, as databus's builder does) →
``vehicle:<id>:position`` (+ ``vehicle:<id>:metadata`` for the descriptor id, and
``run:<id>:vehicle_stop_status``).

Each in-progress run becomes one :class:`~stoptimes.core.realtime.gtfsrt_json.VehiclePositionRecord`
built field by field the way databus's ``build_vehicle_position_entity`` + ``parse_vp_feed``
would build it from the same hashes. That is what keeps ``val`` (which reads the published
VehiclePositions feed) a valid preview of this engine: see ``tests/test_databus_replay.py``.

One deliberate difference: databus stamps a position hash without ``timestamp`` with the
*feed build time*; this reader skips such a run (``no_timestamp``) instead, because a ping
whose time is unknown would look fresh forever.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from stoptimes.core.domain.models import VehicleState
from stoptimes.core.realtime.gtfsrt_json import VehiclePositionRecord
from stoptimes.serve.databus.resp import RedisLike
from stoptimes.serve.databus.vendored import keys

RUNS_IN_PROGRESS = "runs:in_progress"
"""Hard-coded in databus (``runs/domain/lifecycle/actions.py``); not in ``keys.py``."""

STOPPED_AT = "STOPPED_AT"


@dataclass(frozen=True)
class RunPing:
    """One in-progress run's latest ping, as a VehiclePositions record, plus its databus run id."""

    run_id: str
    redis_vehicle_id: str
    record: VehiclePositionRecord


@dataclass
class Snapshot:
    pings: list[RunPing] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)
    n_runs: int = 0


def _nonempty(mapping: dict[str, str], name: str) -> str | None:
    value = mapping.get(name)
    return value if value not in (None, "") else None


def _opt_float(mapping: dict[str, str], name: str) -> float | None:
    value = _nonempty(mapping, name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _opt_int(mapping: dict[str, str], name: str) -> int | None:
    value = _nonempty(mapping, name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _trip_fields(client: RedisLike, run_id: str, run: dict[str, str]) -> dict[str, str]:
    trip = {k: v for k, v in (client.hgetall(keys.trip_key(run_id)) or {}).items() if v != ""}
    if not trip:  # databus builder: fall back to the flat run hash
        trip = {k: v for k, v in run.items() if v != ""}
    return trip


def read_run(client: RedisLike, run_id: str) -> RunPing | str:
    """The run's ping, or the reason it was skipped."""
    run = client.hgetall(keys.run_key(run_id)) or {}
    if not run:
        return "no_run_hash"
    vehicle = _nonempty(run, "vehicle")
    if vehicle is None:
        return "no_vehicle"
    trip = _trip_fields(client, run_id, run)
    trip_id = _nonempty(trip, "trip_id")
    if trip_id is None:
        return "no_trip_id"
    position = client.hgetall(keys.position_key(vehicle)) or {}
    lat, lon = _opt_float(position, "latitude"), _opt_float(position, "longitude")
    if lat is None or lon is None:
        return "no_position"
    epoch = _opt_int(position, "timestamp")
    if epoch is None:
        return "no_timestamp"
    status = client.hgetall(keys.stop_status_key(run_id)) or {}
    meta = client.hgetall(keys.metadata_key(vehicle)) or {}
    record = VehiclePositionRecord(
        trip_id=trip_id,
        route_id=_nonempty(trip, "route_id") or "",
        direction_id=_opt_int(trip, "direction_id"),
        start_date=_nonempty(trip, "start_date"),
        vehicle_id=_nonempty(meta, "id") or vehicle,
        state=VehicleState(
            epoch=float(epoch),
            lat=lat,
            lon=lon,
            progress_m=None,
            speed=_opt_float(position, "speed"),
            current_status=_nonempty(status, "current_status"),
            current_stop_sequence=_opt_int(status, "current_stop_sequence"),
        ),
    )
    return RunPing(run_id=run_id, redis_vehicle_id=vehicle, record=record)


def read_snapshot(client: RedisLike) -> Snapshot:
    """Every in-progress run's latest ping (sorted by run id) and per-reason skip counts."""
    snapshot = Snapshot()
    run_ids = sorted(client.smembers(RUNS_IN_PROGRESS) or [])
    snapshot.n_runs = len(run_ids)
    for run_id in run_ids:
        result = read_run(client, run_id)
        if isinstance(result, str):
            snapshot.skipped[result] += 1
        else:
            snapshot.pings.append(result)
    return snapshot
