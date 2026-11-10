"""Unit tests for the databus engine's pieces: ingest, publish rules, RESP client, config."""

from __future__ import annotations

import json
import socket
import threading

import pytest

from stoptimes.core.features.trip_state import Ping
from stoptimes.serve.databus import ingest, publish
from stoptimes.serve.databus.engine import EngineConfig, EngineConfigError
from stoptimes.serve.databus.resp import RedisAddress, RedisError, RespClient
from stoptimes.serve.databus.vendored import keys, stop_time_updates

# -- ingest ------------------------------------------------------------------------


def test_ingest_builds_the_record_databus_would_publish(dbkit):
    r = dbkit.FakeRedis()
    dbkit.seed_run(r, "42", trip_id="trip1", vehicle="bus7")
    dbkit.write_position(r, "bus7", Ping(1000.0, 42.0, -71.0), speed=4.5)
    dbkit.write_stop_status(r, "42", current_stop_sequence=3, current_status="INCOMING_AT")
    snap = ingest.read_snapshot(r)
    assert snap.n_runs == 1 and not snap.skipped
    (ping,) = snap.pings
    rec = ping.record
    assert (ping.run_id, rec.trip_id, rec.route_id, rec.direction_id, rec.start_date, rec.vehicle_id) == (
        "42", "trip1", "R1", 0, "20261014", "bus7",
    )
    assert (rec.state.epoch, rec.state.lat, rec.state.lon, rec.state.speed) == (1000.0, 42.0, -71.0, 4.5)
    assert (rec.state.current_stop_sequence, rec.state.current_status) == (3, "INCOMING_AT")


def test_ingest_falls_back_to_the_run_hash_and_uses_the_metadata_id(dbkit):
    r = dbkit.FakeRedis()
    dbkit.seed_run(r, "1", trip_id="trip1", vehicle="v1", with_trip_hash=False, start_date=None)
    r.hset("vehicle:v1:metadata", {"id": "UCR-07"})
    dbkit.write_position(r, "v1", Ping(5.0, 1.0, 2.0))
    (ping,) = ingest.read_snapshot(r).pings
    assert ping.record.trip_id == "trip1" and ping.record.start_date is None
    assert ping.record.vehicle_id == "UCR-07" and ping.redis_vehicle_id == "v1"


@pytest.mark.parametrize(
    "setup, reason",
    [
        (lambda r, k: r.sadd("runs:in_progress", "9"), "no_run_hash"),
        (lambda r, k: (k.seed_run(r, "9", trip_id="t", vehicle="v"), r.hashes["run:9"].pop("vehicle")), "no_vehicle"),
        (lambda r, k: k.seed_run(r, "9", trip_id="t", vehicle="v"), "no_position"),
        (
            lambda r, k: (k.seed_run(r, "9", trip_id="t", vehicle="v"), k.write_position(r, "v", Ping(1.0, 1.0, 1.0), with_timestamp=False)),
            "no_timestamp",
        ),
        (
            lambda r, k: (k.seed_run(r, "9", trip_id="", vehicle="v", with_trip_hash=False), k.write_position(r, "v", Ping(1.0, 1.0, 1.0))),
            "no_trip_id",
        ),
    ],
)
def test_ingest_counts_why_a_run_was_skipped(dbkit, setup, reason):
    r = dbkit.FakeRedis()
    setup(r, dbkit)
    snap = ingest.read_snapshot(r)
    assert snap.pings == [] and dict(snap.skipped) == {reason: 1}


# -- publish rules -----------------------------------------------------------------


def _rows(*horizons):
    return [publish.StopRow(seq, f"s{seq}", h) for seq, h in horizons]


def test_passed_stops_are_never_published():
    rows = _rows((3, 10.0), (4, 60.0), (5, 120.0))
    u = publish.HorizonUncertainty()
    incoming, dropped = publish.build_entries(rows, 100.0, current_stop_sequence=4, current_status="INCOMING_AT", max_horizon_s=1200, uncertainty=u)
    assert [e["stop_sequence"] for e in incoming] == [4, 5] and dropped["passed"] == 1
    stopped, dropped = publish.build_entries(rows, 100.0, current_stop_sequence=4, current_status="STOPPED_AT", max_horizon_s=1200, uncertainty=u)
    assert [e["stop_sequence"] for e in stopped] == [5] and dropped["passed"] == 2
    unknown, _ = publish.build_entries(rows, 100.0, current_stop_sequence=None, current_status=None, max_horizon_s=1200, uncertainty=u)
    assert [e["stop_sequence"] for e in unknown] == [3, 4, 5]


def test_horizon_cap_past_clamp_and_five_field_shape():
    rows = _rows((1, -30.0), (2, 600.4), (3, 1300.0), (4, float("nan")))
    entries, dropped = publish.build_entries(
        rows, 1000.0, current_stop_sequence=None, current_status=None, max_horizon_s=1200, uncertainty=publish.HorizonUncertainty()
    )
    assert entries == [
        {"stop_sequence": 1, "stop_id": "s1", "arrival_time": 1000, "departure_time": 1000, "uncertainty": 120},
        {"stop_sequence": 2, "stop_id": "s2", "arrival_time": 1600, "departure_time": 1600, "uncertainty": 120},
    ]
    assert dropped == {"passed": 0, "beyond_horizon": 1, "invalid": 1, "monotone_adjusted": 0}
    # the vendored databus contract round-trips it unchanged
    assert stop_time_updates.from_redis(stop_time_updates.to_redis(entries)) == entries


def test_arrival_times_never_decrease_along_the_trip():
    rows = _rows((1, 100.0), (2, 221.0), (3, 214.0), (4, 400.0), (5, 390.0), (6, 1300.0))
    entries, dropped = publish.build_entries(
        rows, 0.0, current_stop_sequence=None, current_status=None, max_horizon_s=1200, uncertainty=publish.HorizonUncertainty()
    )
    assert [e["arrival_time"] for e in entries] == [100, 221, 221, 400, 400]
    assert (dropped["monotone_adjusted"], dropped["beyond_horizon"]) == (2, 1)


def test_uncertainty_comes_from_horizon_buckets_when_the_artifact_has_them():
    from stoptimes.core.contracts.artifact import HorizonScore

    class Meta:
        scores_by_horizon = [
            HorizonScore(horizon_min_s=0, horizon_max_s=300, n=10, mae_s=31.6),
            HorizonScore(horizon_min_s=300, horizon_max_s=None, n=10, mae_s=88.2),
        ]

    u = publish.HorizonUncertainty.from_meta(Meta())
    assert (u.source, u(10.0), u(299.0), u(300.0), u(5000.0)) == ("scores_by_horizon", 32, 32, 88, 88)
    empty = publish.HorizonUncertainty.from_meta(type("M", (), {"scores_by_horizon": []})(), default_s=90)
    assert (empty.source, empty(10.0)) == ("constant", 90)


def test_write_run_sets_projection_and_meta_with_ttl_and_skips_empty(dbkit):
    r = dbkit.FakeRedis()
    entry = {"stop_sequence": 2, "stop_id": "s2", "arrival_time": 1600, "departure_time": 1600, "uncertainty": 120}
    assert publish.write_run(r, "7", [entry], suffix=":shadow", ttl_s=60, source_ts=990.7, computed_at=1000.2, model="stoptimes-bucr/1")
    key = keys.stop_time_updates_key("7") + ":shadow"
    assert key == "run:7:stop_time_updates:shadow"
    assert json.loads(r.get(key)) == [entry] and r.ttl[key] == 60
    assert json.loads(r.get(key + ":meta")) == {"source_ts": 990, "computed_at": 1000, "model": "stoptimes-bucr/1"}
    assert r.ttl[key + ":meta"] == 60
    r.set_calls.clear()
    assert not publish.write_run(r, "7", [], suffix=":shadow", ttl_s=60, source_ts=0, computed_at=0, model="m")
    assert r.set_calls == []  # last good value stays until its TTL


# -- config --------------------------------------------------------------------------


def test_config_defaults_to_shadow_and_refuses_the_primary_key_without_opt_in():
    cfg = EngineConfig.from_env({})
    assert (cfg.key_suffix, cfg.interval_s, cfg.max_horizon_s, cfg.ttl_s, cfg.heartbeat_ttl_s) == (":shadow", 10.0, 1200.0, 60, 30)
    assert cfg.model_ref == "mlflow:stoptimes-bucr@staging"
    with pytest.raises(EngineConfigError, match="G2c"):
        EngineConfig.from_env({"STOPTIMES_ENGINE_KEY_SUFFIX": ""})
    primary = EngineConfig.from_env({"STOPTIMES_ENGINE_KEY_SUFFIX": "", "STOPTIMES_ENGINE_ALLOW_PRIMARY_KEY": "1"})
    assert primary.key_suffix == ""
    with pytest.raises(EngineConfigError):
        EngineConfig.from_env({"STOPTIMES_ENGINE_KEY_SUFFIX": "shadow"})
    tuned = EngineConfig.from_env({"STOPTIMES_ENGINE_INTERVAL_S": "5", "STOPTIMES_ENGINE_MAX_HORIZON_S": "600"})
    assert (tuned.interval_s, tuned.max_horizon_s, tuned.heartbeat_ttl_s) == (5.0, 600.0, 15)


# -- RESP client -----------------------------------------------------------------------


def test_redis_address_from_env_and_url_never_prints_the_password():
    a = RedisAddress.from_env({"REDIS_HOST": "state", "REDIS_PASSWORD": "s3cret"})
    assert (a.host, a.port, a.db, a.password) == ("state", 6379, 0, "s3cret")
    assert "s3cret" not in repr(a)
    b = RedisAddress.from_env({"REDIS_URL": "redis://:p%40ss@h:6380/2", "REDIS_HOST": "ignored"})
    assert (b.host, b.port, b.db, b.password) == ("h", 6380, 2, "p@ss")
    with pytest.raises(ValueError):
        RedisAddress.from_url("rediss://h")


class _MiniRedisServer:
    """Speaks just enough RESP to check the client's encoding and parsing (one connection)."""

    def __init__(self, password: str | None = None) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.password = password
        self.data = {"s": "v", "h": ["f1", "a", "f2", "b"], "set": ["x", "y"]}
        self.commands: list[list[str]] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        conn, _ = self.sock.accept()
        buf = b""
        with conn:
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
                while buf.startswith(b"*") and b"\r\n" in buf:
                    parts, rest = self._parse(buf)
                    if parts is None:
                        break
                    buf = rest
                    self.commands.append(parts)
                    conn.sendall(self._reply(parts))

    @staticmethod
    def _parse(buf: bytes):
        head, _, rest = buf.partition(b"\r\n")
        n = int(head[1:])
        out = []
        for _ in range(n):
            if b"\r\n" not in rest:
                return None, buf
            ln, _, rest = rest.partition(b"\r\n")
            size = int(ln[1:])
            if len(rest) < size + 2:
                return None, buf
            out.append(rest[:size].decode())
            rest = rest[size + 2 :]
        return out, rest

    def _reply(self, parts: list[str]) -> bytes:
        cmd = parts[0].upper()
        if cmd == "AUTH":
            if self.password is None:
                return b"-ERR AUTH <password> called without any password configured for the default user.\r\n"
            return b"+OK\r\n" if parts[-1] == self.password else b"-WRONGPASS invalid password\r\n"
        if cmd == "PING":
            return b"+PONG\r\n"
        if cmd == "GET":
            v = self.data.get(parts[1]) if isinstance(self.data.get(parts[1]), str) else None
            return b"$-1\r\n" if v is None else b"$%d\r\n%s\r\n" % (len(v.encode()), v.encode())
        if cmd == "SET":
            self.data[parts[1]] = parts[2]
            return b"+OK\r\n"
        if cmd in ("HGETALL", "SMEMBERS"):
            items = self.data.get(parts[1], [])
            return b"*%d\r\n" % len(items) + b"".join(b"$%d\r\n%s\r\n" % (len(i), i.encode()) for i in items)
        return b"-ERR unknown\r\n"


def test_resp_client_round_trips_the_commands_the_engine_uses():
    server = _MiniRedisServer(password="pw")
    client = RespClient(RedisAddress(host="127.0.0.1", port=server.port, password="pw"))
    assert client.ping()
    assert client.get("s") == "v" and client.get("missing") is None
    assert client.set("k", 'ü "json"', ex=60) and client.get("k") == 'ü "json"'
    assert client.hgetall("h") == {"f1": "a", "f2": "b"}
    assert client.smembers("set") == {"x", "y"}
    assert server.commands[0] == ["AUTH", "pw"]
    assert ["SET", "k", 'ü "json"', "EX", "60"] in server.commands
    with pytest.raises(RedisError, match="unknown"):
        client.execute("NOPE")
    client.close()


def test_resp_client_tolerates_a_password_against_a_passwordless_dev_server():
    server = _MiniRedisServer(password=None)
    assert RespClient(RedisAddress(host="127.0.0.1", port=server.port, password="from-.env")).ping()


def test_resp_client_raises_on_a_wrong_password():
    server = _MiniRedisServer(password="right")
    with pytest.raises(RedisError, match="WRONGPASS"):
        RespClient(RedisAddress(host="127.0.0.1", port=server.port, password="wrong")).ping()


def test_resp_client_reports_a_refused_connection():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(RedisError, match="cannot connect"):
        RespClient(RedisAddress(host="127.0.0.1", port=port), timeout_s=0.5).ping()
