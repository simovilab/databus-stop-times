# stoptimes-serve

The prediction core of the toolkit: load a model, compute its inputs from live data and
produce stop time updates. Training and validation both use it. It also holds a standalone
GTFS-RT publisher (`stoptimes serve`), which is **not under active development**: serving
is parked (see [project status](../../docs/content/7.project/1.status.md)).

## Modules

| Module | What it does |
|---|---|
| `live_session.py` | `LiveSession`: the per-run state behind live-feature serving (trip state per vehicle and trip, schedule and shape context per trip and service day) |
| `estimator.py` | `estimate_stop_times()`: ETAs for a vehicle's upcoming stops, choosing a route-specific or global model from the registry |
| `pipeline.py` | The serving pipeline: six overridable stages (`ingest`, `match`, `features`, `predict`, `postprocess`, `publish`) behind `stoptimes.core.contracts.pipeline` |
| `model_loading.py` | Picks an artifact per trip from the registry (reading `artifact.json` only) and loads it |
| `tripupdates.py` | Encodes predictions as GTFS-RT TripUpdates (JSON, or protobuf with the `pb` extra) |
| `sinks.py` | Where the publisher sends the feed: file, HTTP endpoint or MQTT |

## Usage

```python
from stoptimes.serve.estimator import estimate_stop_times

result = estimate_stop_times(
    vehicle_position={"vehicle_id": "v1", "lat": 9.9281, "lon": -84.0907,
                      "speed": 10.5,  # m/s
                      "timestamp": "2026-01-01T12:00:00+00:00"},
    upcoming_stops=[{"stop_id": "s1", "stop_sequence": 5, "lat": 9.9291, "lon": -84.0897}],
    route_id="1",
    trip_id="t1",
)
```

`result["predictions"]` has one entry per stop, with `eta_seconds`, `eta_minutes` and
`eta_formatted`, or an `error` field when that stop could not be predicted. See the
docstrings for the full parameter list. For live features, the standalone publisher and
`stoptimes serve`, see `stoptimes serve --help` and the docs' [selection policy
page](../../docs/concepts/selection-policy.md#two-things-called-serving).

## Tests

```bash
uv run --no-sync python -m pytest packages/serve -q -p no:cacheprovider
```
