# stoptimes-core

The shared base of the toolkit: GTFS and GTFS-Realtime readers, domain models, contracts,
features, the model registry and diagnosis. Every other package depends on it; it depends on
none of them. Imports are `stoptimes.core.<module>`.

## What is in it

| Module | What it holds |
|---|---|
| `config.py` | Settings from the environment and agency profiles: registry location, timezone, holiday region, pinned models |
| `contracts/` | The shared data shapes: observations, artifacts and their metadata, experiments, models, pipelines, predictions, trip-to-artifact selection, source configs |
| `domain/` | Domain models (`SourceConfig`, `TripInstance`, `Stop`, `VehicleState`, `PredictionSample`, `ActualArrival`, `ValidationResult`) |
| `gtfs/` | GTFS static reader |
| `realtime/` | GTFS-RT JSON feed pollers |
| `readers.py` | Unified readers: GTFS-RT protobuf or JSON, archive parquet, AVL CSV with column mapping |
| `arrivals.py` | Actual stop arrivals derived from vehicle positions |
| `segments.py` | Shared core of the segment ETA dataset builders |
| `features/` | Feature registry and the live features (trip state, schedule, identity, temporal, historical prior) |
| `spatial/` | Haversine, polyline projection and map-matching |
| `registry/` | Model registry behind one interface: filesystem (default) and MLflow backends |
| `catalog/` | The local data catalog (`catalog.json`) and dataset inspection |
| `diagnose/` | Feed-quality checks for static, vehicle-position and trip-update data |
| `api/` | The CLI's verbs as importable functions, for notebooks |
| `tracking.py` | Experiment tracking to an MLflow server (`Tracker`) |
| `jobevents.py` | Structured progress events for Studio jobs |
| `validation.py`, `exceptions.py`, `logging.py` | Input validation, the `ETAError` exception hierarchy, structured logging |

## Environment variables

Read by `config.py`, `registry/`, `catalog/`, `tracking.py` and `jobevents.py`:

| Variable | Effect |
|---|---|
| `STOPTIMES_HOME` | Root for catalog, models and Studio state; unset falls back to `./artifacts` |
| `STOPTIMES_REGISTRY` | Registry to open by default: a directory, or `mlflow+<tracking uri>` |
| `STOPTIMES_MODEL_REGISTRY_DIR` | Filesystem registry directory (`MODEL_REGISTRY_DIR` still works) |
| `STOPTIMES_MLFLOW` | MLflow server that `mlflow:<model>@<alias>` predictor ids refer to |
| `STOPTIMES_CACHE_DIR` | Local cache for artifacts downloaded from MLflow |
| `STOPTIMES_TRACKING` | MLflow tracking URI for experiment tracking (same as the `--track` flag) |
| `STOPTIMES_SOURCES` | Directory of agency profile YAML files |
| `STOPTIMES_AGENCY`, `STOPTIMES_AGENCY_FILE` | Active agency id, or an explicit profile file |
| `STOPTIMES_TIMEZONE`, `STOPTIMES_HOLIDAY_REGION` | Override the profile's timezone and holiday region |
| `STOPTIMES_MODEL_KEY`, `STOPTIMES_MODEL_FALLBACK_KEY` | Override the profile's pinned model |
| `STOPTIMES_JOB_EVENTS` | File a Studio job appends progress events to; set by Studio, not by hand |

The old `ETA_*` names (`ETA_AGENCY`, `ETA_TIMEZONE`, ...) are still read, with a
`DeprecationWarning`. `ETA_DEBUG=1` and `ETA_LOG_JSON=1` control logging.

## Tests

```bash
uv run --no-sync python -m pytest packages/core -q -p no:cacheprovider
```
