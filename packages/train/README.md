# stoptimes-train

Training: datasets from GTFS data, feature engineering, experiments, cross-validation and
offline evaluation. Depends on `stoptimes-core`, `stoptimes-models`, `stoptimes-serve` and `stoptimes-record`.

## Modules

| Module | What it does |
|---|---|
| `experiment.py` | `run_experiment`: an `experiment.yaml` end to end (dataset, features, fit, artifact and card); what `stoptimes train run` calls |
| `frame.py`, `live_frame.py` | Training frames: plain, and with the live features built from archived VehiclePositions and GTFS static |
| `live_experiment.py`, `live_cv.py` | Training on a live-feature frame, and leak-free cross-validation of it |
| `curve.py` | The training curve (loss per boosting round), kept with the artifact |
| `datasets/` | Dataset and segment builders, weather and rolling conditions |
| `sources/` | Agency input adapters, including the bUCR inferred-trips pipeline (`navsat_*`, `corridor_legs`, `schedule_match`) |
| `evaluation/` | Leaderboard, statistics, cost, leakage probe, rolling validation |
| `tracking.py` | Logs a finished run to MLflow, best effort |
| `api.py` | The train verbs as Python functions |

## Commands

```bash
uv run --no-sync stoptimes train run <experiment.yaml>     # --dry-run prints the plan
uv run --no-sync stoptimes data frame --live ...           # build a live-feature frame
```

Also `stoptimes train ui`, `legacy-all` and `seed-baseline`; see the
[CLI reference](../../docs/content/6.reference/1.cli.md).

## Tests

```bash
uv run --no-sync python -m pytest packages/train -q -p no:cacheprovider
```
