# Live-test the bUCR model

A runbook for one day of testing: run databus locally, start runs for the real bUCR buses,
and score the bUCR live model against arrivals detected from their positions.

Written and checked against the code on 9 November 2026 (databus branch
`feat/ops-dashboard`).

!!! warning "Check these first"
    - **Calendar.** The schedule used here has weekday service until **27 November 2026**.
      On a day without service the model's schedule features are meaningless. Use a current
      feed.
    - **Model.** `stoptimes-bucr@staging` must exist on the MLflow server. On 9 November it
      had not been published.

## What you are testing

The model is XGBoost on 19 [live features](live-features.md), trained on bUCR positions
matched to the timetable (config `examples/experiments/xgb-live-bucr-final.yaml`;
[how the trips were inferred](../research/SESSION_2026-11-09_BUCR_INFERRED_TRIPS.md)).
Cross-validation, pooled MAE:

| Predictor | MAE |
|---|---|
| Model | 52.1 s |
| Timetable | 93.3 s |
| Segment history | 57.9 s |

It is weak beyond 20 minutes (about 240 s).

## 0. Set up

From the StopTimes repo root:

```bash
uv sync --group dev
export STOPTIMES_MLFLOW=<your MLflow server URL>
export STOPTIMES_TRACKING=$STOPTIMES_MLFLOW   # optional: log finished runs
uv run --no-sync stoptimes val sources        # must list bucr
```

Credentials come from `~/.mlflow/credentials` or `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD`. Both `STOPTIMES_` variables are read when a process starts.

To publish the model first:

```bash
uv run --no-sync stoptimes models publish xgb-live-bucr-final \
  --registry ~/stoptimes-registry --to mlflow+$STOPTIMES_MLFLOW --alias staging
```

Check that it resolves:

```bash
uv run --no-sync python -c "
from stoptimes.core.registry import mlflow_registry
for v in mlflow_registry().versions(): print(v.name, v.version, list(v.aliases), v.artifact_id)"
```

## 1. Start databus

In the databus repo, follow its `README.md` (Getting Started):

```bash
cp .env.example .env      # first time only
./scripts/dev.sh
```

- Use `feat/ops-dashboard`: it adds `start_date` to the feed.
- Ports: orchestrator `:8000`, Redis `:6379`, MQTT `:1883`, databus web UI `:3000`.
- The GTFS zip is exported only if `backend/feed/files/gtfs.zip` does not exist. Delete an
  old one after the schedule changes, or `trip_id`s can differ.
- The demo fleet (buses `299-1014`, `299-1015`, `299-604`, `299-921`, `299-922`, `299-987`)
  loads only with `DEBUG` on.

!!! danger "Set the real position URLs"
    Each GPS sensor in the demo fleet has a placeholder `source_http_url`. Set the real one
    in your local Django admin (`http://localhost:8000/admin`), or no positions arrive. The
    URL contains a vendor key: keep it out of git and logs.

databus polls a sensor every 10 s only while it is active and its vehicle has a current
run. Do not send simulated MQTT messages for these six buses.

## 2. Start a run for each departure

```bash
DB=http://localhost:8000
curl -s -X POST $DB/api/create-run/ -H 'Content-Type: application/json' -d '{
  "vehicle_id": "299-922", "operator_id": "<operator>", "route_id": "bUCR",
  "trip_id": "desde_educacion_a_odontologia_sin_milla_entresemana_11:45",
  "direction_id": 0, "shape_id": "desde_educacion_a_odontologia_sin_milla",
  "schedule_relationship": "SCHEDULED"}'
curl -s -X POST $DB/api/runs/<run_id>/update/ -H 'Content-Type: application/json' \
  -d '{"event": "run_confirmed_by_operator", "details": {}}'
curl -s $DB/api/runs/<run_id>/state/
```

The operator must already exist.

**Pick the `trip_id` carefully.** It must be the trip this bus is really running: match the
departure time (the `HH:MM` suffix), origin and variant. A wrong match looks like a bus
running very early or late.

Only runs in progress appear in the feed. A run completes when the bus stops within 20 m of
the last stop, shows No Signal after 60 s without positions, and is cancelled after 600 s.

## 3. Check the feed

```bash
curl -sI http://localhost:8000/feed/schedule/feed.zip | head -1     # expect 200
curl -s http://localhost:8000/feed/realtime/vehicle_positions.json | python3 -m json.tool | head -40
```

For every vehicle, check that:

- `trip.trip_id` is present and listed in `trips.txt`. Otherwise validation drops it.
- the position is under about 30 s old, or the model gives no prediction;
- `start_date` is today;
- `current_status` and `stop_id` advance as the bus moves.

The JSON file returns 500 until the feed is first built, about 15 s after startup.

## 4. Run the validation

```bash
mkdir -p runs
uv run --no-sync stoptimes val run --source bucr \
  --predictor mlflow:stoptimes-bucr@staging \
  --predictor baseline:schedule \
  --predictor baseline:constant_speed \
  --predictor gtfsrt \
  --duration 3h \
  --db runs/bucr-live-$(date +%F).db \
  --out runs/bucr-live-$(date +%F).parquet
```

- The model alias is resolved once, when the run starts.
- `gtfsrt` is what databus publishes today. It predicts at most the next 3 stops, so compare
  it within horizon buckets only.
- There is no segment-history predictor; use the 57.9 s above as the reference. Do not use
  `stoptimes:historical_mean` instead: with `STOPTIMES_AGENCY=bucr` the pin in the agency
  file replaces it with a different model.
- The feed is polled every 5 s and rebuilt every 15 s, so sample counts are about 3 times
  the number of positions. All predictors are affected equally.

### Or use the web app

```bash
# terminal A
ETAVAL_CORS_ORIGINS=http://localhost:3001 uv run --no-sync stoptimes val api
# terminal B (port 3000 belongs to databus)
cd web && pnpm install && NUXT_PUBLIC_API_BASE=http://localhost:8010 pnpm dev --port 3001
```

Open `http://localhost:3001`, choose source `bucr` and the four predictors. The `mlflow:`
IDs can take half a minute to appear. This API has no sign-in and listens on all
interfaces; run it on a trusted network or set `ETAVAL_API_HOST=127.0.0.1`.

## 5. Check the arrivals

Scores use the `shape_distance` detector: a bus has arrived when a position is within
`shape_threshold_m` (25 m for bUCR) of the stop along the route. Two other detectors are
recorded for `--sensitivity`.

Watch the terminal stop Odontología (`bUCR_0_11`). databus may complete the run before the
validator sees a position close enough, so the arrival is missing and its predictions are
not scored:

```bash
sqlite3 runs/bucr-live-$(date +%F).db \
  "select method, count(*) from actual_arrivals where stop_id='bUCR_0_11' group by method;"
```

Expect about one arrival per inbound trip for each method.

Also watch for one stop with large negative errors. Positions are projected onto the route
one at a time, so where the route passes close to itself a later stop can fire early.

## 6. Read the results

```bash
uv run --no-sync stoptimes val report runs/bucr-live-$(date +%F).parquet \
  --sensitivity --db runs/bucr-live-$(date +%F).db
```

Reference values from cross-validation (per-bucket figures come from an earlier validation
split; a live day is noisier):

| Horizon | Model | Timetable |
|---|---|---|
| < 2 min | ~19 s | ~44 s |
| 2-5 min | ~37 s | ~78 s |
| 5-10 min | ~56 s | ~116 s |
| 10-20 min | ~83 s | ~130 s |
| 20+ min | ~200-240 s | ~300 s |

- A pooled MAE within about 10 s of 52 s, with the timetable near 90 s, means the model
  holds up.
- Bias should be near zero. A large constant bias usually means a wrong `trip_id` or date.
- The report's last bucket is `>10m`. To see 20+ minutes, filter the parquet on
  `horizon_s > 1200`.
- One day is about 100 trips or fewer. Check the confidence intervals on the run page.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "needs an MLflow server" | Export `STOPTIMES_MLFLOW` where the run starts; restart the API. |
| No `mlflow:` IDs | Check that the model is published; wait a minute and reload. |
| 401 or 403 from MLflow | Check your credentials file. Do not print it. |
| Every API call fails in the browser | Set `ETAVAL_CORS_ORIGINS` to the web app's address and restart. |
| Feed has no vehicles | No run is in progress; check `/api/runs/<id>/state/`. |
| Run stuck before In Progress | Sensor URL still a placeholder, sensor inactive, or check `docker compose -f compose.dev.yml logs -f realtime-engine`. |
| Model has fewer samples than the timetable | Positions older than 30 s are skipped. |
| Trips missing from the results | `trip_id` not in the schedule zip. |
