# Live features

A model that knows only distance, stops ahead and time of day cannot see that the bus is
already six minutes late. **Live features** can: schedule delay now, last observed delay,
and typical times per segment (the *path prior*).

In the November 2026 MBTA study, the 19-feature `xgb-live` model had an MAE of 95.5 s,
against 118.1 s for MBTA's own TripUpdates, on 14 held-out days. The best model without
live features scored 211.8 s.

## What you need

| Input | Required |
|---|---|
| GTFS zip with stops, trips, stop_times and shapes | yes |
| VehiclePositions with `trip_id`s that match it | yes |
| `trip.start_date` in the positions | no, it is worked out |
| TripUpdates | no, only used to compare in validation |

## 1. Build the frame and train

Record a few weeks first. In the study, 7 days already beat MBTA and gains stopped near 30.

```bash
stoptimes data frame --live --observations ./archive --static ./gtfs.zip --source myagency \
  --train-days 2026-07-01:2026-10-13 --val-days 2026-10-14:2026-10-20 \
  --rows-per-day 30000 --out datasets/live.parquet
stoptimes train run examples/experiments/xgb-live.yaml --dataset-dir datasets
```

The frame command also writes `<out>.assets/` (segment statistics and route list). Keep it
with the parquet file. The artifact records its own time zone and holiday region.

Two settings affect what the model learns:

- `--arrival-radius-m` (default 30): the target arrival is the first position within this
  distance of the stop, the way validation counts it. With `0`, only the interpolated
  crossing counts.
- `--max-ping-age-s` (default 90): predict only if the trip's last position is this fresh.
  The artifact records it, and serving applies the same limit.

## 2. Validate against the agency

```bash
export STOPTIMES_MODEL_REGISTRY_DIR=./registry
stoptimes val replay --source myagency --sources-dir ./agencies \
  --archive ./archive/vehicle_positions --archive-tu ./archive/trip_updates \
  --gtfs ./gtfs.zip --from 2026-10-21T08:00:00Z --to 2026-10-21T12:00:00Z \
  --predictor gtfsrt --predictor stoptimes:xgb-live --out ./scores.parquet
stoptimes val report ./scores.parquet
```

Use days the model did not train on. Replay is slow for live models; start with a few
hours. For a live run, use `val run` with the same predictors.

## How a live prediction is made

![A vehicle position passes through ingest, match, features, predict, postprocess and publish, and leaves as predictions.](../assets/media/diagrams/prediction-light.svg#only-light)
![A vehicle position passes through ingest, match, features, predict, postprocess and publish, and leaves as predictions.](../assets/media/diagrams/prediction-dark.svg#only-dark)

`stoptimes serve` and validation keep a history of recent positions for each vehicle. At
each poll they compute the features and call the model once for all vehicles. A vehicle
whose last position is older than the artifact's limit (30 s if it records none) gets no
prediction.

The service date is `trip.start_date` when valid. Otherwise it is the date whose scheduled
window for that trip is closest, so a 25:30 trip seen at 00:40 belongs to yesterday.

A vehicle first seen mid-trip is predicted from the schedule delay and path prior; its last
observed delay is unknown until it passes a stop. To publish a live model, see
[Serve predictions](serve-predictions.md).
