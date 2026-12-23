# Walkthrough: from nothing to a trained model

This page follows one real run: a live-features XGBoost model for MBTA, built entirely
through Studio. You can do each step in the web app or with `curl`; both are shown. The
dataset and experiment names (`mbta-vp`, `mbta-static`, `mbta-live`, `xgb-live`) are choices;
use others if you like, but keep them consistent.

## What you need

- A directory of archived MBTA vehicle positions as parquet (`~/data/mbta/vehicle_positions`)
  and a static GTFS zip (`~/data/mbta/gtfs.zip`).
- An agency profile `mbta` (the repository ships one in `examples/agencies`).
- The `train` package installed, so training is available.

## 1. Start Studio with its own home

```bash
export STOPTIMES_HOME=~/studio-home
stoptimes studio api            # 127.0.0.1:8020
```

`STOPTIMES_HOME` keeps this run's catalog, frames, experiments, models and jobs together. The
web app (`web/`, `pnpm dev`) talks to the API at `http://localhost:8020`. In local mode there
is no sign-in. In token mode, add `-H "Authorization: Bearer $TOKEN"` to every `curl` below.
See [Access](access.md).

## 2. Register the data

In the web app, open Data and register two datasets for the agency `mbta` (see [Data](data.md)).

| Name | Kind | Location | Format | Observation kind |
|---|---|---|---|---|
| `mbta-vp` | `observations` | `~/data/mbta/vehicle_positions` | `archive_parquet` | `vehicle_position` |
| `mbta-static` | `static` | `~/data/mbta/gtfs.zip` | | |

The same with `curl`. Give absolute paths: whether the server expands `~` in a location is not confirmed;
the shell fills in `$HOME` here.

```bash
API=http://localhost:8020/api

curl -s -X POST $API/datasets -H 'Content-Type: application/json' -d @- <<EOF2
{"name": "mbta-vp", "location": "$HOME/data/mbta/vehicle_positions", "source": "mbta",
 "kind": "observations", "format": "archive_parquet", "observation_kind": "vehicle_position"}
EOF2

curl -s -X POST $API/datasets -H 'Content-Type: application/json' -d @- <<EOF2
{"name": "mbta-static", "location": "$HOME/data/mbta/gtfs.zip", "source": "mbta", "kind": "static"}
EOF2
```

## 3. Build a live frame

A live frame holds the rows the model trains on, computed only from what a live feed and the
static GTFS can provide. Use train days `2026-07-01:2026-10-13` and validation days
`2026-10-14:2026-10-20`.

In the web app, open Data, then Build, use the frame form (Build frame), switch Live on, select `mbta-vp` and
`mbta-static`, set the source `mbta`, name the frame `mbta-live`, and enter the two day ranges.

```bash
curl -s -X POST $API/jobs -H 'Content-Type: application/json' -d '{
  "kind": "data.frame",
  "label": "mbta live frame",
  "config": {
    "observations": "mbta-vp", "static": "mbta-static", "source": "mbta",
    "name": "mbta-live", "live": true,
    "train_days": "2026-07-01:2026-10-13", "val_days": "2026-10-14:2026-10-20"
  }
}'
```

The answer is a job. Follow it on the Jobs page, or poll `GET $API/jobs/<id>` until `state` is
`succeeded` (see [Jobs](jobs.md)). On a laptop this took about 15 minutes. It produced
4,870,385 rows: 4,085,119 for training and 785,266 for validation. The frame is registered as
kind `frame` under the name you gave.

!!! note "Not every training day was kept"
    Only 37 of the requested training days were kept (6 September to 13 October), not the whole
    range from 1 July. About 2.49 million pings belonged to trips that are not in the one static
    feed used, so they could not be placed on a trip. The job result counts them as
    `skipped.unknown_trip_pings`. (That run counted the whole archive; the count now covers only
    pings that could belong to the requested days.) Check this number after a build. If it is large, add the
    static feeds that cover the missing dates, or narrow the days to match your feed.

## 4. Save the experiment

The experiment is the repository's `examples/experiments/xgb-live.yaml`: family `xgboost`,
the 19 live features, and the parameters `learning_rate: 0.06`, `max_depth: 8`,
`n_estimators: 4000`, `early_stopping_rounds: 50`, `objective: reg:absoluteerror`.

In the web app, open Train, choose New experiment, name it `xgb-live`, and pick `mbta-live`
as the dataset. The feature list now shows only the features the live frame holds
(see [Train](train.md#the-feature-check-on-a-live-frame)); select the 19 listed below and
set the parameters. Leave the split alone: the frame's own days are the split. Save.

The 19 features are `distance_to_stop`, `stops_ahead`, `minute_of_day`, `hour`,
`day_of_week`, `is_weekend`, `is_holiday`, `is_peak_hour`, `hour_sin`, `hour_cos`, `dow_sin`,
`dow_cos`, `route_code`, `stop_sequence`, `delay_now`, `sched_rem`, `sched_rem_t`,
`delay_last` and `prior_rem`.

```bash
curl -s -X PUT $API/experiments/xgb-live -H 'Content-Type: application/json' -d '{
  "experiment": {
    "name": "xgb-live",
    "data": {"sources": ["mbta"], "datasets": ["mbta-live"]},
    "target": "time_to_arrival_seconds",
    "model": {"family": "xgboost", "params": {
      "objective": "reg:absoluteerror", "max_depth": 8, "learning_rate": 0.06,
      "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 20.0,
      "reg_lambda": 10.0, "reg_alpha": 0.1, "gamma": 0.0,
      "n_estimators": 4000, "early_stopping_rounds": 50, "n_jobs": 6}},
    "features": ["distance_to_stop", "stops_ahead", "minute_of_day", "hour", "day_of_week",
      "is_weekend", "is_holiday", "is_peak_hour", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
      "route_code", "stop_sequence", "delay_now", "sched_rem", "sched_rem_t", "delay_last",
      "prior_rem"],
    "split": {"kind": "time", "train_fraction": 0.9, "test_fraction": 0.1},
    "seed": 42,
    "outputs": {"tags": ["xgb-live", "servable-plus"]},
    "baselines": []
  }
}'
```

A `422` lists what is wrong. Check the plan before you run:

```bash
curl -s $API/experiments/xgb-live/plan
```

Look for `can_run: true` and `found: true` for `mbta-live`. Here `outputs.registry_dir` is not
set; Studio runs against its own registry (`$STOPTIMES_HOME/models`) either way.

## 5. Run it

In the web app, press Run on the experiment. The page opens the job, and the training curve
starts to fill once the first boosting round arrives.

```bash
curl -s -X POST $API/jobs -H 'Content-Type: application/json' \
  -d '{"kind": "train.run", "config": {"experiment": "xgb-live"}}'
```

The run took about 6.5 minutes. Add `"overwrite": true` to run again under the same name.

!!! note "A wrong learning rate shows at once"
    With a mistyped `learning_rate: 6` the fit diverges: the training loss grows every round,
    the best round is 0, and the MAE reaches thousands of seconds. The curve shows this within
    the first few rounds, so cancel the job from the Jobs page (or `POST $API/jobs/<id>/cancel`)
    and fix the value instead of waiting for the end.

## 6. Read the result

Early stopping chose round 465 of 515 rounds run. The model is on Models, under `xgb-live`.
Scores on the 7 validation days:

| Measure | Value |
|---|---|
| MAE, all horizons | 136.5 s |
| Median error | 79.7 s |
| Predictions within 2 minutes | 64% |
| Bias | -31.9 s |

MAE by time to arrival:

| Time to arrival | MAE |
|---|---|
| 0 to 2 min | 29 s |
| 2 to 5 min | 49 s |
| 5 to 10 min | 73 s |
| 10 to 20 min | 113 s |
| 20 to 30 min | 171 s |
| Over 30 min | 309 s |

On the same rows, the timetable (`sched_rem`) scored 216.4 s and the segment prior
(`prior_rem`) 201.5 s.

!!! warning "How far to trust these numbers"
    The 7 validation days also drove early stopping, so the score is slightly optimistic. The
    model was not compared with the agency's own predictions. Treat the figures as a comparison
    against the timetable and the prior, not as proof of how the model does against the agency.

Fetch the same facts from the API:

```bash
curl -s $API/models/xgb-live          # metrics, scores_by_horizon, card
curl -s $API/models/xgb-live/curve    # the saved training curve
```

To serve the model, promote it to a pin (see [Models](models.md#promote)).
