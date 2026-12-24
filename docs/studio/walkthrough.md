# Walkthrough

One real run in Studio, from archived MBTA positions to a trained live model.

You need archived vehicle positions as parquet (`~/data/mbta/vehicle_positions`), a static
GTFS zip (`~/data/mbta/gtfs.zip`) and the `mbta` agency file from `examples/agencies`.

## 1. Start Studio

```bash
export STOPTIMES_HOME=~/studio-home   # keeps this work together
stoptimes studio api
```

Start the web app as in [Studio](index.md#start-it).

## 2. Register the data

In **Data**, register two datasets for agency `mbta`:

| Name | Kind | Location | Format |
|---|---|---|---|
| `mbta-vp` | `observations` (`vehicle_position`) | `~/data/mbta/vehicle_positions` | `archive_parquet` |
| `mbta-static` | `static` | `~/data/mbta/gtfs.zip` | |

Use full paths.

## 3. Build a live frame

In **Data**, open **Build**, choose the frame form and switch **Live** on. Select the two
datasets, name the frame `mbta-live`, and set:

- train days `2026-07-01:2026-10-13`
- validation days `2026-10-14:2026-10-20`

Follow the job under **Jobs**. In this run it took about 15 minutes on a laptop and made
4,870,385 rows.

!!! note "Check what was skipped"
    Only 37 of the requested training days were kept, because about 2.49 million positions
    belonged to trips missing from the one schedule used. The job result reports them as
    `skipped.unknown_trip_pings`. If the number is large, use a schedule that covers your
    dates.

## 4. Write the experiment

In **Train**, choose **New experiment**, name it `xgb-live` and pick `mbta-live`. Use the
family, features and parameters of `examples/experiments/xgb-live.yaml`: XGBoost, the 19
live features, `learning_rate: 0.06`, `max_depth: 8`, `n_estimators: 4000`,
`early_stopping_rounds: 50`, `objective: reg:absoluteerror`.

Leave the split alone: on a live frame, the frame's own days are the split. Save, then
check the plan.

## 5. Run it

Press **Run**. The training curve appears after the first round; this run took about
6.5 minutes.

A curve that rises from the start means a bad parameter, for example a `learning_rate`
of 6 instead of 0.06. Cancel the job and fix it.

## 6. Read the result

Early stopping picked round 465 of 515. Scores on the 7 validation days:

| Measure | Value |
|---|---|
| MAE | 136.5 s |
| Median error | 79.7 s |
| Within 2 minutes | 64% |
| Bias | -31.9 s |

| Time to arrival | MAE |
|---|---|
| 0 to 2 min | 29 s |
| 2 to 5 min | 49 s |
| 5 to 10 min | 73 s |
| 10 to 20 min | 113 s |
| 20 to 30 min | 171 s |
| Over 30 min | 309 s |

On the same rows the timetable scored 216.4 s and the typical segment times 201.5 s.

!!! warning "How far to trust this"
    The validation days also chose when to stop training, so the score is a little
    optimistic. It was not compared with MBTA's own predictions. To do that,
    [validate the model](../guides/live-features.md#2-validate-against-the-agency).

To use the model, [promote it](models.md#promote).

## With curl

Everything above is also an API call. For example, to start the training run:

```bash
curl -s -X POST http://localhost:8020/api/jobs -H 'Content-Type: application/json' \
  -d '{"kind": "train.run", "config": {"experiment": "xgb-live"}}'
```

The full API is documented at `http://localhost:8020/docs`. In hosted mode, add
`-H "Authorization: Bearer $TOKEN"`.
