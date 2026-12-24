# Validate a feed

Score any source of arrival predictions against what really happened, without knowing how
it was made.

![Predictions and detected arrivals are compared, and the error in seconds goes into the report.](../assets/media/diagrams/validation-light.svg#only-light)
![Predictions and detected arrivals are compared, and the error in seconds goes into the report.](../assets/media/diagrams/validation-dark.svg#only-dark)

A source of predictions is called a **predictor**:

| Predictor ID | What it scores |
|---|---|
| `gtfsrt` | The TripUpdates feed itself |
| `baseline:schedule` | The timetable |
| `baseline:constant_speed` | Distance left divided by recent speed |
| `stoptimes:<artifact_id>` | A model in your registry |
| `mlflow:<model>@<alias>` | A model on an MLflow server |
| `pipeline:<file.py>` | A serving pipeline |
| `custom:<name>` | [Your own model](custom-models.md) |

For `stoptimes:` IDs, set `STOPTIMES_MODEL_REGISTRY_DIR` to your registry;
`val` has no `--registry` flag.

## Replay recorded days

```bash
STOPTIMES_MODEL_REGISTRY_DIR=./registry stoptimes val replay \
  --source myagency --sources-dir ./agencies \
  --archive ./archive --gtfs ./gtfs.zip \
  --from 2026-09-17 --to 2026-09-18 \
  --predictor baseline:schedule --predictor stoptimes:<artifact_id> \
  --out ./scores.parquet
```

The same archive, window and predictors always give the same scores. Add `--archive-tu`
with recorded TripUpdates to score `gtfsrt`.

## Watch a live feed

```bash
stoptimes val run --source myagency --sources-dir ./agencies --duration 1h \
  --predictor gtfsrt --predictor baseline:schedule
```

## Read the report

```bash
stoptimes val report ./scores.parquet
stoptimes val figures --help     # 300 dpi PNG charts
```

You get MAE, RMSE, bias and count per predictor, MAE by
[horizon](../concepts/models.md#horizons), and head-to-head win rates when there are two or
more. `--sensitivity --db <file>` shows how scores change with other arrival-detection
rules; it needs a run saved with `--db`.

### Compare fairly

A predictor that skips hard cases looks better than it is. The report therefore also gives:

- **Like-for-like MAE:** only the moments that *every* predictor answered. Rankings use it.
- **Coverage:** the share of all answered moments that this predictor answered.

Do not re-sort a results file before reporting on it: the report relies on the row order.

## Other tools

`stoptimes val walk-forward` backtests window by window with confidence intervals.
`stoptimes val tui` is a terminal console and `stoptimes val api` a web API;
[Studio](../studio/validate.md) gives you both in one app.

The [CLI reference](../reference/cli.md#stoptimes-val) does not list the flags of the `val`
commands; run `stoptimes val <command> --help`.
