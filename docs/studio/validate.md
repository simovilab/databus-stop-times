# Validate

Score predictors against what happened, live or from a recorded archive. The method is in
[Validate a feed](../guides/validate-a-feed.md).

## Two ways to score

| | Live run | Replay job |
|---|---|---|
| Start it from | **Validate → Console** | **Jobs → New job** |
| Scores | A live feed as it arrives | A recorded archive and schedule |
| Results | **Leaderboard**, updating live | `scores.parquet` in the job folder |

A replay job does **not** appear in the Leaderboard. Read its job page, or run
`stoptimes val report` on the parquet file.

## Start a live run

Choose an agency, one or more predictors, routes (empty means all) and a duration (default
`30m`). The predictor list includes the built-ins, every model in your registry, every
[custom model](../guides/custom-models.md), and MLflow models if `STOPTIMES_MLFLOW` is set.

## Read the results

- **Leaderboard:** every run. A run's page shows the winner with confidence intervals,
  error by horizon, head-to-head and significance tests, failures, provenance and sample
  rows. Operators can delete runs.
- **Explorer:** filter one run's results by predictor, route and horizon.
- **Telemetry:** active runs, feed status, predictor errors and recent events.

## The standalone API

`stoptimes val api` serves only validation, on port 8010. The web app can use it for these
pages: build it with `NUXT_PUBLIC_API_BASE=http://localhost:8010`.

!!! warning "The standalone API is open"
    It listens on all interfaces and anyone can start or delete runs. Use it only on a
    trusted network, set `ETAVAL_API_HOST=127.0.0.1`, or use Studio with tokens.
