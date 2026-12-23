# Validate

The Validate area scores predictors against what actually happened. It has four pages under
`/validate`: **Console** (start a run), **Leaderboard** (run history and run detail),
**Explorer** and **Telemetry**. The pages and the API behind them are the validation
tooling (`packages/val`) mounted unchanged inside Studio. For the method and the CLI, see
the guide [Validate a feed](../guides/validate-a-feed.md).

Roles: a **viewer** can read every page. An **operator** can also start and delete runs and
start replay jobs. See [Access](access.md).

## Two ways to score

| | Live run | Replay job |
|---|---|---|
| Started from | Validate, Console | [Jobs](jobs.md), New job |
| What it scores | A live GTFS-realtime feed, as it arrives | A recorded archive and a schedule |
| Server side | `POST /api/runs` | Job kind `val.replay` (CLI `stoptimes val replay`) |
| Output | A run in the Leaderboard, with a live stream | `scores.parquet` and a summary in the job folder |

A replay job is not a run. The code that lists runs reads only the validation API's own
run store, and nothing in it picks up replay output. Open the replay job's page for its
log and summary, and use `stoptimes val report` on the parquet for the full tables.

## Console

The Console form starts a live run. You choose:

- **Source:** an agency file, from the Agencies list.
- **Predictors:** one or more ids. The form pre-selects the predictors of your latest run
  that still exist, or else `gtfsrt` and `baseline:schedule`.
- **Routes:** optional, comma-separated. Empty means every route.
- **Duration:** such as `30m` or `1h`. The default is `30m`.

Submitting opens the new run's page. The API also accepts a `seed`, which the form does not
offer. A viewer sees the form but cannot submit it.

### The predictors list

`GET /api/predictors` returns, in this order:

1. The built-in predictors, for example `gtfsrt` and `baseline:schedule`.
2. One `stoptimes:<artifact_id>` for each model in the model registry. The registry is
   scanned on every request, so a model you just trained appears without a restart.
3. One `custom:<name>` for each [custom model](../guides/custom-models.md) folder on the
   server. Selecting one shows its author, routes and training days.
4. The `mlflow:` ids of the MLflow server in `STOPTIMES_MLFLOW`, if one is set. This list is
   cached for a minute and left out if the server does not answer in time.

An unknown predictor id or source is refused with HTTP 400.

## Leaderboard and run detail

The Leaderboard lists every run, newest first, with its status, start time and duration.
The old paths `/runs` and `/runs/<id>` redirect here.

A run's page connects to a WebSocket stream while the run is active and shows live counters
and the latest scored results. When the run ends, it loads:

- the winner and the headline MAE with confidence intervals;
- error by horizon bucket and a head-to-head comparison;
- significance tests, grouped by family;
- a warning with the first reason, if a predictor failed;
- the run's provenance, with a fingerprint of each custom model;
- a sample of raw result rows;
- an analytics dashboard (calibration and further breakdowns).

A run that ended with an error still shows the results scored before it stopped, with the
error above them. An operator can delete a run, which cancels it if it is active and removes
its data.

## Explorer

The Explorer slices the results of one completed run. Pick a run, then filter by
predictor, route and horizon range, with a Reset button. It reads the same result rows as
the run page, through `GET /api/runs/{id}/results` (default 1000 rows, at most 100 000).
`/explorer` redirects to `/validate/explorer`.

## Telemetry

Telemetry shows the validation API's health: uptime and the number of active runs, and for
each run its tick count and rate, the age of the last tick, the feed status, and predictor
errors. Below that is an event log of the 100 most recent events. The page polls every five
seconds. `/telemetry` redirects here.

## The standalone validation API

`stoptimes val api` runs the validation API alone. Studio serves the same routes, plus its
own, from `stoptimes studio api`. The differences:

| | `stoptimes val api` | `stoptimes studio api` |
|---|---|---|
| Default port | `8010` (`ETAVAL_API_PORT`) | `8020` (`STUDIO_PORT`) |
| Default bind | `0.0.0.0` (`ETAVAL_API_HOST`) | `127.0.0.1` (`STUDIO_HOST`) |
| Sign-in | None | Tokens, when `STUDIO_TOKENS_FILE` is set |
| Data, jobs, training and models routes | No | Yes |

The web app calls the Studio port by default (`http://localhost:8020`). To point a build at
a standalone validation API, set `NUXT_PUBLIC_API_BASE` to its origin, for example
`http://localhost:8010`, when you build or run the web app. Only the Validate pages work
against it; the Jobs, Data, Train and Models pages need Studio's routes.

!!! warning "The standalone API is open"
    The standalone validation API binds every interface by default and its write routes
    (`POST /api/runs`, `DELETE /api/runs/{id}`) need no sign-in. This is the most serious
    open item in [Status](../STATUS.md). Run it on a trusted network, set
    `ETAVAL_API_HOST=127.0.0.1`, or use Studio in token mode instead.

## API routes

These routes are shared: Studio mounts the validation API's routes and adds its auth layer
in front of them. In token mode, `POST` and `DELETE` need an operator token.

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/api/sources` | viewer | List agencies. |
| GET | `/api/predictors` | viewer | List predictor ids. |
| POST | `/api/runs` | operator | Start a live run. Returns `{run_id}`. |
| GET | `/api/runs` | viewer | List runs. |
| GET | `/api/runs/{run_id}` | viewer | One run's state. |
| DELETE | `/api/runs/{run_id}` | operator | Cancel and delete a run. |
| GET | `/api/runs/{run_id}/metrics` | viewer | Metrics report. `?stats=1` adds confidence intervals, significance and calibration, and needs a finished run (otherwise HTTP 409). |
| GET | `/api/runs/{run_id}/results` | viewer | Raw result rows. Query: `predictor`, `limit`. |
| WS | `/api/runs/{run_id}/stream` | viewer | Live tick events for a run. |
| GET | `/api/telemetry` | viewer | Uptime, active runs, per-run counters. |
| GET | `/api/telemetry/events` | viewer | Recent events. Query: `limit` (1 to 500, default 100). |
| GET | `/api/health` | viewer | Liveness probe. In Studio's token mode it answers 401 without a token. |

A replay job uses Studio's own `POST /api/jobs` with `kind: "val.replay"`. Its config takes
`source`, `archive` (a registered observations dataset), `gtfs` (a registered static
dataset), and optionally `archive_tu`, `start`, `end`, `routes`, `predictors`, `seed` and
`track`. Datasets are named, never given as paths. See [Jobs](jobs.md).

## Known limits

From [Status](../STATUS.md):

- `GET /api/runs/{id}/metrics` recomputes the report on every request; it has no cache.
- The standalone validation API is open by default (see the warning above).
- Shadow comparison of a served model against validation results is not built.
