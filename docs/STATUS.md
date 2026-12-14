# Project status

Originally written 12 November 2026; branch information checked 13 December 2026. This is a snapshot: where the project stands, what works, what
does not, and what could come next. `PLAN.md` holds the plan itself and `UI_DESIGN.md` the
Studio design; this page says how far each has got.

## Where we are

- **Branches.** Work happens on `develop`. `main` is untouched since the scaffold and
  nothing has been merged into it. `feat/studio` is ahead of `develop` and
  holds Studio. Both branches have remote-tracking branches; at this checkout, `feat/studio`
  and `develop` match their respective remote-tracking refs.
- **The toolkit** (record, diagnose, build datasets, train, validate, registry) is built
  and tested, and has been used on real MBTA and bUCR data.
- **Studio**, the web and terminal app over the toolkit, has all five planned phases done.
- **Serving** is parked by decision (11 November). The prediction core stays, because
  training and validation use it. The standalone GTFS-RT publisher and the databus engine
  branch (`feat/databus-sink`) is paused, not abandoned.

## What has been done

### Toolkit (`packages/`)

| Package | What it does |
|---|---|
| `core` | Contracts, feature registry, live features (trip state, schedule, assets), model registry (filesystem and MLflow), tracking, diagnosis |
| `record` | Records GTFS-Realtime feeds to parquet; compaction |
| `train` | Arrivals, training frames (plain and live), experiments, cross-validation, the bUCR inferred-trips pipeline, live training curve |
| `models` | Model families and artifacts |
| `serve` | Prediction core (live session, estimator, pipeline) and the frozen publisher |
| `val` | Replay validation, metrics, the validation API and its pages |
| `cli` | The `stoptimes` command and the older terminal UI |
| `studio` | Studio API, job runner, terminal UI, token auth |

### Models and results

- **MBTA.** `xgb-live` on the full live frame: validation MAE 93.2 s (global). A route
  222 model scored 73.8 s against 74.6 s for the global model on the same rows.
  `stoptimes-mbta` v1 is published to ml.simovi.org under the `staging` alias.
- **bUCR.** Buses there report positions with no trip ids. The inferred-trips pipeline
  matches 97% of legs to the timetable. Cross-validated MAE is 52.1 s against 93.3 s for
  the timetable. The final model `xgb-live-bucr-final` is frozen in the local registry and
  not yet published to MLflow.
- **MLflow.** ml.simovi.org is the registry. Publishing, loading by alias and run tracking
  all work and have been used against the real server.

### Studio (`feat/studio`)

| Phase | Contents | State |
|---|---|---|
| 1 Foundation | API, job runner with live event stream, shell, Overview, Jobs | Done |
| 2 Models and tokens | Model list and card, promote and rollback, token sign-in | Done |
| 3 Train | Experiment builder, plan check, runs, live loss curve | Done |
| 4 Data | Dataset registry, builders for arrivals and frames, diagnosis, compaction | Done |
| 5 Hosting | Docker image, hosting guide, accessibility pass | Done |

After the five phases, agencies and static GTFS intake were added to the API and the web app
(commits 4b59f4d and 9741d68): create, edit and delete agency files, check a feed URL, and
register a static feed by path, upload or URL.

The documentation site now has a Studio section (`docs/studio/`): a tour, one page per area,
the job kinds, access and settings, and a worked example. The pages are built by the site build;
they have not been viewed in a browser.

The web app is Nuxt 4 with Nuxt UI, served as a static app by the Studio API. It has six
palettes. The terminal UI covers the same actions, and a parity file with a strict test
keeps the two in step.

## What works

Checked by tests and by hand in a browser:

- Registering datasets, building arrivals and live frames, diagnosing a dataset.
- Building an experiment, checking its plan, running it, watching the loss curve grow,
  reloading mid-run, and seeing the curve afterwards on the model page.
- The feature check: a live frame refuses features it does not hold, before the job starts.
- Validation replays, the run pages and their analytics.
- Token mode: API calls without a token are refused; the server will not bind a public
  address without a tokens file.
- The Docker image builds, starts healthy and serves the app.

Test counts at the last full run: Studio 363 passed, train and core job events 336 passed
with 15 skipped. The web typecheck passes.

## What is not verified

- **Training on a real frame through Studio.** The curve and feature check were driven
  with a synthetic frame. The real MBTA route 1 frame (`mbta-r1-live-test`) is built but
  no run on it has finished yet.
- **Typed sign-in in the browser** in token mode.
- **The proxy setups** in the hosting guide (Caddy, nginx), the job stream through a
  proxy, the backup one-liner, and token file ownership on Linux.
- **Accessibility on pages that need data.** The pass ran against an empty server; those
  pages were reviewed in code. A 200% zoom check was not run.
- **The chart in four of the six palettes.**

## Known problems

Bugs and gaps:

- The validation API binds every interface by default and its write routes need no
  sign-in. This is the most serious open item.
- Setting `random_state` in an experiment on a live frame likely collides with the seed.
- Promote, rollback and training from Studio refuse an MLflow registry; they work on the
  filesystem registry only.
- Promote and rollback have no audit log: the server only writes a log line with the caller's name.
- Only XGBoost on a live frame reports a training curve.
- Studio must be served at the root of its origin; there is no base-path support.
- Datasets named `build` or `recorder` cannot be opened in the web app.
- Build forms need a reload to see a dataset registered a moment ago.
- The terminal UI's diagnosis passes no schedule. Recorder status shows no last flush.
- `ruff` reports old errors in `packages/cli` and the core diagnosis files.

Rough edges in the training pages:

- The Run button in the run dialog looks the same disabled as enabled.
- A feature group's count includes a selected feature the frame lacks.
- `/train/new` froze the browser once during development and could not be reproduced.

Performance:

- Building a live frame is slow. The hot spots are known (`live_frame.py`, the live
  feature code, trip state, polyline projection) and untouched.
- `GET /api/runs/{id}/metrics` recomputes each time; it has no cache.

Data:

- On MBTA route 1, 58% of trip ids are missing from the schedule. This is real: one
  November schedule against July to November recordings.
- Two earlier result figures (31 s and 78.9 s) disagree and have not been reconciled.
- The bUCR schedule's calendar ends on 27 November 2026.

## What is left

1. Train on the real route 1 frame through Studio and confirm the result.
2. Test token sign-in by hand.
3. Decide when `feat/studio` merges into `develop`.
4. Fix the validation API's open default.
5. View the new Studio pages in a browser; they have only been built, not looked at.
6. Publish the frozen bUCR model to MLflow.

## What could come next

- **Speed.** Make the live frame build fast enough to use on a whole agency.
- **Training.** Curves for the other model families; cross-validation and sweeps as
  Studio jobs; side-by-side comparison of runs.
- **Registry.** Promote and rollback on MLflow from Studio, with an audit log.
- **Validate.** Shadow comparison of a served model against validation results.
- **Paper work.** The bUCR ablation (structured against unstructured data), the MBTA
  control with trip ids stripped, hyperparameter tuning.
- **Serving.** Resume the databus prediction engine when deployment is back in scope.
- **Hosting.** Base-path support; a smaller image; a tested proxy recipe.
