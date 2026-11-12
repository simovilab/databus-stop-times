# Studio: one UI for data, training, models and validation

Status: **approved 2026-11-11; all five phases built** on `feat/studio` (see [STATUS.md](STATUS.md)). Serving is out of scope
(decided 2026-11-11).

## 1. Goal

One web UI and one terminal UI, with the same features, covering everything worth operating
by hand: registering and checking data, watching the recorder, building and running training
experiments, managing models, and validating predictions.

Today the pieces are split:

| Piece | Where | Covers |
|---|---|---|
| Web UI | `web/` (Nuxt) | validation only |
| Terminal UI | `stoptimes val tui` (Textual) | validation only |
| Experiment builder | `stoptimes train ui` (Textual) | writes an `experiment.yaml`, never runs it |
| API | `stoptimes val api` (FastAPI, inside `stoptimes-val`) | validation only |
| Everything else | `stoptimes data / record / train / models` | CLI only |

## 2. Principles

1. **UIs write config; the CLI runs config** (PLAN rule 2). A job is a config file plus a CLI
   command. The UI never calls training or data code in its own process, and anything a UI can
   do can be reproduced by running the same command by hand.
2. **Both UIs are thin clients of one API.** No feature logic lives in the web app or the
   terminal app. Parity is then a property of the API, not of two codebases.
3. **Parity means every action and every number, not every chart.** The terminal UI shows
   tables, sparklines and log panes where the web UI shows charts.
4. **Faithful before better** (PLAN rule 6). The existing validation screens and endpoints
   move over unchanged first. Improvements are separate commits.
5. **The API never takes a filesystem path from a client.** Clients name registered datasets,
   saved experiments and registry artifacts. This keeps a hosted instance from reading or
   writing arbitrary files.

## 3. Architecture

```
 web/ (Nuxt)        stoptimes studio tui (Textual)
      \                 /
       \   HTTP + WS   /
     stoptimes-studio  (FastAPI)
      ├─ mounts the existing val API routes, unchanged
      ├─ read endpoints  → call stoptimes.core.api / registry directly (fast, read-only)
      └─ job runner      → spawns `stoptimes <verb> …` subprocesses
                              └─ $STOPTIMES_HOME/studio/jobs/<id>/
```

### 3.1 New package: `stoptimes-studio`

- Namespace `stoptimes.studio`, in `packages/studio/`. Commands: `stoptimes studio api` and
  `stoptimes studio tui`.
- It depends on `core`, `models`, `record`, `train` and `val`. Like `cli`, it is a top-level
  package that nothing else may depend on.
- PLAN rule 1 was amended for this (2026-11-11): "`cli` and `studio` are composition
  packages; they may depend on everything, and nothing depends on them."
- `stoptimes val api` and `stoptimes val tui` keep working as they do today. They are not
  removed in this plan.

### 3.2 Reads and jobs

Two kinds of request, handled differently:

- **Reads** (list datasets, model card, recorder status, coverage summary) call the existing
  Python functions directly: `stoptimes.core.api` (`list_datasets`, `inspect_dataset`,
  `list_models`, `model_card`, …), `stoptimes.record.status.read`, the registry. Slow reads
  (`inspect`, `diagnose`) are cached by dataset fingerprint or run as jobs.
- **Anything that takes more than a couple of seconds or changes state on disk** is a job.

### 3.3 The job runner

A job is one CLI subprocess.

| Field | Meaning |
|---|---|
| `id` | short unique id |
| `kind` | `train.run`, `data.arrivals`, `data.frame`, `data.diagnose`, `record.compact`, `val.replay`, `val.walk_forward`, `val.figures`, `models.publish` (the last three are not available yet: the API lists them in `/api/capabilities` and refuses to start them) |
| `config` | the YAML or JSON the command runs from, stored with the job |
| `argv` | the exact command line, built by the server from `kind` + `config`, never sent by a client |
| `state` | see below |
| `result` | the command's `--json` output (for example the artifact id and metrics) |

Each job has a directory `$STOPTIMES_HOME/studio/jobs/<id>/` holding `config.yaml`,
`output.log`, `events.jsonl` and `result.json`. Job rows live in one SQLite file next to it.

States:

| State | Meaning |
|---|---|
| `queued` | waiting for a slot |
| `running` | subprocess alive |
| `succeeded` / `failed` | exited 0 / non-zero; the last log lines are kept as the error |
| `cancelled` | stopped on request: SIGTERM, then SIGKILL after 10 s |
| `lost` | the API restarted and the process is gone. Never retried automatically |

Rules:

- **Concurrency:** one heavy job at a time by default (training and frame building use all
  cores), configurable. Light jobs (figures, diagnose) get their own small pool.
- **Survives an API restart:** subprocesses are started detached. On startup the runner
  re-attaches to live process ids and marks the rest `lost`.
- **Logs:** the combined stdout and stderr go to `output.log` and are streamed over a
  WebSocket, with replay from any offset.
- **Progress:** phase 1 shows logs only. Phase 3 adds structured progress: the CLI writes
  JSON lines (`{"stage": "fit", "done": 3, "total": 5}`) to the file named in
  `STOPTIMES_JOB_EVENTS`. Commands that don't write events still work.
- **Live validation runs stay as they are.** They run inside the API process as asyncio tasks
  (`RunManager`) and stream per-prediction results. They are listed alongside jobs in the UI
  but are not converted to subprocess jobs in this plan.

### 3.4 Where things are stored

| Thing | Location | Notes |
|---|---|---|
| Datasets catalog | existing catalog under `$STOPTIMES_HOME` | unchanged |
| Saved experiments | `$STOPTIMES_HOME/experiments/<name>.yaml` | new; the same YAML `stoptimes train run` takes |
| Jobs | `$STOPTIMES_HOME/studio/jobs/` + SQLite | new |
| Models | the registry from `STOPTIMES_REGISTRY` (local dir or MLflow) | unchanged |
| Validation runs | the val data dir (`ETAVAL_DATA_DIR`) | unchanged |

## 4. API

Existing validation routes keep their paths (`/api/runs…`, `/api/sources`, `/api/predictors`,
`/api/telemetry…`, `/api/health`). New routes:

| Area | Route | Role |
|---|---|---|
| Jobs | `GET /api/jobs`, `GET /api/jobs/{id}` | viewer |
| | `POST /api/jobs` (`kind` + `config`), `POST /api/jobs/{id}/cancel` | operator |
| | `GET /api/jobs/{id}/log` (log chunk), `GET /api/jobs/{id}/curve` (training curve) | viewer |
| | `WS /api/jobs/{id}/stream` (logs + progress) | viewer |
| Data | `GET /api/datasets`, `GET /api/datasets/{name}` (coverage, cached) | viewer |
| | `POST /api/datasets` (register a source), `DELETE /api/datasets/{name}` | operator |
| | `PUT /api/datasets/{name}/file?source=` (raw static GTFS zip body), `POST /api/datasets/fetch` (static GTFS by URL) | operator |
| Sources | `GET /api/sources/{name}` (viewer: secrets hidden), `POST /api/sources`, `PUT` and `DELETE /api/sources/{name}` | viewer / operator |
| | `POST /api/sources/check` (fetch a feed URL and report what it is) | operator |
| | `GET /api/data/options` (choices for the build forms) | viewer |
| | `GET /api/datasets/{name}/diagnosis` (latest report) | viewer |
| Record | `GET /api/recorders`, `GET /api/recorders/{name}` (status files) | viewer |
| Train | `GET /api/experiments`, `GET /api/experiments/{name}` | viewer |
| | `PUT /api/experiments/{name}` (validated by the real loader), `DELETE …` | operator |
| | `GET /api/experiments/{name}/plan` (the `--dry-run` plan) | viewer |
| | `GET /api/train/options` (families, features, split kinds, baselines) | viewer |
| | `GET /api/train/datasets` (registered datasets a run can use) | viewer |
| Models | `GET /api/models`, `GET /api/models/{id}` (card), `GET /api/models/{id}/curve` (training curve), `GET /api/pins` | viewer |
| | `POST /api/models/{id}/promote`, `POST /api/pins/rollback` | operator |
| Meta | `GET /api/capabilities` (which packages and extras are installed), `GET /api/me` | viewer |

Starting and stopping the recorder is not in the API. The recorder is a long-running service
managed by the host (systemd or compose); the UI shows its status and can run `compact` as a
job.

## 5. Access control

Today the val API binds to `0.0.0.0` by default and its `POST /api/runs` and
`DELETE /api/runs/{id}` have no authentication. That is acceptable on a laptop and not on a
shared host.

- **Two roles:** `viewer` (all `GET` and WebSocket reads) and `operator` (everything).
- **Local mode (default):** binds to `127.0.0.1`, no login, the caller is an operator.
- **Hosted mode:** bearer tokens from a file (`STUDIO_TOKENS_FILE`, one `token role name` per
  line). The server refuses to start on a non-loopback address without that file.
- Publishing or promoting a model uses the server's own MLflow credential, so those actions
  are operator-only and ask for a typed confirmation of the model name in both UIs.
- No user database, no OAuth. Single sign-on, if wanted, goes in the reverse proxy.
- The job list records who started each job (the token's name).

## 6. Screens

Navigation: **Overview · Data · Train · Models · Validate · Jobs**. The same six sections
exist in both UIs.

| Section | Web | Terminal |
|---|---|---|
| **Overview** | running jobs and live runs, last results, recorder freshness, current pins | same, as panels |
| **Data → Sources** | table of registered datasets; register form; remove with confirmation | table + form |
| **Data → Coverage** | per-dataset coverage (days, trips matched, gaps) as a calendar heatmap + table | table + per-day sparkline |
| **Data → Diagnosis** | the `diagnose` report grouped by severity; "run again" starts a job | same, as a list |
| **Data → Build** | forms for arrivals and training frame; each starts a job | same |
| **Data → Recorder** | per-feed status: last poll, spool size, last flush; "compact" job | same |
| **Train → Experiments** | list of saved experiments; builder form (port of `train ui`); dry-run plan; "run" starts a job | the existing builder, moved onto the API |
| **Train → Runs** | training jobs with live log and progress; result: metrics by horizon vs baselines; link to the MLflow run | table + log pane + metrics table |
| **Models** | registry list; model card (data, features, scores by horizon); pins; promote and rollback | same |
| **Validate** | the current Console, Leaderboard, run page, Explorer and Telemetry, unchanged; replay as a job (walk-forward and figures as jobs are not available yet) | the current four screens + job forms |
| **Jobs** | every job, any kind: state, who, duration, log, cancel | same |

Deliberately not built: experiment comparison (MLflow at ml.simovi.org does it; the UI links
to the run), host monitoring, a general data browser, anything for serving.

## 7. Keeping the two UIs in step

- **One contract.** The API's OpenAPI schema is the source of truth. TypeScript types for
  `web/` are generated from it; the terminal UI uses one shared Python client
  (`stoptimes.studio.client`, grown from today's `val/tui/client.py`).
- **A parity manifest.** `packages/studio/parity.yaml` lists every feature with the API
  operations it uses, its web route and its terminal screen. A test fails if a feature lacks
  either UI, or if an API operation is used by neither.
- **Tests.** API contract tests cover behaviour once for both UIs. Each UI adds smoke tests
  only: Textual pilot tests for the terminal, a build + typecheck + a few Playwright flows for
  the web. CI gains a `web` job.

## 7a. Web stack and performance

The brief for the look: professional and serious, but also fine and beautiful. Subtle, yet
sublime. The existing palettes and data colours are the base; new screens extend them and
add no second visual language.

- **pnpm**, not npm, for `web/`.
- **A static single-page build.** The app is a tool behind an API, with no public pages to
  index, so it is built with `nuxt generate` (`ssr: false`) and served as static files (by
  the studio API in phase 5). No Node server in production.
- **Use what Nuxt gives:** file-based routes with one chunk per page, `Lazy` components for
  every chart and heavy panel, `useAsyncData`/`useFetch` with stable keys so navigation
  reuses data, typed runtime config, auto-imported composables, layouts for the shell.
- **One typed API layer.** Types generated from the API's OpenAPI schema; one `useApi`
  composable; one WebSocket composable with reconnect and offset replay for job logs.
- **Large lists are virtualised** (job logs, result tables). Charts load only when visible.
- **Budgets, checked in CI:** initial JavaScript for the shell under 200 kB gzipped; a page
  navigation paints from cache in under 100 ms; no layout shift when data arrives.
- **Rust only for a measured hotspot.** The job runner is I/O-bound and stays in Python. If
  profiling shows a slow path (for example metrics aggregation over millions of result
  rows), that function moves to a small PyO3 extension, with the Python version kept as the
  tested reference.

## 8. Phases

Each phase ends on `develop` with tests green and both UIs at parity for what it adds.

| # | Phase | Contents | Gate |
|---|---|---|---|
| 1 | Foundation | `stoptimes-studio` package; val routes mounted unchanged; job runner (logs only); Jobs screen in both UIs; local-mode binding; `web/` pointed at studio; CI builds `web/` | every current val screen works through studio; a `val.replay` job runs, streams, cancels and survives an API restart |
| 2 | Models | list, card, pins, promote, rollback; hosted-mode tokens and roles | promote and rollback from both UIs match the CLI's result |
| 3 | Train | saved experiments, builder, plan, run, structured progress, results | `xgb-live-bucr.yaml` built and trained from each UI gives the same artifact metrics as the CLI |
| 4 | Data | sources, coverage, diagnosis, build jobs, recorder status | a new source goes from registered to a trained model without the CLI |
| 5 | Hosting | Docker image (API serving the built web app), reverse-proxy notes, accessibility pass | runs on a host behind tokens |

Rough size: phase 1 is the largest (about a third of the work); 2 is small; 3 and 4 are
medium; 5 is small.

## 9. Decisions (approved 2026-11-11)

1. **Name:** `stoptimes-studio` / `stoptimes studio`.
2. **PLAN rule 1 amended** (§3.1).
3. **Jobs are CLI subprocesses** (§3.3), not in-process calls or a task queue.
4. **Live validation runs stay in-process** for now.
5. **Recorder is status-only** in the UI.
6. **Token-file access control** (§5); anything richer goes in the reverse proxy.
7. **The old commands stay** (`stoptimes val api`, `val tui`, `train ui`) until studio
   reaches parity.
8. **Terminal charts:** sparklines and tables first.

## 10. Risks

- **The job runner is new infrastructure.** Detached processes, re-attachment and
  cancellation are where bugs will be. Phase 1 exists to get this right before any screen
  depends on it.
- **Two results on the validation screens still disagree** (the 31 s sample vs the 78.9 s
  headline). Moving the screens unchanged moves that disagreement too; it should be explained
  before the UI is shown to anyone else.
- **Long jobs on a laptop.** A training job outlives a closed lid only if the machine stays
  awake. The UI states when a job was `lost`; it does not hide it.
