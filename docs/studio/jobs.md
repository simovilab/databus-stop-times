# Jobs

Anything that takes more than a couple of seconds, or changes state on disk, is a job. A job
is one `stoptimes` command that the Studio server builds from a kind and a config and runs as
a subprocess. The Jobs section lists every job, whichever page started it.

## How a job is made

You send a kind and a config (`POST /api/jobs`, operator only). The server validates the
config, builds the command line itself and stores both. A client never sends a command or a
file path: it names registered datasets, saved experiments and agencies. A bad config is
refused with HTTP 422 and a list of field problems before any job exists.

## Kinds

| Kind | What it runs | Weight | Form lives in |
|---|---|---|---|
| `train.run` | `stoptimes train run` on a copy of a saved experiment | heavy | Train: run dialog on the experiment page |
| `data.arrivals` | `stoptimes data arrivals`: derive arrivals from observations | heavy | Data: Build |
| `data.frame` | `stoptimes data frame`, plain or `--live` | heavy | Data: Build |
| `data.diagnose` | `stoptimes diagnose`; the report is stored per dataset | light | Data: dataset page, Diagnosis |
| `record.compact` | `stoptimes record compact` | heavy | Data: Recorder |
| `val.replay` | `stoptimes val replay` over a recorded archive | heavy | Jobs: New job |
| `val.walk_forward` | not available yet | heavy | none |
| `val.figures` | not available yet | light | none |
| `models.publish` | not available yet | light | none |

A kind that is not available is listed by `GET /api/capabilities` with the reason, and
`POST /api/jobs` refuses it. `train.run` and `record.compact` are also unavailable if their
package (`stoptimes.train`, `stoptimes.record`) is not installed on the server.

Each kind has its own config fields, which are the options of the command; the forms in the
web app show them. The API schema types the config as a free object. Two details worth knowing:

- `train.run` takes `experiment` (a saved name), `overwrite` and `track`. It always passes
  `--track` to the command: empty when `track` is off, so a server-wide `STOPTIMES_TRACKING`
  never logs a run you did not ask to log. It is refused when the registry is not a directory,
  and refused before it starts if a live frame lacks a selected feature.
- `data.frame` with `live` set needs `train_days` and must not name `arrivals`. Without `live`,
  `arrivals` is required, and `train_days`, `val_days`, `rows_per_day` and `arrival_radius_m`
  are refused. A new dataset name that is already taken is refused unless `overwrite` is set.

## States

| State | Meaning |
|---|---|
| `queued` | Waiting for a free slot. |
| `running` | The subprocess is alive. |
| `succeeded` | The command exited with 0. |
| `failed` | It exited non-zero, or ended with no exit code. The last 20 log lines are kept as `error`. |
| `cancelled` | You cancelled it. |
| `lost` | The API restarted and the job could not be recovered (see below). |

## Concurrency

Jobs are heavy or light. Heavy jobs (training, building, compaction, replay) default to one at
a time, because they use every core. Light jobs (diagnose) have their own pool of two. Set
`STUDIO_MAX_HEAVY_JOBS` and `STUDIO_MAX_LIGHT_JOBS` to change the limits. A job that finds no
free slot stays `queued` and starts when one opens, oldest first.

## Logs and progress

The command's combined output goes to `output.log` in the job folder. You can read it in
pieces with `GET /api/jobs/{id}/log?offset=<byte>`, or follow it over the WebSocket
`/api/jobs/{id}/stream?offset=<byte>`, which replays from the offset and then follows. The web
app reconnects a dropped stream and resumes from the last byte it saw.

The stream carries four message types: log text, state changes, progress and, for training,
the curve. Progress comes from commands that write JSON lines to the file named in the
environment variable `STOPTIMES_JOB_EVENTS`: a stage with optional `done` and `total`. A
command that writes none still runs; you just see the log. See [Train](train.md) for the
training curve.

## Cancel and restart behaviour

**Cancel.** `POST /api/jobs/{id}/cancel` removes a queued job at once. For a running job it
sends SIGTERM to the process group, and SIGKILL after 10 seconds if it is still alive. Cancelling
a finished job is refused with 409. A job you cancel ends as `cancelled`.

**API restart.** Jobs are started detached, under a small supervisor that records the exit
code. When the API starts it looks at every job that was `queued` or `running`:

- A job that was only queued becomes `lost` (it never started).
- A running job whose process is still alive is re-attached and carries on.
- A running job that finished while the API was down is recorded with its real exit code.
- Any other running job becomes `lost`. A `lost` job is never retried automatically.

Stopping the API therefore does not stop jobs, but stopping the container or machine does: those
jobs come back as `lost`. Job control uses POSIX process groups, so it needs Linux or macOS.

## Where job files live

Each job has a folder, `$STOPTIMES_HOME/studio/jobs/<id>/`, and the job list is a SQLite file,
`jobs.sqlite`, in the folder above. The job folder holds:

| File | Content |
|---|---|
| `config.yaml` | The validated config. |
| `output.log` | Combined output of the command. |
| `events.jsonl` | Progress and curve events, if the command wrote any. |
| `result.json` or the log | The result: the kind's collector reads the files or the JSON the command printed. |
| `experiment.yaml` | `train.run` only: a copy of the saved experiment, so the run can be reproduced after you edit it. |

A result is stored on the job: for example the artifact id and metrics of a training run, or
the row counts of a build. The job list also records who started each job (`started_by`, the
token's name, or `local`).

## Live validation runs are not jobs

Runs started from the Validate console run inside the API process, not as subprocesses, and
stream per-prediction results. They are listed under Validate, not here. A *replay* is a job.
See [Validate](validate.md).
