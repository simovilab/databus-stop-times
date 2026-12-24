# Jobs

A job is one `stoptimes` command that the Studio server runs for you, for anything slow or
that changes files.

You name datasets, experiments and agencies; the server builds the command. A client never
sends a command line. Invalid settings are refused before a job exists.

## Kinds

| Kind | What it does | Weight | Start it from |
|---|---|---|---|
| `train.run` | Train an experiment | heavy | Train |
| `data.arrivals` | Derive arrivals | heavy | Data → Build |
| `data.frame` | Build a frame | heavy | Data → Build |
| `data.diagnose` | Check a feed | light | A dataset's page |
| `record.compact` | Compact recordings | heavy | Data → Recorder |
| `val.replay` | Replay validation | heavy | Jobs → New job |

`val.walk_forward`, `val.figures` and `models.publish` are not available yet.

One heavy job and two light jobs run at once (`STUDIO_MAX_HEAVY_JOBS`,
`STUDIO_MAX_LIGHT_JOBS`); the rest wait in order.

## States

| State | Meaning |
|---|---|
| `queued` | Waiting for a slot |
| `running` | In progress |
| `succeeded` | Finished |
| `failed` | Ended with an error; the last 20 log lines are kept |
| `cancelled` | You cancelled it |
| `lost` | The server restarted and could not recover it |

**Cancel** stops the whole process group (forced after 10 seconds).

Restarting the API does not stop running jobs; they are picked up again. A job that was
only queued, or whose machine or container stopped, becomes `lost` and is not retried. Jobs
need Linux or macOS.

## Files

Each job has a folder, `$STOPTIMES_HOME/studio/jobs/<id>/`, with its settings
(`config.yaml`), log (`output.log`) and, for training, a copy of the experiment. The job
list records who started each job.

Live validation runs are not jobs; they are under [Validate](validate.md).
