# Train

The Train area saves experiments, checks what a run would do, and runs it as a job. An
experiment is the same `experiment.yaml` that `stoptimes train run` takes (see
[Train a model](../guides/train-a-model.md)); Studio stores it as
`$STOPTIMES_HOME/experiments/<name>.yaml`. The web app has four pages: `/train` (the list),
`/train/new` and `/train/<name>` (the builder), and `/train/runs` (training jobs).

## Roles

| Action | Viewer | Operator |
|---|---|---|
| List, open, read the plan | yes | yes |
| Save, delete, run | no | yes |

In local mode (no `STUDIO_TOKENS_FILE`) every caller is an operator. In token mode the server
answers `403` to a viewer who sends a `PUT`, `DELETE` or `POST`. See [Access](access.md).

## The list

`/train` shows every saved experiment, newest first: name, family, target, data, number of
features, split and last change. A file that no longer loads (for example, a feature that was
removed from the registry) stays in the list marked invalid, with the reason. Each row has
buttons to check the plan, run, and delete. If the server cannot run training, the page says
why above the table and disables Run (see [The plan](#the-plan)).

## The builder

The builder edits a copy of the experiment and saves it back whole; keys it does not show are
kept. Its sections:

| Section | What you set |
|---|---|
| Identity | Name and target. The name is the file name and the artifact id, and cannot change after the first save. The target accepts any text; the server suggests known targets. |
| Data | Sources (agency ids), datasets (registered frames, offered as chips), optional from and to dates, optional routes. At least one source or dataset is required. |
| Model | Family and parameters. The families and their parameters, with defaults, come from the model classes themselves (`GET /api/train/options`). |
| Features | A checklist grouped by tag, with `all` and `none` per group. Leaving the list empty trains on all features of a live frame. |
| Split and seed | Split kind (`time`, `trip` or `kfold`), fractions or fold count, seed. |
| Tags and baselines | Tags stored on the model card; baselines scored next to the model. With none selected the model is scored alone. |

The side panel shows the plan and the YAML as saved.

### The feature check on a live frame

When a selected dataset is a live frame (built with `live: true`, see [Data](data.md)), it
holds only some features. The builder then greys out the features the frame lacks and notes
how many the frame holds. If the experiment already names a feature the frame lacks, the
builder lists it and offers to remove it. A group's count (`n of m`) includes such a stray
selected feature, which is a known rough edge.

The server enforces the same rule. Saving is checked against the feature registry only, but
`GET /api/experiments/{name}/plan` and a `train.run` job both refuse features the live frame
lacks, with a `422` on `features`. The server finds the live frame by the presence of
`<frame>.assets/live.json` next to the frame's parquet file. For any other frame nothing is
checked up front.

## Saving

`PUT /api/experiments/{name}` takes `{"experiment": {...}}`, the full experiment as JSON. The
server validates it with the real `Experiment` contract, checks every feature name against the
feature registry, and requires `experiment.name` to equal `{name}`. The name must match
`^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}$`. It writes the file atomically and answers with the
saved document (`name`, `experiment`, `yaml`, `modified_at`). `PUT` replaces an experiment of
the same name.

Problems come back as `422` with a `detail` list. Each item has `loc` (relative to the
experiment, for example `["split", "n_folds"]`), `msg` and `type`. The server reports every
problem it finds, not only the first.

```json
{"detail": [{"loc": ["features", 2], "msg": "unknown feature 'foo'", "type": "value_error"}]}
```

Other answers: `404` when an experiment does not exist, and `409` when a saved file no longer
loads.

## The plan

`GET /api/experiments/{name}/plan` runs `stoptimes train run <file> --dry-run`, which
resolves the experiment without touching data, and adds what a run from Studio would do:

| Field | Meaning |
|---|---|
| `plan` | The CLI's resolved plan: data, features, split, model, outputs. |
| `artifact_id` | The id a run writes (the experiment name, with unsafe characters replaced). |
| `artifact_exists` | True when the registry already holds it. A run then needs `overwrite`. |
| `registry` | The registry in use: `uri`, `kind` (`directory` or `mlflow`), `can_promote`. |
| `can_run` | False when the registry is not a directory, or the train package is not installed. `reason` says which. |
| `datasets` | For each dataset the experiment names, whether it was found, and where (`catalog` or `dataset dir`). Best effort. |

Open a plan from the list with the checklist button, or press Check plan in the builder
(available once the experiment is saved).

## Running

A run is a job of kind `train.run`. In the web app, press Run on the list or in the builder;
the dialog shows the artifact and registry and, if needed, a Replace checkbox. The dialog opens
the job page when you confirm. The Run button looks the same enabled and disabled (a known
rough edge).

`POST /api/jobs`:

```json
{"kind": "train.run", "config": {"experiment": "xgb-live", "overwrite": false, "track": false}}
```

| Field | Default | Meaning |
|---|---|---|
| `experiment` | required | The name of a saved experiment. Never a path. |
| `overwrite` | `false` | Replace an existing artifact with the same id. Without it, the run fails when the artifact exists. |
| `track` | `false` | Log the run to the tracking server in `STOPTIMES_TRACKING`. Refused with `422` if that is not set. Off means off: the server always passes `--track` to the CLI, so the environment variable cannot cause a write you did not ask for. |

Extra keys in `config` are rejected. The server copies the experiment into the job folder and
runs `stoptimes train run <copy> --registry <dir> --json`, so the run stays reproducible if you
edit the experiment afterwards. It refuses to create the job (`422`) when the registry is not a
directory, the experiment does not exist, or a live frame lacks a requested feature. When the
job succeeds, `result` holds `artifact_id`, `family` and `metrics`. Jobs are described in
[Jobs](jobs.md).

## The training curve

On the job page of a `train.run` job, a chart plots the mean absolute error in seconds against
the boosting round, one line for the training rows and one for the validation days. It grows
while the fit runs and the horizontal axis extends to the round cap (`n_estimators`). When the
fit ends, a sentence under the title says whether it stopped early and gives the best
validation error and its round.

The stats strip shows Round (of the cap), Train, Validation and Best (with its round). While
the job runs it also shows Speed (rounds per second) and Left (the most time that remains; it
assumes all rounds run). Speed and Left are measured in your browser from when rounds arrive,
so they appear a couple of seconds after you open the page.

The curve is also saved with the model as `training_curve.json`, and is available as
`GET /api/jobs/{id}/curve` and `GET /api/models/{id}/curve`. Both return `{"curve": null}` when
there is none. The same chart appears on the model page (see [Models](models.md)).

!!! note "Which families report a curve"
    Only XGBoost trained on a live frame does. The curve comes from a callback in the live
    trainer (`live_experiment.py`); no other training path installs it. Other runs show an empty
    chart with a note. This matches `docs/STATUS.md`.

## A live frame replaces the split

On a live frame the experiment's `split` block is ignored. The frame's own train and
validation days, set when you built it, are the split. The validation days drive early
stopping, and `n_estimators` is only the cap. The model is scored on those same validation
days, so the reported score is slightly optimistic (see the [walkthrough](walkthrough.md)).
A live-frame run also trains only the `xgboost` family and refuses any other.

## Matching CLI

```bash
stoptimes train run experiment.yaml --dry-run          # print the resolved plan, touch no data
stoptimes train run experiment.yaml --registry ./registry --overwrite --json
```

`--registry` takes a directory or `mlflow+<tracking uri>`; the CLI accepts MLflow, Studio does
not. `--track <uri>` logs to a tracking server (`''` turns it off); `--dataset-dir` names the
directory that holds named datasets. See `stoptimes train run --help`.

## Routes

| Route | Role | Purpose |
|---|---|---|
| `GET /api/experiments` | any | List saved experiments. |
| `GET /api/experiments/{name}` | any | One experiment and its YAML. |
| `PUT /api/experiments/{name}` | operator | Validate and save. |
| `DELETE /api/experiments/{name}` | operator | Delete the file (`204`). |
| `GET /api/experiments/{name}/plan` | any | The plan and `can_run`. |
| `GET /api/train/options` | any | Targets, families and parameters, baselines, features, split kinds, `can_run`, `tracking`. |
| `GET /api/train/datasets` | any | Registered frames, with the features of live ones. |
| `POST /api/jobs` | operator | Start a `train.run` job. |
| `GET /api/jobs/{id}/curve` | any | The training curve so far, or complete. |

## Known problems

- Setting `random_state` in an experiment on a live frame likely collides with the seed.
- Training from Studio refuses an MLflow registry. Set `STOPTIMES_REGISTRY` to a directory.
- Only XGBoost on a live frame reports a training curve.
- The Run button in the run dialog looks the same disabled as enabled.
- A feature group's count includes a selected feature the frame lacks.
- `/train/new` froze the browser once during development and could not be reproduced.
- Build forms need a reload to see a dataset registered a moment ago, and datasets named
  `build` or `recorder` cannot be opened in the web app.
