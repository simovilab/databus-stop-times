# Train

Write experiments, check what a run would do, and run it.

A Studio experiment is the same file `stoptimes train run` takes
([Train a model](../guides/train-a-model.md)), saved as
`$STOPTIMES_HOME/experiments/<name>.yaml`. Viewers can read and check plans; operators can
save, delete and run.

## Write an experiment

| Section | What you set |
|---|---|
| Identity | Name (fixed after the first save; it becomes the artifact ID) and target |
| Data | Agencies and registered frames; optional dates and routes |
| Model | Family and parameters |
| Features | Checklist by group. Empty means all features of a live frame. |
| Split and seed | `time`, `trip` or `kfold` |
| Tags and baselines | Baselines are scored next to the model |

The list marks a file that no longer loads as invalid, with the reason. Saving reports
every problem at once.

## Live frames

A live frame holds a fixed set of features. The builder greys out the others, and the plan
and run refuse an experiment that asks for them.

On a live frame:

- only `xgboost` can be trained;
- `split` is ignored: the frame's train and validation days are used;
- the validation days also stop training early (`n_estimators` is only the cap), and the
  model is scored on them, so the score is slightly optimistic.

## Check the plan, then run

**Check plan** resolves the experiment without reading data. It shows the artifact ID,
whether it already exists, the registry, whether each dataset was found, and whether the run
can start.

**Run** starts a `train.run` [job](jobs.md) with two options:

- **Replace** an existing artifact with the same ID (otherwise the run fails).
- **Track** the run on the MLflow server in `STOPTIMES_TRACKING`. Off means nothing is
  logged.

The server runs a copy of the experiment, so later edits do not change what a job did.
Training from Studio needs a registry that is a folder, not MLflow.

## Training curve

For XGBoost on a live frame, the job page charts training and validation MAE by boosting
round, with the best round, speed and time left. Other runs show no curve. The curve is
saved with the model.

## Known problems

- `random_state` in an experiment on a live frame likely collides with the seed.
- The **Run** button in the dialog looks the same when disabled.
- A feature group's count includes a selected feature that the frame lacks.
