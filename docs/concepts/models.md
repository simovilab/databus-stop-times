# Models and scores

A trained model is an *artifact*; this page says what is in one, which one gets used, and
how accuracy is reported.

## Artifacts

```text
<registry>/<artifact_id>/
  artifact.json   family, features, data window, provenance, scope, scores
  model.<ext>     the fitted model
  card.md         a readable summary
```

One `experiment.yaml` produces exactly one artifact, so you can always tell what made it.
`artifact.json` records the data window, library versions and git state.

## Scope and selection

An artifact's **scope** says what it may predict: `global`, `route`, `direction` or `trip`,
optionally for one agency only.

When several artifacts fit a trip, StopTimes picks one in this order:

1. A **pin**: your manual choice for `global`, `route:<id>`, `route:<id>/<direction>` or
   `trip:<id>`. A pin that cannot be used for the trip is ignored.
2. Otherwise the most specific scope: trip, then direction, route, global.
3. Within that scope, the lowest `test_mae_seconds`. Ties go to the artifact ID, so the
   choice is repeatable.

If nothing qualifies, no artifact is chosen. To set pins, see
[Promote and roll back](../guides/train-a-model.md#registry-lifecycle).

## Baselines

A model that cannot beat the timetable is not worth using. So by default every experiment
also scores two baselines on the same data:

- `schedule`: the published timetable, unchanged.
- `constant_speed`: distance to the stop divided by one typical speed, taken from the
  training data.

Set `baselines: []` to turn them off.

## Horizons

The **horizon** is the time from the prediction to the real arrival. Predicting 30 seconds ahead
is much easier than 20 minutes ahead, so one average error hides where a model fails.
StopTimes reports error by horizon:

| Report | Horizon buckets |
|---|---|
| Model card (`models card`) | 0-60 s, 60-180 s, 180-360 s, 360-600 s, over 600 s |
| Validation (`val report`) | under 2 min, 2-5 min, 5-10 min, over 10 min |

**MAE** is the mean absolute error in seconds. **Bias** is the mean signed error.

Full rules: [artifact](../CONTRACTS.md#7-artifact-model-artifacts-on-disk) and
[selection](../CONTRACTS.md#7b-selection-which-artifact-serves-a-trip) contracts.
