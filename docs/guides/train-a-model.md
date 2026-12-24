# Train a model

Describe an experiment in one file, run it, and get a scored model you can reproduce.

## 1. Write the experiment

```yaml
name: my-experiment
data:
  datasets: [frame]        # a name registered by `data add` or `data frame --register`
target: arrival_delay_s
model:
  family: xgboost
  params:
    max_depth: 5
features: [distance_to_stop, stops_ahead, hour]
split:
  kind: time               # time, trip or kfold
  train_fraction: 0.7
  test_fraction: 0.3
seed: 42
outputs:
  registry_dir: ./registry
  tags: [my-tag]
```

Built-in families: `historical_mean`, `ewma`, `polyreg_distance`, `polyreg_time`,
`xgboost` (or `xgb`) and `lstm` (needs torch). The repository has ready examples in
`examples/experiments/`.

A parameter can also be a range (`low`, `high`, `step`, `log`) or a list of choices; see the
[experiment contract](../CONTRACTS.md#3-experiment-experimentyaml).

## 2. Run it

```bash
stoptimes train run experiment.yaml --dry-run   # show the plan, read no data
stoptimes train run experiment.yaml
```

`--overwrite` replaces an artifact with the same name. For a form instead of YAML, run
`stoptimes train ui` (terminal) or use [Studio](../studio/train.md).

## 3. Read the result

```bash
stoptimes models list --registry ./registry
stoptimes models card <artifact_id> --registry ./registry
```

The card shows error by [horizon](../concepts/models.md#horizons) next to the
[baselines](../concepts/models.md#baselines). To compare families, run one experiment file
per family on the same dataset.

## Bring your own model

A model trained elsewhere can be loaded as `pickle:PATH`, `onnx:PATH`,
`callable:module:function` or an `http(s)://` URL; see
[Serve predictions](serve-predictions.md#bring-your-own-model). To only *score* one, see
[Score your own model](custom-models.md).

## Promote and roll back {#registry-lifecycle}

A **pin** fixes which artifact an agency uses.

```bash
stoptimes models promote <artifact_id> --as global --source myagency \
  --registry ./registry --sources-dir ./agencies
stoptimes models pins --source myagency --sources-dir ./agencies
stoptimes models rollback --as global --source myagency \
  --registry ./registry --sources-dir ./agencies
```

Promotion writes the pin into the agency file and keeps a history next to it
(`<source>.promotions.json`). Rollback restores the artifact from before the last
promotion; with nothing earlier it refuses.

## When an old model will not load

StopTimes refuses to load an artifact if the library that reads the model (scikit-learn,
XGBoost, ONNX Runtime or torch) has a different version from the one that built it. The
error names both versions. Differences in other libraries only warn, and artifacts with no
recorded versions always load.

Fix it by exporting the model again under the installed versions. If you know the old one
is still good, override for that artifact:

```bash
STOPTIMES_ALLOW_VERSION_DRIFT=<artifact_id> stoptimes serve ...
```

The value can be a comma-separated list of IDs, or `all`. Every override is logged.

`stoptimes models migrate <legacy_dir> <registry_dir>` converts a registry from the old
`gtfs-eta` layout.
