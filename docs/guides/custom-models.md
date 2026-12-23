# Guide: validate a custom model

The validator can score any Python model next to the toolkit's models and the agency's own
predictions. The model does not need to be a StopTimes artifact: it is one folder on the
machine that runs the validator.

!!! warning "Only add models you trust"
    The model's code runs inside the validator, or inside Studio when Studio is hosted, with
    the same rights. There is no sandbox. Studio has no upload for custom models: someone with
    access to the server puts the folder there.

## The folder

```text
$STOPTIMES_HOME/custom-models/
  my-model/
    predictor.py      required
    model.yaml        optional description
    weights.ubj       anything else the model needs
```

The folder name becomes the predictor id, here `custom:my-model`. Names use letters, digits,
`.`, `_` and `-`, up to 64 characters. Set `STOPTIMES_CUSTOM_MODELS` to keep the folders
somewhere else. Without that or `STOPTIMES_HOME`, they are read from
`./artifacts/custom-models`.

## `predictor.py`

It defines `build()`, which returns an object with `predict`:

```python
from pathlib import Path

from stoptimes.val.predictors.base import StopPrediction

HERE = Path(__file__).resolve().parent


class MyModel:
    accepts_position_history = True  # optional: receive the trip's positions so far

    def attach_static_loader(self, loader):  # optional: called once with the GTFS schedule
        self.loader = loader

    def predict(self, trip, upcoming_stops, latest_position, trip_updates, *, position_history=None):
        now = latest_position.epoch
        return [
            StopPrediction(
                stop_id=stop.stop_id,
                stop_sequence=stop.stop_sequence,
                predicted_arrival_epoch=now + 60.0 * (i + 1),
                made_at_epoch=now,
            )
            for i, stop in enumerate(upcoming_stops)
        ]


def build():
    return MyModel()
```

- `trip_updates` is always `None`. The agency's predictions are the baseline to beat, so a
  custom model never sees them.
- Read the model's own files relative to `__file__`.
- The model can import other `.py` files in its folder. Import them at the top of the file or
  inside `build()`, not inside `predict`: they are importable only while the model loads, so
  that two models can both have a `features.py`.
- Packages must already be installed where the validator runs. The Studio image has the
  toolkit's own dependencies, such as numpy, pandas, scikit-learn and xgboost.

## `model.yaml`

```yaml
description: Segment medians corrected by XGBoost
author: Ana
routes: ["1", "28"]
training_data:
  first_day: 2026-10-01
  last_day: 2026-12-15
```

All of it is optional and only informs people. It is not checked: `routes` does not filter
anything, and a run on days inside the training range is not blocked.

## Run it

In Studio, open **Validate**: every folder is listed as `custom:<name>`. The list is read on
each request, so a new folder needs no restart. From the CLI:

```bash
stoptimes val run --source mbta --route 1 --duration 30m \
  --predictor custom:my-model --predictor gtfsrt
```

`val replay`, `val backtest` and Studio's `val.replay` job accept the same id.

## What a run records

- **Failures.** A model that cannot load, or that fails while predicting, does not stop the
  run. The other predictors are scored as usual, and the run page says how many predictions
  failed and the first reason.
- **Fingerprint.** The run's provenance keeps a SHA-256 of the folder, so you can tell
  whether two runs used the same files.

The model is loaded again for every run, and stays in memory for that run. Leave room for it:
a model with 60 to 80 MB of files can take 200 MB or more.
