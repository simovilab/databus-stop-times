# Score your own model

Put any Python model in a folder, and the validator scores it next to the toolkit's models
and the agency's predictions.

!!! warning "Only add models you trust"
    The model's code runs inside the validator, or inside a hosted Studio, with the same
    rights. There is no sandbox. Studio has no upload: someone with server access adds the
    folder.

## 1. Make the folder

```text
$STOPTIMES_HOME/custom-models/
  my-model/
    predictor.py      required
    model.yaml        optional description
    weights.ubj       any other files the model needs
```

The folder name gives the predictor ID, here `custom:my-model` (letters, digits, `.`, `_`
and `-`, up to 64 characters). `STOPTIMES_CUSTOM_MODELS` sets another location. Without it
or `STOPTIMES_HOME`, folders are read from `./artifacts/custom-models`.

## 2. Write `predictor.py`

It must define `build()`, returning an object with `predict`:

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

- `trip_updates` is always `None`: a model never sees the predictions it competes with.
- Open the model's files relative to `__file__`.
- Import your other `.py` files at the top of the file or in `build()`, not in `predict`.
- Packages must already be installed where the validator runs.

## 3. Describe it (optional)

`model.yaml` only informs readers. Nothing in it is checked or enforced.

```yaml
description: Segment medians corrected by XGBoost
author: Ana
routes: ["1", "28"]
training_data:
  first_day: 2026-10-01
  last_day: 2026-12-15
```

## 4. Run it

```bash
stoptimes val run --source mbta --route 1 --duration 30m \
  --predictor custom:my-model --predictor gtfsrt
```

`val replay` and `val walk-forward` take the same ID. In Studio, **Validate** lists every
folder; new ones appear without a restart.

If the model fails to load or predict, the run continues and reports how many predictions
failed and why. Each run stores a SHA-256 of the folder, so you can tell whether two runs
used the same files. The model is loaded once per run and stays in memory.
