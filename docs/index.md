# StopTimes

StopTimes predicts when buses arrive, using GTFS data: it records feeds, trains models, and
checks any prediction source against what really happened.

You need a GTFS zip and a GTFS-Realtime VehiclePositions feed with trip IDs that match it.

New here? [Watch and share](watch.md) has short videos, two infographics and a slide deck.

## How it works

![Bus positions are recorded, arrival times are found where each path meets a stop, a model predicts the next arrivals and it is scored against what happened.](assets/media/diagrams/pipeline-light.svg#only-light)
![Bus positions are recorded, arrival times are found where each path meets a stop, a model predicts the next arrivals and it is scored against what happened.](assets/media/diagrams/pipeline-dark.svg#only-dark)

1. **Record.** Poll the feed and keep every vehicle position.
2. **Derive arrivals.** Match positions to the schedule to find when each bus really reached
   each stop.
3. **Train.** Build a training table (the *frame*) and fit a model. The result is an
   *artifact* with its scores.
4. **Validate.** Score any predictor against the real arrivals: your model, a baseline, or
   the agency's own TripUpdates.

[Studio](studio/index.md) is a web and terminal app over the same steps.

## Start here

| You want to | Go to |
|---|---|
| Try it on your laptop, without a real feed | [Quickstart](quickstart.md) |
| Understand the terms | [From feed to frame](concepts/data.md), [Models and scores](concepts/models.md) |
| Keep a feed | [Record a feed](guides/record-a-feed.md), [Check a feed](guides/diagnose-a-feed.md) |
| Train a model | [Train a model](guides/train-a-model.md), [Live features](guides/live-features.md) |
| Measure accuracy | [Validate a feed](guides/validate-a-feed.md), [Score your own model](guides/custom-models.md) |
| Use a web app | [Studio](studio/index.md) |
| Look up a flag | [CLI reference](reference/cli.md) |
| Plug in your own code | [Contracts](contracts-overview.md) |

## Packages

| Package | What it does |
|---|---|
| `stoptimes-core` | Reads GTFS and GTFS-Realtime, derives arrivals, checks feeds, defines the contracts |
| `stoptimes-record` | Archives a live feed to local disk or S3 |
| `stoptimes-models` | Model families and the model registry |
| `stoptimes-train` | Builds frames, trains and scores models |
| `stoptimes-serve` | Loads a model and makes predictions |
| `stoptimes-val` | Scores predictors against real arrivals |
| `stoptimes-studio` | Studio's API and terminal UI |
| `stoptimes` | The command that ties them together |

## Status

Recording, training, validation and Studio are built. **Serving is parked:** training and
validation use its prediction code, but the standalone publisher and the databus
integration are not being developed. StopTimes is not on PyPI; install it from a clone.
See [Project status](STATUS.md).
