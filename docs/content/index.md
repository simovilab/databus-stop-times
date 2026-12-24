---
title: "StopTimes"
description: "StopTimes predicts when buses arrive, using GTFS data: it records feeds, trains models, and checks any prediction source against what really happened."
---

::landing-hero
---
title: Predict when buses arrive, and check any prediction against what really happened.
links:
  - { label: Quickstart, to: /quickstart }
  - { label: Watch and share, to: /watch }
---
You need a GTFS zip and a GTFS-Realtime VehiclePositions feed with trip IDs that match it.
::

::landing-section
## How it works

::diagram{id="pipeline" alt="Bus positions are recorded, arrival times are found where each path meets a stop, a model predicts the next arrivals and it is scored against what happened."}
::

1. **Record.** Poll the feed and keep every vehicle position.
2. **Derive arrivals.** Match positions to the schedule to find when each bus really reached
   each stop.
3. **Train.** Build a training table (the *frame*) and fit a model. The result is an
   *artifact* with its scores.
4. **Validate.** Score any predictor against the real arrivals: your model, a baseline, or
   the agency's own TripUpdates.

[Studio](/studio) is a web and terminal app over the same steps.
::

::landing-section
## Start here

::entry-cards
---
cards:
  - { title: Quickstart, to: /quickstart, text: "A tiny made-up feed to a validation score." }
  - { title: Studio, to: /studio, text: "A web and terminal app over the same steps." }
  - { title: Validate a feed, to: /guides/validate-a-feed, text: "Score predictors against real arrivals." }
  - { title: Live features, to: /guides/live-features, text: "Let the model see the delay right now." }
---
::

| You also want to | Go to |
|---|---|
| Understand the terms | [From feed to frame](/concepts/data), [Models and scores](/concepts/models) |
| Keep a feed | [Record a feed](/guides/record-a-feed), [Check a feed](/guides/diagnose-a-feed) |
| Train or score your own model | [Train a model](/guides/train-a-model), [Score your own model](/guides/custom-models) |
| Look up a flag or plug in code | [CLI reference](/reference/cli), [Contracts](/reference/contracts) |
::

::landing-section
## StopTimes in 90 seconds

::media-video{id="stoptimes-in-90-seconds" title="StopTimes in 90 seconds"}
::
::

::landing-section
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
See [Project status](/project/status).
::
