# stoptimes

**stoptimes** is a toolkit for arrival-time prediction on GTFS data: record GTFS-Realtime
feeds, train models on them, serve GTFS-RT TripUpdates, and validate any prediction
source against what actually happened.

It is built to work for anyone with GTFS data — a transit agency, a researcher, a hobbyist
with a feed URL. [SIMOVI](case-study/simovi.md) (bUCR and MBTA) is the first user, not the
design target. Agency-agnostic inputs are the goal; bUCR trip inference still contains
agency-specific code. See the [case study](case-study/simovi.md).

## Where to start

- **New here?** [Quickstart](quickstart.md) takes a GTFS zip and a realtime feed to a scored
  prediction using only copy-pasteable commands, end to end.
- **Want the mental model first?** [Concepts](concepts/observations.md) explains the handful
  of ideas (observations, arrivals, the training frame, artifacts, selection, horizons,
  baselines) that everything else is built from.
- **Have a specific job?** The [guides](guides/record-a-feed.md) are organized by what you're
  trying to do: record a feed, diagnose it, train a model, serve predictions, or validate any
  feed. For an end-to-end live check of the bUCR model on a local databus, see
  [Live-test the bUCR model](guides/bucr-live-test.md). To run Studio for a team behind
  a reverse proxy, see [Host Studio](guides/host-studio.md). For the app itself, start at [Studio](studio/index.md).
- **Need exact flags?** The [CLI reference](reference/cli.md) is generated from the `stoptimes`
  command itself, so it can't drift from what `--help` prints.
- **Wiring it into your own system?** [Contracts](contracts-overview.md) explains the frozen interfaces
  (`stoptimes.core.contracts`) that let you plug in a model, a pipeline stage, or a data
  source without forking anything, and links to the full spec.

## The parts

| Part | What it gets you | Package |
|---|---|---|
| Data | Load GTFS static + realtime data in common forms; inspect coverage | `stoptimes-core` |
| Record | Archive a live GTFS-RT feed, compacted, local or S3 | `stoptimes-record` |
| Diagnose | A feed-quality report before you invest in training | `stoptimes-core` |
| Train | Describe an experiment in one file; get a versioned artifact + model card | `stoptimes-train`, `stoptimes-models` |
| Serve | A prediction library, plus a standalone publisher for agencies without one — see [What "serving" means](concepts/selection-policy.md#two-things-called-serving) | `stoptimes-serve` |
| Validate | Score any TripUpdates source against what actually happened | `stoptimes-val` |
| Studio | A web and terminal app over all of the above: data, training, models, validation, jobs | `stoptimes-studio` |

`stoptimes` isn't on PyPI yet (that's Phase 5) — for now, install it from a clone with
[uv](https://docs.astral.sh/uv/): `uv pip install './packages/cli[core,record,train,serve,val]'`.
Install only what you need: `'./packages/cli[serve]'` never pulls training dependencies. See
the [quickstart's install section](quickstart.md#install) for the full recipe. One command
ties it together: `stoptimes {data,record,train,models,serve,val,diagnose,studio}`.

## Status

The toolkit (record, diagnose, build datasets, train, validate, registry) is built, and
Studio has all five planned phases. Serving is parked: the prediction core stays because
training and validation use it, and the standalone publisher is frozen. See
[Project status](STATUS.md) for the details. The [CLI reference](reference/cli.md) is
generated from the commands' own help text.
