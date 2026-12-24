# Serve predictions

!!! note "Serving is parked"
    The code works for experiments, but it is not being developed further. Training and
    validation use the same prediction code and are maintained.

There are two parts:

- The **prediction library** (`stoptimes-serve`) loads a model and predicts arrivals.
- The **standalone publisher** (`stoptimes serve`) polls a feed, predicts, and publishes
  GTFS-Realtime TripUpdates.

## Publish a feed

```bash
stoptimes serve \
  --source myagency --sources-dir ./agencies --registry ./registry \
  --model <artifact_id> --static ./gtfs.zip \
  --sink file:./trip_updates.json --format json --once --json
```

| Flag | Meaning |
|---|---|
| `--model` (or `--artifact`) | An artifact ID, or your own model (below). |
| `--static` | GTFS zip or URL used to find the upcoming stops. Default: `gtfs_static_url` from the agency file. |
| `--sink` | `file:PATH`, `http(s)://...` or `mqtt://host/topic`. |
| `--format` | `json` (default) or `pb`. |
| `--once` / `--interval N` | Publish once, or every N seconds. |

If the static feed cannot be read, `serve` warns and carries on: only feeds that already
name a stop (TripUpdates) then produce predictions. A relative path such as `gtfs.zip` is
resolved from the directory you run in.

## Change a stage

Serving has six stages: `ingest`, `match`, `features`, `predict`, `postprocess`,
`publish`. Replace any of them and keep the rest:

```python
# my_pipeline.py
from stoptimes.serve.pipeline import build_default_pipeline

pipeline = build_default_pipeline()

@pipeline.stage("ingest")
def my_ingest(payload, ctx):
    return []  # your Observation objects
```

Then pass `--pipeline ./my_pipeline.py:pipeline` (or `module:attr`). See the
[pipeline contract](../CONTRACTS.md#5-pipeline-serving-stages).

## Bring your own model {#bring-your-own-model}

`--model pickle:PATH`, `onnx:PATH`, `callable:module:function` or `http(s)://URL` loads a
model that StopTimes did not train. It must satisfy the
[model contract](../CONTRACTS.md#4-model-the-model-interface). Load only files you trust.

## databus

databus, SIMOVI's backend, publishes its own feed. The chosen design is a separate
prediction service that feeds it. It is a design, not a deployed service:
[databus integration](../DATABUS_INTEGRATION.md).
