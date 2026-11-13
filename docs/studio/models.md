# Models

The Models area reads the model registry and changes which model serves which route. The web
app has three pages: `/models` (the registry), `/models/<id>` (one model) and `/models/pins`
(what is live).

## Where models live

Studio opens the registry on every request, as the CLI does:

1. `STOPTIMES_REGISTRY`, if set. A plain path is a directory registry; `mlflow+<tracking uri>`
   is an MLflow registry.
2. Otherwise `$STOPTIMES_MODEL_REGISTRY_DIR` if set.
3. Otherwise `$STOPTIMES_HOME/models`, and if `STOPTIMES_HOME` is also unset,
   `./artifacts/models` in the server's working directory.

Each artifact is a folder named by its id, holding `artifact.json`, the model, `card.md`, and,
for XGBoost on a live frame, `training_curve.json`. Pins live in agency profiles, not in the
registry: `<source>.yaml` in `$STOPTIMES_SOURCES` (default `examples/agencies`), with a history
file next to it. See [Artifacts and scope](../concepts/artifacts-and-scope.md).

## Roles

| Action | Viewer | Operator |
|---|---|---|
| List models, open a model and its curve, list pins | yes | yes |
| Promote, roll back | no | yes |

## The registry list

`/models` lists every readable artifact: id, family, scope, test MAE, creation time and the
pins it serves. You can filter by family, source and a text match on the id, and sort by
creation time or by MAE. The line above the table names the registry, and says when promote
and rollback are unavailable. Artifacts that cannot be read are reported in `skipped` as
`<name>: <why>` and left out of the list.

The server caches a listing for 30 seconds per registry. Refresh asks for a fresh one
(`?refresh=true`), and any promote or rollback clears the cache.

## One model

`/models/<id>` shows:

- the summary: family, scope, source, routes, test MAE, creation time, pins;
- scores by horizon: a chart and a table with the number of test predictions, MAE, and where
  stored, RMSE and median error per horizon band;
- the model card (`card.md`), features, parameters, the data window, provenance and the other
  metrics;
- the training curve, when the artifact has one;
- a Promote button, for operators on a directory registry.

`GET /api/models/{artifact_id}` returns the same facts, plus `location`, which is the
registry's description of where the artifact is. An id that does not match the artifact id
pattern gets `422`; an unknown id gets `404`.

## Pins

A pin decides which model answers for a source: every trip (`global`), one route
(`route:<id>`), one direction of a route (`route:<id>/0` or `route:<id>/1`), or one trip
(`trip:<id>`). The most specific pin wins. `/models/pins` lists each pin with the artifact it
serves, how many times it has been promoted, and a Roll back button when it can be rolled back
(two or more promotions). The API reports `artifact_exists: false` for a pin whose artifact is no longer in the registry.

### Promote

Promote pins a model for a source. In the dialog you choose the source (an agency profile), the
pin, and type the artifact id to confirm.

```bash
curl -X POST localhost:8020/api/models/xgb-live/promote \
  -H 'Content-Type: application/json' \
  -d '{"source": "mbta", "pin": "global", "confirm": "xgb-live"}'
```

`source` must match `^[A-Za-z0-9][A-Za-z0-9._-]*$`. `confirm` must equal the artifact id, or
the server answers `422`. The answer holds `artifact_id`, `pin`, `source`, `profile_path`,
`history_path` and `promotions_for_pin`. The server runs `stoptimes models promote` and edits
the profile file on its own disk.

### Roll back

Rollback returns a pin to the model it served before the last promotion, and removes the
current entry from the history.

```bash
curl -X POST localhost:8020/api/pins/rollback \
  -H 'Content-Type: application/json' \
  -d '{"source": "mbta", "pin": "global", "confirm": "global"}'
```

Here `confirm` must equal the pin. The answer holds `pin`, `source`, `restored_artifact_id`,
the two paths, and `warning` when the CLI printed one.

Promote and rollback run one at a time on the server.

## MLflow registries

Reading works on an MLflow registry: the list, a model, its pins and its card. Four things are
refused, because they edit agency profiles next to a registry directory:

| Action | Answer |
|---|---|
| Promote | `409`: set `STOPTIMES_REGISTRY` to a directory to promote here |
| Rollback | `409`, same reason |
| A `train.run` job | `422`: training from Studio needs a directory registry |
| The plan's `can_run` | `false`, with that reason |

The registry line on `/models` shows the MLflow URI with any `user:password` removed. If the
registry cannot be opened or read, the API answers `502` with the error type only, because the
message can hold credentials. I did not check whether the curve route works on an MLflow
registry.

To publish an artifact to MLflow, use the CLI: `stoptimes models publish` (and see
[MLflow integration](../MLFLOW_INTEGRATION.md)).

## Routes

| Route | Role | Purpose |
|---|---|---|
| `GET /api/models` | any | List. Query: `source`, `route`, `family`, `refresh`. |
| `GET /api/models/{artifact_id}` | any | Detail, scores by horizon, card, location. |
| `GET /api/models/{artifact_id}/curve` | any | The saved training curve, or `{"curve": null}`. |
| `GET /api/pins` | any | Pins. Query: `source`; without it, every agency profile. |
| `POST /api/models/{artifact_id}/promote` | operator | Pin a model. |
| `POST /api/pins/rollback` | operator | Undo the last promotion of a pin. |

## Known problems

- Promote and rollback refuse an MLflow registry; they work on a directory registry only.
- Promote and rollback have no audit log. The server logs one line per call with the caller's
  name, and the CLI writes a promotion history file; whether the log line is kept depends on
  how you run the server.
