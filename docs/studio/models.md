# Models

Browse the model registry and choose which model serves which route.

## The registry

Studio reads the registry from, in order: `STOPTIMES_REGISTRY`,
`STOPTIMES_MODEL_REGISTRY_DIR`, `$STOPTIMES_HOME/models`, then `./artifacts/models`. A plain
path is a folder registry; `mlflow+<uri>` is an MLflow registry.

The list shows ID, family, scope, test MAE, date and pins, with filters by family, agency
and ID. It is cached for 30 seconds; **Refresh** reloads it. Unreadable artifacts are
listed as skipped, with the reason.

A model's page shows its scores by horizon, model card, features, parameters, data window,
provenance and training curve.

## Pins

A [pin](../concepts/models.md#scope-and-selection) fixes which model answers for an
agency: `global`, `route:<id>`, `route:<id>/<0|1>` or `trip:<id>`. The Pins page lists each
pin, its model, and whether that model still exists. Pins are saved in the agency file, with
a history file next to it.

### Promote

Operators choose the agency and pin, then type the artifact ID to confirm.

### Roll back

Returns a pin to the model before the last promotion. It needs at least two promotions;
type the pin to confirm.

## Limits

- Promote, roll back and training work only with a folder registry. With MLflow you can
  browse, and publish from the CLI with `stoptimes models publish`
  ([MLflow integration](../MLFLOW_INTEGRATION.md)).
- There is no audit log beyond the server's log line and the promotion history file.
