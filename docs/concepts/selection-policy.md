# Selection policy

When a registry holds several eligible artifacts for a trip — a global model and a
route-specific one, say — something has to decide which one actually serves a given
prediction. `select_artifact(candidates, policy, *, source_id, route_id=, direction_id=,
trip_id=)` is that decision, and it's a pure function over `artifact.json` metadata: no model
file is opened to choose.

## The rule, and why it's in this order

1. **Explicit pins first.** `SelectionPolicy.pins` maps a scope key (`"global"`,
   `"route:22"`, `"route:22/1"`, `"trip:t1"`) to an artifact id. A pin is ignored rather than
   erroring when the artifact is missing, lacks the metric, or its scope doesn't match the trip, so a deleted model
   degrades gracefully to ranking instead of refusing to serve anything.
2. **Then the most specific matching scope** in `scope_order` (`trip → direction → route →
   global` by default).
3. **Within that level, the best `metric`** (default `test_mae_seconds`, lower is better),
   ties broken by `artifact_id` so the choice is deterministic — the same registry state
   always picks the same artifact, which matters for reproducing a serving decision later.

Artifacts lacking the metric are never selected. `None` is a real, valid answer: the caller
decides between skipping the trip and falling back to a baseline.

This replaces two things that existed before the contract: `registry.get_best_model`'s
metric-only ranking (no agency awareness — the reason bUCR needed a hard pin in the first
place) and the route/global if-else chain that used to live in `serve.estimator` directly.
Centralizing it means training reports ("which artifact would be chosen") and serving ask
the identical question through the identical function — a user story from the modeler and
operator perspectives that this design directly answers: "get per-route/per-trip model
choice automatically with a manual pin available."

Full shape: [Contracts §7b](../CONTRACTS.md#7b-selection-which-artifact-serves-a-trip).

## Two things called "serving" {#two-things-called-serving}

The **prediction library** loads models and computes predictions; training and validation
use its prediction core. The **standalone publisher** (`stoptimes serve`) wraps a pipeline in
a polling and publishing loop. Further serving development is paused; see
[Project status](../STATUS.md).

For databus, the chosen direction is a separate prediction service that writes predictions
for databus's existing feed builder. It is a design for a future integration, not a claim
that databus has already switched to this toolkit. The details and outstanding work are in
the [databus integration design](../DATABUS_INTEGRATION.md).
