# Contracts

Contracts are the fixed interfaces in `stoptimes.core.contracts`; use them to plug in your
own data, model or serving step without forking.

Packages depend on these definitions, not on each other's internals. The full
specification is [CONTRACTS.md](CONTRACTS.md).

| Contract | Answers |
|---|---|
| [source](CONTRACTS.md#1-source-feed-and-agency-descriptions) | What is this feed and where is it? (the agency file) |
| [data](CONTRACTS.md#2-data-canonical-data-tables) | What columns do observations and arrivals have? |
| [experiment](CONTRACTS.md#3-experiment-experimentyaml) | What describes one trained model? |
| [model](CONTRACTS.md#4-model-the-model-interface) | What must a model implement? |
| [pipeline](CONTRACTS.md#5-pipeline-serving-stages) | What are the serving stages? |
| [prediction](CONTRACTS.md#6-prediction-serving-output) | What does serving output? |
| [artifact](CONTRACTS.md#7-artifact-model-artifacts-on-disk) | How is a model stored? |
| [selection](CONTRACTS.md#7b-selection-which-artifact-serves-a-trip) | Which model serves a trip? |

## Extend the toolkit

| You want | Do this |
|---|---|
| Your own model | Implement the model contract, or load it as `pickle:`, `onnx:`, `callable:` or `http(s)://` ([how](guides/serve-predictions.md#bring-your-own-model)) |
| Only to score your model | Add a [custom model folder](guides/custom-models.md) |
| Your own serving step | Replace a [pipeline stage](guides/serve-predictions.md#change-a-stage) |
| Your own data | Point an experiment at a table with the [right columns](concepts/data.md) |

## How the packages depend on each other

![Every package builds on core; record, models and val sit on it, serve on models, train on serve and record, and Studio on val and models.](assets/media/diagrams/packages-light.svg#only-light)
![Every package builds on core; record, models and val sit on it, serve on models, train on serve and record, and Studio on val and models.](assets/media/diagrams/packages-dark.svg#only-dark)

`core` has no dependency on the others. `models` builds on `core`, `serve` on `models`, and
`train` on `serve` and `record`. `val` needs only `core` (and `serve` to score toolkit
models). `studio` sits on top of `core`, `models` and `val`.
