<img width="250" alt="databus" src="https://github.com/user-attachments/assets/b2ad45ac-83e5-44cf-a93e-898868763530" />

# Stop Times

**stoptimes** is a toolkit for arrival-time prediction on GTFS data: record GTFS-Realtime
feeds, train models on them, serve GTFS-RT TripUpdates, and validate any prediction
source against what actually happened.

> **Status: under construction.** The toolkit and Studio are built; production serving
> and the databus cutover are paused. See [project status](docs/STATUS.md) and the
> historical [implementation plan](docs/PLAN.md). The source migrations are mapped in
> [docs/MIGRATION_MAP.md](docs/MIGRATION_MAP.md).

**Docs:** the [documentation site](docs/index.md) has a full quickstart ("I have a GTFS
zip and a realtime URL"), concept explanations, per-task guides, a generated CLI
reference, and the SIMOVI (bUCR/MBTA) case study. Build it locally with:

```bash
uv run --group docs zensical build --strict
uv run --group docs zensical serve
```

The prediction library supports training and validation; a standalone publisher is also
available but its further development is paused. A separate prediction service is the chosen
direction for databus, subject to the outstanding cutover work. See the
[serving guide](docs/guides/serve-predictions.md) and
[databus integration design](docs/DATABUS_INTEGRATION.md).

The archived migration source and research scratchpad are available in the
[pre-prune snapshot](https://github.com/simovilab/databus-stop-times/tree/06f8421c63e43628e0481fed875158fe4029d85b/legacy).

## Layout

| Package | What it does |
|---|---|
| `packages/core` | GTFS static + realtime readers, domain models, map-matching, features, contracts |
| `packages/models` | Model families and the model registry |
| `packages/train` | Datasets, feature engineering, training, offline evaluation |
| `packages/serve` | Inference and TripUpdates publishing |
| `packages/record` | Archiving live GTFS-RT feeds |
| `packages/val` | Validation (formerly etaval): API, TUI, scoring and statistics |
| `packages/studio` | Studio: one API and terminal UI over data, training, models and validation |
| `packages/cli` | The `stoptimes` command |
| `web/` | The Studio web app (Nuxt 4), including the validation pages |

## Studio

Studio is the web and terminal app over the toolkit: Overview, Data, Train, Models,
Validate and Jobs. Start the API, then the web app (see [web/README.md](web/README.md)):

```bash
uv run --no-sync stoptimes studio api      # http://127.0.0.1:8020
cd web && pnpm install && pnpm dev         # http://localhost:3000
uv run --no-sync stoptimes studio tui      # or the terminal UI
```

Where the project stands: [docs/STATUS.md](docs/STATUS.md).

## Development

```bash
uv sync --group dev          # add --group dl for the LSTM (torch)
uv run stoptimes --help
uv run --no-sync python -m pytest packages/<pkg> -q
```

Python 3.12 is pinned for development (`.python-version`) because the LSTM's torch 2.2
has no newer wheels.

**Checkout under iCloud (`~/Desktop`, `~/Documents`)?** Keep the virtualenv outside it.
iCloud marks files hidden, Python skips hidden `.pth` files, and editable workspace
installs then stop importing at random. One-time setup:

```bash
uv venv --python 3.12 ~/.venvs/databus-stop-times
ln -s ~/.venvs/databus-stop-times .venv
uv sync --group dev
```

## License

MIT
