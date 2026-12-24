<img width="250" alt="databus" src="https://github.com/user-attachments/assets/b2ad45ac-83e5-44cf-a93e-898868763530" />

# StopTimes

StopTimes predicts when buses arrive, using GTFS data: it records feeds, trains models, and
checks any prediction source against what really happened.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/public/media/diagrams/pipeline-dark.svg">
  <img alt="A realtime feed is recorded, arrivals are derived, a model is trained and validation scores it against the arrivals." src="docs/public/media/diagrams/pipeline-light.svg">
</picture>

Recording, training, validation and Studio (a web and terminal app) are built. **Serving is
parked.** See [project status](docs/content/7.project/1.status.md).

## Install and run

You need [uv](https://docs.astral.sh/uv/). StopTimes is not on PyPI.

```bash
git clone https://github.com/simovilab/databus-stop-times stoptimes && cd stoptimes
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install './packages/cli[core,record,train,serve,val]'
stoptimes --help
```

Then follow the [quickstart](docs/content/1.quickstart.md): a test feed to a scored prediction, with
no network.

Studio, from a development checkout (see [web/README.md](web/README.md)):

```bash
uv sync --group dev
uv run --no-sync stoptimes studio api      # http://127.0.0.1:8020
cd web && pnpm install && pnpm dev         # http://localhost:3000
uv run --no-sync stoptimes studio tui      # or the terminal UI
```

## Documentation

- [Home](docs/content/index.md) and [quickstart](docs/content/1.quickstart.md)
- [From feed to frame](docs/content/3.concepts/1.data.md) and [models and scores](docs/content/3.concepts/2.models.md)
- [Studio](docs/content/5.studio/1.index.md)
- [CLI reference](docs/content/6.reference/1.cli.md) and [contracts](docs/content/6.reference/2.contracts.md)
- [databus integration design](docs/DATABUS_INTEGRATION.md) and [project papers](docs/content/7.project/3.papers.md)

Build the site (see [docs/README.md](docs/README.md)):

```bash
cd docs && pnpm install && pnpm generate && pnpm check
```

## Layout

| Path | What it holds |
|---|---|
| `packages/core` | GTFS readers, arrivals, features, contracts |
| `packages/models` | Model families and registry |
| `packages/train` | Frames, training, evaluation |
| `packages/serve` | Predictions and TripUpdates publishing |
| `packages/record` | Feed archiving |
| `packages/val` | Validation |
| `packages/studio` | Studio API and terminal UI |
| `packages/cli` | The `stoptimes` command |
| `web/` | Studio web app (Nuxt 4) |

## Development

```bash
uv sync --group dev          # add --group dl for the LSTM (torch)
uv run stoptimes --help
uv run --no-sync python -m pytest packages/<pkg> -q
```

Python 3.12 is pinned (`.python-version`) because the LSTM's torch 2.2 has no newer wheels.

**Checkout under iCloud (`~/Desktop`, `~/Documents`)?** Keep the virtualenv outside it.
iCloud hides files, Python skips hidden `.pth` files, and imports fail at random.

```bash
uv venv --python 3.12 ~/.venvs/databus-stop-times
ln -s ~/.venvs/databus-stop-times .venv
uv sync --group dev
```

## License

MIT
