# Studio

Studio is a web app and a terminal app over the toolkit: you manage data, train and compare
models, and validate predictions, with progress and results on screen.

## Start it

From the repository root:

```bash
uv sync --group dev
uv run --no-sync stoptimes studio api        # http://127.0.0.1:8020
```

Then either the web app, in a second terminal:

```bash
cd web
pnpm install
pnpm dev                                     # http://localhost:3000
```

or the terminal UI:

```bash
uv run --no-sync stoptimes studio tui
```

The terminal UI connects to `$STUDIO_API_URL` or `http://localhost:8020`
(`--api-url` overrides). For a hosted server, set `STUDIO_TOKEN`.

## Sections

| Section | What you do there |
|---|---|
| Overview | See data, training, models and the latest validation at a glance. |
| [Data](data.md) | Register datasets and agencies, check quality, build arrivals and frames. |
| [Train](train.md) | Write experiments, check the plan, run them. |
| [Models](models.md) | Browse artifacts, promote and roll back. |
| [Validate](validate.md) | Start live runs and explore results. |
| [Jobs](jobs.md) | Follow logs and progress; cancel. |

Both apps cover the same features, except that the terminal UI cannot manage agencies or
upload a GTFS zip. In the web app, press `?` for keyboard shortcuts.

## How it works

![The web app and terminal UI call the Studio API, which runs long actions as stoptimes jobs.](../assets/media/diagrams/studio-light.svg#only-light)
![The web app and terminal UI call the Studio API, which runs long actions as stoptimes jobs.](../assets/media/diagrams/studio-dark.svg#only-dark)

The web and terminal apps only talk to the Studio API. Long actions are **jobs**: the server
runs an ordinary `stoptimes` command, so you can reproduce anything by hand.

By default Studio is in **local mode**: it listens only on your machine and needs no
sign-in. With a tokens file it is in **hosted mode**. See
[Access and settings](access.md) and [Host Studio](../guides/host-studio.md).

## One process instead of two

The API can also serve a built copy of the web app:

```bash
cd web && NUXT_PUBLIC_API_BASE= pnpm generate && cd ..
STUDIO_WEB_DIR=web/.output/public uv run --no-sync stoptimes studio api
```

Now `http://127.0.0.1:8020` serves both. The app must be at the root of its address.

A worked example is in the [walkthrough](walkthrough.md).
