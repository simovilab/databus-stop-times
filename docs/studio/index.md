# Studio

Studio is one API with two front ends, over everything else in the toolkit: data, training,
models, validation and long-running jobs. You use it to do by hand what the `stoptimes`
commands do, with the progress and results in front of you.

## The three parts

| Part | What it is | Start it with |
|---|---|---|
| API | A FastAPI app (`packages/studio`) with REST routes and WebSocket streams. All logic lives here. | `stoptimes studio api` |
| Web app | A Nuxt single-page app in `web/`. | `pnpm dev` in `web/`, or the API serving the built app |
| Terminal UI | A Textual app that calls the same API. | `stoptimes studio tui` |

Both front ends are thin clients of the API, and a job is always a `stoptimes` command that the
server runs for you. Anything you start in Studio can be reproduced by running the same
command by hand. A manifest (`packages/studio/parity.yaml`) lists every feature with its web
page and terminal screen, and a test checks that each has both. Two features are marked as
not yet in the terminal UI: agencies, and uploading a static GTFS zip (the terminal registers
a static feed by path or URL only).

## Local mode and hosted mode

- **Local mode** is the default. The API binds `127.0.0.1`, there is no sign-in, and every
  caller is an operator.
- **Hosted mode** starts when `STUDIO_TOKENS_FILE` is set. Every `/api` request then needs a
  bearer token, and the API may bind a public address.

[Access and settings](access.md) has the details, the roles and every environment variable.

## Start it

From the repository root:

```bash
uv sync --group dev
uv run --no-sync stoptimes studio api
# Studio API on http://127.0.0.1:8020
```

Then, in a second terminal, the web app:

```bash
cd web
pnpm install
pnpm dev
# http://localhost:3000
```

The web app calls `http://localhost:8020` by default, and the API allows the origin
`http://localhost:3000` by default (`STUDIO_CORS_ORIGINS`). To point the dev server at another
API, set `NUXT_PUBLIC_API_BASE`.

### One process

The API can also serve a built copy of the web app, so that one process and one port is all
you run. Build the app with an empty API base, so the browser calls the origin that served
the page, and point `STUDIO_WEB_DIR` at the result:

```bash
cd web
NUXT_PUBLIC_API_BASE= pnpm generate     # static files in .output/public
cd ..
STUDIO_WEB_DIR=web/.output/public uv run --no-sync stoptimes studio api
# the app and the API on http://127.0.0.1:8020
```

`/api/*` is never shadowed by the app, and an unknown path falls back to the app shell so
that client routes work on reload. The app must be served at the root of its origin; there is
no base-path setting. [Host Studio](../guides/host-studio.md) does the same thing in a
container behind a reverse proxy.

### Terminal UI

```bash
uv run --no-sync stoptimes studio tui [--api-url http://localhost:8020]
```

The address defaults to `$STUDIO_API_URL`, then `http://localhost:8020`. Against a hosted API,
set `STUDIO_TOKEN` to a token before you start it.

## The six sections

The web app and the terminal UI have the same six sections.

| Section | What it is for | Page |
|---|---|---|
| Overview | Tiles for data, training, models and the latest validation result. | This page |
| Data | Datasets, agencies, coverage, diagnosis, building arrivals and frames, the recorder. | [Data](data.md) |
| Train | Saved experiments, the builder, plans and training runs with a live curve. | [Train](train.md) |
| Models | The registry, model cards, pins, promote and rollback. | [Models](models.md) |
| Validate | Live and replay runs, leaderboard, results explorer, telemetry. | [Validate](validate.md) |
| Jobs | Every long-running action, with logs, progress and cancel. | [Jobs](jobs.md) |

The web app also keeps keyboard shortcuts (`g` then a letter jumps to a section, `?` lists
them) and six colour palettes, chosen in the shell and kept in `localStorage`.

## Where to go next

- [Walkthrough](walkthrough.md): a worked example from nothing to a trained model.
- [Access and settings](access.md): tokens, roles, fetch safety and all environment variables.
- [Host Studio](../guides/host-studio.md): run it for a team behind a reverse proxy.
- The design record is [UI_DESIGN.md](../UI_DESIGN.md); it is older than the code, so where the
  two differ, these pages follow the code.
