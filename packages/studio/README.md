# stoptimes-studio

Stoptimes Studio: one API behind the web app (`web/`) and the terminal UI, over data,
training, models, validation and jobs. Design: [docs/UI_DESIGN.md](../../docs/UI_DESIGN.md);
progress: [project status](../../docs/content/7.project/1.status.md). Nothing may depend on this package. It
composes the others, like `stoptimes` (the CLI).

## Modules

| Module | What it does |
|---|---|
| `app.py`, `api/` | The FastAPI app and its routers: jobs (plus the log stream), data, train, models, meta |
| `jobs/` | The job runner: each job is a `stoptimes` CLI subprocess built by the server from a `kind` and a config, with a SQLite job store |
| `*_service.py`, `coverage.py`, `recorders.py`, `experiments.py`, `profiles.py` | What the routers call: catalog and coverage, training options and plans, the registry, recorder status |
| `auth.py`, `config.py`, `schemas.py` | Local mode or bearer tokens, settings from `STUDIO_*`, request and response models |
| `static.py` | Serves a built web app from `STUDIO_WEB_DIR` |
| `client.py`, `tui/` | The API client and the Textual terminal UI built on it |

## Commands

```bash
uv run --no-sync stoptimes studio api               # API, 127.0.0.1:8020
uv run --no-sync stoptimes studio tui               # terminal UI
uv run --no-sync stoptimes studio openapi > openapi.json   # schema, no server started
uv run --no-sync stoptimes studio token new --role operator --name alice
```

`token new` prints one `token role name` line (role `viewer` or `operator`) to append to
`STUDIO_TOKENS_FILE`; it writes no file.

## Environment

| Variable | Default |
|---|---|
| `STUDIO_HOST` | `127.0.0.1`; a non-loopback host needs `STUDIO_TOKENS_FILE` |
| `STUDIO_PORT` | `8020` |
| `STUDIO_CORS_ORIGINS` | `http://localhost:3000` (comma-separated) |
| `STUDIO_MAX_HEAVY_JOBS`, `STUDIO_MAX_LIGHT_JOBS` | `1`, `2` |
| `STUDIO_TOKENS_FILE` | unset: local mode, no login. Set: every `/api` request needs a bearer token |
| `STUDIO_SPOOL_DIR` | unset; set to show recorder spool sizes |
| `STUDIO_MAX_UPLOAD_MB` | `200`; largest static GTFS zip accepted by upload |
| `STUDIO_MAX_FETCH_MB` | `200`; largest download the server makes from a URL (feed check, static by URL) |
| `STUDIO_ALLOW_PRIVATE_FETCH` | unset; `1` lets hosted mode fetch private and loopback addresses (local mode always may) |
| `STUDIO_WEB_DIR` | unset; set to a `nuxt generate` output to serve the web app from the API |
| `STUDIO_API_URL`, `STUDIO_TOKEN` | Read by the client and TUI: API address (default `http://localhost:8020`) and token |

Jobs are kept under `$STOPTIMES_HOME/studio/jobs`.

## Tests

```bash
uv run --no-sync python -m pytest packages/studio -q -p no:cacheprovider
```
