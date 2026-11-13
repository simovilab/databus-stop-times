# Access and settings

Studio has two modes, set by one variable. This page covers the roles, tokens, the rules for
downloads the server makes, and all the settings.

## Local mode and hosted mode

| | Local mode | Hosted mode |
|---|---|---|
| Turned on by | `STUDIO_TOKENS_FILE` unset | `STUDIO_TOKENS_FILE` set |
| Sign-in | None. Every caller is the operator `local`. | A bearer token on every request. |
| `STUDIO_HOST` | Must be loopback (`127.0.0.1`, `localhost` or `::1`). | Any address. |
| Fetching URLs | Private and loopback addresses allowed. | Public addresses only (see below). |

`stoptimes studio api` exits at start-up if `STUDIO_HOST` is not loopback and no tokens file
is set, and also if the tokens file cannot be used. An operator can start processes on the
host and write files, so an open Studio on a public address would be remote code execution.

## Tokens

Create one with the CLI. It prints a line and writes nothing:

```bash
stoptimes studio token new --role operator --name alice
# <token> operator alice
```

Append the line to the tokens file and set `STUDIO_TOKENS_FILE` to its path. Keep the file out
of git and run `chmod 600` on it; Studio logs a warning if group or others can read it.

The file has one `token role name` per line. Blank lines and lines starting with `#` are
ignored. The name is the rest of the line and can contain spaces.

- A token is 24 to 128 characters from `[A-Za-z0-9_-]`.
- The role is `viewer` or `operator`.
- A duplicate token, a bad line or an empty file stops the server at start-up. The error
  names the line number, never the token.

The file is read once at start-up, so restart the API after changing it. Only a SHA-256 digest
of each token is kept in memory.

Clients send `Authorization: Bearer <token>`. A browser cannot set headers on a WebSocket, so
the web app offers the subprotocols `studio.bearer` and the token; the server accepts with the
marker only. A missing or unknown token is HTTP 401 (WebSocket close code 4401). Tokens never
go in a URL.

The web app asks for the token on a sign-in screen and keeps it in `sessionStorage`, so it is
gone when the tab closes. The terminal UI reads `STUDIO_TOKEN`. `GET /api/me` returns the
caller's name, role and mode.

## Roles

Enforcement is one middleware around the whole app, so a route cannot opt out. The rule is by
HTTP method:

- `GET`, `HEAD` and `OPTIONS` need a valid token (any role).
- Every other method (`POST`, `PUT`, `DELETE`) needs the operator role; a viewer gets 403.

In local mode the caller is an operator. The interactive API docs (`/docs`, `/redoc`,
`/openapi.json`) are guarded like the API. The static web files stay public; only `/api` is
protected.

| Action | Viewer | Operator |
|---|---|---|
| Read datasets, coverage, diagnosis, recorders, experiments, plans, models, cards, pins | Yes | Yes |
| Read jobs, logs and curves; follow a job stream | Yes | Yes |
| Read validation runs, results and telemetry | Yes | Yes |
| Read an agency file | Yes, with `headers` and `auth` values shown as `***` and no YAML text | Yes, in full |
| Register or remove a dataset; upload or fetch a static zip | No | Yes |
| Create, edit or delete an agency; check a feed URL | No | Yes |
| Save or delete an experiment | No | Yes |
| Start or cancel a job | No | Yes |
| Promote a model or roll back a pin | No | Yes |
| Start or delete a validation run | No | Yes |

Checking a feed URL is a `POST`, so a viewer cannot do it even though nothing is stored.
Each job keeps the name of the token that started it in `started_by`.

## Safety rules for downloads

Two features make the server fetch a URL you give it: the agency page's **Check** button and
**static GTFS from a URL**. Both go through one module, which enforces:

- Only `http` and `https`, and no user name or password in the URL.
- A 10 second connect and read timeout, and 300 seconds in total.
- A size cap, `STUDIO_MAX_FETCH_MB` (default 200), counted while streaming.
- No automatic redirects. Each hop (up to 5) is checked like the first request.
- In hosted mode, every address the host name resolves to must be global: no loopback,
  private, link-local or reserved address. The request connects to the address that was
  checked, so a second DNS answer cannot swap it. Set `STUDIO_ALLOW_PRIVATE_FETCH=1` to lift
  this rule. Local mode always allows private addresses, because people run feeds on
  localhost.
- Error messages name the host at most. They never contain the URL, since it can hold a key in
  its query string.

An uploaded static zip is capped by `STUDIO_MAX_UPLOAD_MB` (default 200). A reverse proxy in
front of Studio needs a body limit at least that large (nginx: `client_max_body_size`). The
server checks the archive listing and extracts nothing.

## Where files go

| What | Where |
|---|---|
| Datasets catalog | The catalog under `STOPTIMES_HOME` (`./artifacts/catalog.json` if unset) |
| Agency files | `<name>.yaml` in the first directory of `STOPTIMES_SOURCES`, else `./examples/agencies` |
| Saved experiments | `$STOPTIMES_HOME/experiments/<name>.yaml` |
| Jobs | `$STOPTIMES_HOME/studio/jobs/` |
| Parquet written by build jobs | `$STOPTIMES_HOME/studio/data/<name>.parquet` |
| Latest diagnosis per dataset | `$STOPTIMES_HOME/studio/diagnosis/<name>.json` |
| Uploaded or downloaded static zips | `$STOPTIMES_HOME/studio/uploads/<name>.zip` |

When `STOPTIMES_HOME` is unset, these fall back to `./artifacts` in the directory the API was
started from. Clients name datasets, experiments and agencies; they never send a file path
for the server to read or write, except the location when registering a dataset by path.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `STUDIO_HOST` | `127.0.0.1` | Bind address. A non-loopback value needs `STUDIO_TOKENS_FILE`. |
| `STUDIO_PORT` | `8020` | Port. Must be an integer of at least 1. |
| `STUDIO_TOKENS_FILE` | unset | Tokens file. Set: hosted mode. |
| `STUDIO_CORS_ORIGINS` | `http://localhost:3000` | Comma-separated origins allowed to call the API from a browser. Not needed for same-origin hosting. |
| `STUDIO_MAX_HEAVY_JOBS` | `1` | Heavy jobs that run at once. |
| `STUDIO_MAX_LIGHT_JOBS` | `2` | Light jobs that run at once. |
| `STUDIO_SPOOL_DIR` | unset | The recorder's spool directory; set to show spool sizes. |
| `STUDIO_MAX_UPLOAD_MB` | `200` | Largest static GTFS zip accepted by upload. |
| `STUDIO_MAX_FETCH_MB` | `200` | Largest download the server makes from a URL. |
| `STUDIO_ALLOW_PRIVATE_FETCH` | unset | `1`: hosted mode may fetch private addresses. |
| `STUDIO_WEB_DIR` | unset | A `nuxt generate` output to serve. The API fails to start if it is not a directory. |
| `STUDIO_API_URL` | `http://localhost:8020` | Read by the terminal UI. |
| `STUDIO_TOKEN` | unset | Read by the terminal UI. |
| `STOPTIMES_HOME` | unset | Root of Studio's state (see above). |
| `STOPTIMES_REGISTRY` | the toolkit's default | The model registry: a directory, or an MLflow URI. Training, promote and rollback from Studio need a directory. |
| `STOPTIMES_SOURCES` | `./examples/agencies` | Where agency files are read, and the first entry is where they are written. Entries are separated with the OS path separator. |
| `STOPTIMES_TRACKING` | unset | MLflow tracking server. A training run logs to it only if you ask. |
| `NUXT_PUBLIC_API_BASE` | `http://localhost:8020` | Build time, web app only. Empty means the page's own origin. |

Restart the API after changing any of these.

## Not covered

Single sign-on, IP allow lists and rate limits belong in the reverse proxy. Studio has no user
database. The standalone validation API (`stoptimes val api`) is a separate process with its
own settings; see [Validate](validate.md).
