# Guide: host Studio

Run Studio on a server so a team can use the web UI: one container that serves the API and
the built web app, behind a reverse proxy that terminates TLS. The design is in
[UI_DESIGN.md](../UI_DESIGN.md) (sections 5 and 7a). For what Studio is and how its roles
work, see the [Studio section](../studio/index.md).

## What you run

One process, `stoptimes studio api`, on one port (default `8020`). It serves:

- `/api/*` and the WebSocket streams under it (the validation routes plus jobs, data,
  training and models);
- the static web app (the output of `pnpm generate`), when `STUDIO_WEB_DIR` points at it.
  Files under `_nuxt/` are content-hashed and sent `immutable`; HTML is sent `no-cache`; any
  other path that is not a file falls back to the app shell so client routes work on reload.
  `/api/*` is never shadowed.

The image built from `docker/studio/Dockerfile` sets `STUDIO_WEB_DIR` for you. The web app is
built with an empty `NUXT_PUBLIC_API_BASE`, so the browser calls `/api` on whatever origin
served the page (and opens WebSockets on the same origin). That means Studio must be
published at the root of its own host name, for example `https://studio.example.org/`.
There is no base-path setting: the app has no `app.baseURL`, and the API base is fixed when
the web app is built. Do not mount it under `/studio/`.

## Access: tokens are required

Studio has two modes (UI_DESIGN section 5):

- **Local mode** (no `STUDIO_TOKENS_FILE`): no login, every caller is an operator, and the
  server refuses to bind anything but a loopback address.
- **Token mode** (`STUDIO_TOKENS_FILE` set): every `/api` request needs
  `Authorization: Bearer <token>`. `viewer` tokens may read; `operator` tokens may do
  everything, including starting jobs and promoting models.

The container binds `0.0.0.0`, and `stoptimes studio api` exits at start-up if a non-loopback
host is configured without a tokens file. Do not work around that. An operator can start
processes on the host (record, train, build jobs) and write to the volume, so an open Studio
is remote code execution on your machine in practice. The static web files themselves stay
public; only `/api` is protected. Anything richer than tokens (single sign-on, IP allow
lists) belongs in the reverse proxy.

Create tokens with the CLI, which prints a line and writes nothing:

```bash
stoptimes studio token new --role operator --name alice
# <token> operator alice
```

Append the line to a file, `chmod 600` it (Studio logs a warning if group or others can read
it), and give the path in `STUDIO_TOKENS_FILE`. A file is `token role name` per line; lines
starting with `#` are comments. Tokens are 24 to 128 characters from `[A-Za-z0-9_-]`. The
file is read at start-up, so restart Studio after changing it. In the web app a person pastes
their token into the sign-in screen; it is kept in the tab's `sessionStorage` and sent as a
header, never in a URL. Treat tokens like passwords, and keep the file out of the image and
out of git (mount it, or use a compose/Docker secret). The container user is uid 10001, so the mounted file must be readable by that user; on Linux hosts that may mean `chown 10001 studio_tokens.txt` while keeping mode 600.

## Run it

```bash
docker build -f docker/studio/Dockerfile -t stoptimes-studio .
```

`docker/studio/compose.example.yaml` is a working starting point: one service, a named volume
at `/data`, the tokens file as a secret, and the port published on `127.0.0.1` only so the
reverse proxy is the only public entry. The container runs as a non-root user, exposes
`8020`, and has a health check that calls `GET /api/health`. In token mode that route answers `401` without a token; the check counts that as alive and fails only on a refused connection or a 5xx.

| Variable | Default in the image | Meaning |
|---|---|---|
| `STOPTIMES_HOME` | `/data` | Root of all state (see below). |
| `STUDIO_WEB_DIR` | `/srv/web` | Directory of the built web app. Unset: API only. |
| `STUDIO_HOST` | `0.0.0.0` | Bind address. Needs `STUDIO_TOKENS_FILE` unless loopback. |
| `STUDIO_PORT` | `8020` | Port. |
| `STUDIO_TOKENS_FILE` | unset | Tokens file. Set it. |
| `STUDIO_CORS_ORIGINS` | `http://localhost:3000` | Comma-separated. Only matters when a page on another origin calls the API; same-origin hosting does not need it. |
| `STUDIO_MAX_HEAVY_JOBS` / `STUDIO_MAX_LIGHT_JOBS` | `1` / `2` | Concurrent job limits. |
| `STUDIO_SPOOL_DIR` | unset | If the recorder's spool is mounted, its sizes show in the UI. |
| `STUDIO_MAX_UPLOAD_MB` / `STUDIO_MAX_FETCH_MB` / `STUDIO_ALLOW_PRIVATE_FETCH` | `200` / `200` / unset | Upload and download limits, and whether hosted mode may fetch private addresses. See [Access and settings](../studio/access.md). |

The recorder is not started by Studio. Run `stoptimes record` as its own service (systemd or
another compose service) against the same data directory; Studio shows its status.

The image installs the core, models, record, train (with xgboost), serve, val and studio
parts, including the terminal UI. `stoptimes studio tui` also works from a workstation
pointed at the hosted API.

## Reverse proxy

The proxy must do four things: terminate TLS, forward to `127.0.0.1:8020`, pass WebSocket
upgrades, and not buffer or time out the job streams. Studio uses WebSockets (not
server-sent events) for `GET /api/jobs/{id}/stream` and `GET /api/runs/{id}/stream`. A log
stream for a long training job can be silent for minutes, so idle timeouts matter.

### Caddy

```caddyfile
studio.example.org {
    # WebSocket upgrades are proxied automatically. flush_interval -1 disables buffering.
    reverse_proxy 127.0.0.1:8020 {
        flush_interval -1
    }
}
```

Caddy gets and renews the certificate on its own and sets the forwarding headers. It does
not time out idle WebSocket connections by default.

### nginx

```nginx
map $http_upgrade $connection_upgrade {
    default upgrade;
    ''      close;
}

server {
    listen 443 ssl;
    http2 on;
    server_name studio.example.org;

    ssl_certificate     /etc/letsencrypt/live/studio.example.org/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/studio.example.org/privkey.pem;

    # Static GTFS zips can be uploaded through Studio (up to STUDIO_MAX_UPLOAD_MB, default
    # 200); nginx's default of 1 MB would answer 413. Keep this at least that large.
    client_max_body_size 200m;

    location / {
        proxy_pass http://127.0.0.1:8020;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket job and run streams
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_buffering off;
        proxy_read_timeout 1h;
        proxy_send_timeout 1h;
    }
}

server {
    listen 80;
    server_name studio.example.org;
    return 301 https://$host$request_uri;
}
```

The `Authorization` header and the WebSocket subprotocol that carries the token pass through
unchanged; do not strip them. The web app reconnects a dropped job stream and resumes from
the last byte it received, so a proxy restart does not lose log text. Do not add your own
caching for `/api/*`.

## What the volume contains

Everything Studio writes is under `STOPTIMES_HOME` (`/data` in the image):

- `catalog.json`: the data catalog (registered datasets);
- `studio/jobs/`: one folder per job (config, log, result) and `jobs.sqlite`, the job list;
- `studio/data/`: parquet files written by build jobs;
- `experiments/`: saved experiment YAML files;
- model artifacts and the local registry, when you train or pull models on this host.

Datasets you register by path must be inside the container, so mount them (read-only if you
can) and register the in-container path. Agency source YAMLs and recorded archives are the
same: mount them where you want them and point Studio at them. Credentials for feeds or a
model registry come in as environment variables or mounted files, never baked in.

### Back up

Job rows are in SQLite, so copy a consistent snapshot rather than the live file:

```bash
docker compose exec studio python -c \
  "import sqlite3; s=sqlite3.connect('/data/studio/jobs/jobs.sqlite'); d=sqlite3.connect('/data/jobs.backup.sqlite'); s.backup(d)"
# then archive the volume, for example:
docker run --rm -v studio-data:/data -v "$PWD":/backup alpine \
  tar czf /backup/studio-data-$(date +%F).tgz -C /data .
```

Large recorded archives and trained models are the bulk of the data and are reproducible
only by re-recording or re-training, so include them in whatever backup you already run. Test
a restore into a scratch volume before you rely on it.

## Upgrade

1. Pull the new code and rebuild: `docker build -f docker/studio/Dockerfile -t stoptimes-studio .`
2. Back up the volume (above). Jobs that are running when the container stops are
   interrupted and come back as `lost` (see [Jobs](../studio/jobs.md)); wait for them to
   finish or accept that.
3. Recreate the container with the same volume and environment:
   `docker compose up -d --force-recreate studio`.
4. Check `https://studio.example.org/api/health` and `/api/capabilities`, and reload the page
   (HTML is `no-cache`, so the new app shell loads immediately; hashed assets are replaced
   with new names).

To roll back, put the previous image tag back and recreate. The volume is not versioned by
the image, so restore the backup too if the new version changed a file format.

## Check before exposing it

- `curl -i https://studio.example.org/api/jobs` returns `401` without a token.
- `curl -i https://studio.example.org/` returns the app, and a deep link such as `/jobs/x`
  returns the app shell (200), not a proxy 404.
- A job's live log updates in the browser (the WebSocket got through the proxy).
- Port `8020` is not reachable from outside the host.
