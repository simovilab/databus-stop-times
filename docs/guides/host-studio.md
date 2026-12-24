# Host Studio

Run Studio on a server so a team can use it: one container serves the API and the web app,
behind a reverse proxy that handles TLS.

!!! warning "Tokens are required"
    An operator can start processes on the host and write files. An open Studio on a public
    address is remote code execution. The server refuses to start on a public address
    without a tokens file; do not work around this.

## 1. Create tokens

```bash
stoptimes studio token new --role operator --name alice
# <token> operator alice
```

Append each line to a tokens file and `chmod 600` it. Keep it out of git and out of the
image. The container runs as user 10001, so on Linux you may need
`chown 10001 studio_tokens.txt`. The file is read at start-up; restart after changing it.
Roles are explained in [Access and settings](../studio/access.md).

## 2. Run the container

```bash
docker build -f docker/studio/Dockerfile -t stoptimes-studio .
```

Start from `docker/studio/compose.example.yaml`: one service, a volume at `/data`, the
tokens file as a secret, and port `8020` published on `127.0.0.1` only.

The image sets `STOPTIMES_HOME=/data`, `STUDIO_WEB_DIR=/srv/web` and
`STUDIO_HOST=0.0.0.0`; you set `STUDIO_TOKENS_FILE`. Its health check calls `/api/health`
and treats `401` as healthy. All variables:
[Access and settings](../studio/access.md#environment-variables).

The recorder is not started by Studio. Run `stoptimes record` as its own service on the
same data directory; Studio shows its status.

**Publish Studio at the root of its own host name**, for example
`https://studio.example.org/`. There is no base-path setting, so `/studio/` will not work.

## 3. Add a reverse proxy

It must terminate TLS, forward to `127.0.0.1:8020`, pass WebSocket upgrades, and not buffer
or time out job log streams. A training job can be silent for minutes.

### Caddy

```caddyfile
studio.example.org {
    reverse_proxy 127.0.0.1:8020 {
        flush_interval -1
    }
}
```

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

    client_max_body_size 200m;   # at least STUDIO_MAX_UPLOAD_MB

    location / {
        proxy_pass http://127.0.0.1:8020;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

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

Do not strip the `Authorization` header or the WebSocket subprotocol (it carries the
token), and do not cache `/api/*`.

These proxy setups have not been tested; see [Project status](../STATUS.md).

## 4. Check before exposing it

- `curl -i https://studio.example.org/api/jobs` returns `401`.
- `curl -i https://studio.example.org/` returns the app, and so does a deep link such as
  `/jobs/x`.
- A job's live log updates in the browser.
- Port `8020` is not reachable from outside the host.

## Back up

Everything is under `/data`: the dataset catalog, jobs, built parquet files, experiments
and local models. Register datasets by their path inside the container.

Job records are in SQLite, so snapshot the database before archiving:

```bash
docker compose exec studio python -c \
  "import sqlite3; s=sqlite3.connect('/data/studio/jobs/jobs.sqlite'); d=sqlite3.connect('/data/jobs.backup.sqlite'); s.backup(d)"
docker run --rm -v studio-data:/data -v "$PWD":/backup alpine \
  tar czf /backup/studio-data-$(date +%F).tgz -C /data .
```

Test a restore into a scratch volume before you rely on it.

## Upgrade

1. Pull the new code and rebuild the image.
2. Back up the volume. Wait for running jobs: any still running come back as `lost`.
3. `docker compose up -d --force-recreate studio`
4. Check `/api/health` and reload the page.

To roll back, recreate with the previous image, and restore the backup if file formats
changed.
