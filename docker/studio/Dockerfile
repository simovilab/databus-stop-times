# Studio: the API and the built web app in one image (docs/UI_DESIGN.md §7a, phase 5).
# Build from the repository root:
#   docker build -f docker/studio/Dockerfile -t stoptimes-studio .
# Notes: docs/content/5.studio/9.host-studio.md

# ── 1. web app: nuxt generate -> static files ────────────────────────────────
FROM node:22-slim AS web
ENV CI=true
RUN corepack enable
WORKDIR /web
COPY web/package.json web/pnpm-lock.yaml ./
RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile --ignore-scripts
COPY web/ ./
# Empty base: the app calls /api on the origin that served it (also over wss).
ENV NUXT_PUBLIC_API_BASE=""
RUN pnpm exec nuxt prepare && pnpm generate

# ── 2. python environment from the workspace lockfile ────────────────────────
FROM python:3.12-slim AS py
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY packages/ packages/
# Everything Studio's jobs shell out to (record, train with xgboost, serve, val, models),
# without the dev group and with the terminal UI (textual).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package stoptimes \
      --extra core --extra models --extra record --extra train --extra serve \
      --extra val --extra studio

# ── 3. runtime ───────────────────────────────────────────────────────────────
FROM python:3.12-slim
RUN useradd --system --create-home --uid 10001 studio \
    && mkdir -p /data && chown studio /data
COPY --from=py /opt/venv /opt/venv
COPY --from=web /web/.output/public /srv/web
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STOPTIMES_HOME=/data \
    STUDIO_WEB_DIR=/srv/web \
    STUDIO_HOST=0.0.0.0 \
    STUDIO_PORT=8020
# All state (jobs, datasets, experiments, models) lives here. Mount a volume.
VOLUME /data
USER studio
WORKDIR /data
EXPOSE 8020
# /api/health answers 401 in token mode (every /api route needs a token), which still
# proves the server is up; only a refused connection or a 5xx fails the check.
COPY docker/studio/healthcheck.py /usr/local/bin/studio-healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "/usr/local/bin/studio-healthcheck"]
# Refuses to start without STUDIO_TOKENS_FILE: a non-loopback bind needs tokens.
CMD ["stoptimes", "studio", "api"]
