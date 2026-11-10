# syntax=docker/dockerfile:1.7
# stoptimes prediction engine for databus (DATABUS_INTEGRATION.md §3, "O3").
#
# Own Python, no databus dependencies. Dependencies come from the workspace uv.lock (exported,
# hash-pinned), so the model's library versions match what `train` recorded and the U7 drift
# check passes. Build from the repository root:
#
#   docker build -f packages/serve/Dockerfile -t stoptimes-serve:$(git rev-parse --short HEAD) .
#
# Runs `python -m stoptimes.serve.databus` (configured by REDIS_* / STOPTIMES_MLFLOW /
# STOPTIMES_ENGINE_* env vars; MLflow credentials via MLFLOW_TRACKING_USERNAME/PASSWORD).

ARG PY=3.12

FROM ghcr.io/astral-sh/uv:0.12.5 AS uv

FROM python:${PY}-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY packages ./packages
RUN uv export --frozen --no-dev --no-emit-workspace --package stoptimes-serve --extra xgboost --quiet -o /tmp/serve.txt \
 && uv export --frozen --no-dev --no-emit-workspace --package stoptimes-core --extra mlflow --extra pb --quiet -o /tmp/core.txt \
 && uv venv /opt/venv --python /usr/local/bin/python3 \
 && VIRTUAL_ENV=/opt/venv uv pip install --no-deps -r /tmp/serve.txt -r /tmp/core.txt \
 && VIRTUAL_ENV=/opt/venv uv pip install --no-deps ./packages/core ./packages/models ./packages/serve \
 && /opt/venv/bin/python -c "import stoptimes.serve.databus.engine, xgboost, mlflow"

FROM python:${PY}-slim
# xgboost needs OpenMP at runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 engine \
 && install -d -o engine -g engine /home/engine/.cache  # named volumes inherit this ownership
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    STOPTIMES_ENGINE_CACHE_DIR=/home/engine/.cache/stoptimes/prediction-engine
USER engine
WORKDIR /home/engine
ENTRYPOINT ["python", "-m", "stoptimes.serve.databus"]
