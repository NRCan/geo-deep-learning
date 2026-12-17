FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal-dev \
    libspatialindex-dev \
    libexpat1-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed

RUN uv python install 3.12

WORKDIR /app

COPY pyproject.toml uv.lock.cu128 ./
RUN cp uv.lock.cu128 uv.lock
RUN uv sync --frozen --extra cu128 --no-install-project

COPY . /app
RUN uv sync --frozen --extra cu128 \
    && uv pip install --python /app/.venv/bin/python -r requirements-orchestrator.txt

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal34t64 \
    libspatialindex-c6 \
    libexpat1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --system --uid 999 --create-home gdl_user

COPY --from=builder --chown=gdl_user:gdl_user /opt/python /opt/python
COPY --from=builder --chown=gdl_user:gdl_user /app /app

ENV PATH="/app/.venv/bin:/opt/python/bin:$PATH"

USER gdl_user
WORKDIR /app
