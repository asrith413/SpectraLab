FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/spectralab
ENV PATH="/opt/spectralab/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY packages/rf_core packages/rf_core
COPY services services
COPY infra/migrations infra/migrations
COPY alembic.ini ./
COPY configs configs
RUN useradd --system --create-home spectra && mkdir -p /data && chown spectra /data
USER spectra
CMD ["uvicorn","services.api.app:app","--host","0.0.0.0","--port","8000"]
