# Multi-stage Containerfile compatible with Podman & Docker (non-root runtime)
FROM python:3.13-slim AS builder

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim AS runtime

RUN groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --chown=appuser:appgroup src ./src
COPY --chown=appuser:appgroup models ./models
COPY --chown=appuser:appgroup data/processed/run_manifest.json ./data/processed/run_manifest.json
COPY --chown=appuser:appgroup reports/dashboard ./reports/dashboard

USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["uvicorn", "credit_patterns.api:app", "--host", "0.0.0.0", "--port", "8000"]
