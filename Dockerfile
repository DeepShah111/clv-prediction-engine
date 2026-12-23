# ===========================================================================
# Customer Intelligence Platform — Dockerfile (API)
# ===========================================================================
# Builds the FastAPI service. The image contains only what the API needs:
#   * the libraries in requirements-api.txt (the versions that built the models)
#   * src/ and api/
#   * the three model bundles the API loads
#
# Usage:
#   docker build -t clv-platform .
#   docker run -p 8000:8000 clv-platform
#   docker run -p 8000:8000 -e CLV_API_KEY=change-me clv-platform
#
# Multi-stage build:
#   Stage 1 (builder) — installs the libraries into a virtual environment
#   Stage 2 (runtime) — copies only that environment + the application files
# ===========================================================================

# ---------------------------------------------------------------------------
# Stage 1 — Builder
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements first: this layer is cached until the file changes
COPY requirements-api.txt .
RUN pip install --upgrade pip && pip install -r requirements-api.txt


# ---------------------------------------------------------------------------
# Stage 2 — Runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CLV_BASE_DIR=/app

# Non-root user
RUN groupadd --gid 1001 appgroup && \
    useradd  --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Application code and ONLY the three bundles the API loads
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup api/ ./api/
COPY --chown=appuser:appgroup artifacts/models/clv_champion_bundle.pkl \
                              artifacts/models/segmentation_bundle.pkl \
                              artifacts/models/anomaly_bundle.pkl \
                              ./artifacts/models/

USER appuser

# Build-time smoke test: the build FAILS here if a library is missing or a bundle cannot be loaded
RUN python -c "import joblib; [joblib.load(f'artifacts/models/{n}.pkl') for n in ('clv_champion_bundle', 'segmentation_bundle', 'anomaly_bundle')]; print('all three bundles load OK')"

EXPOSE 8000

# /health answers HTTP 503 when a model failed to load, so this check detects that case.
# Loading the models takes a while, hence the long start period.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# --workers 2 : two Uvicorn processes (each loads its own copy of the models)
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--timeout-keep-alive", "65", \
     "--log-level", "info"]