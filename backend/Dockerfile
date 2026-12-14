# RetainIQ API and worker image. Build context: repository root.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RETAINIQ_ROOT=/app

# libgomp: OpenMP runtime needed by XGBoost and LightGBM.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependencies first (cached layer): runtime only, no training extras (MLflow, Optuna,
# LightGBM), no DiCE, and CPU-only XGBoost.
COPY backend/constraints.txt backend/requirements-runtime.txt backend/
RUN pip install -c backend/constraints.txt -r backend/requirements-runtime.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY backend ./backend
RUN pip install --no-deps -e .

COPY configs ./configs
COPY reports/*.json ./reports/

RUN useradd --create-home --uid 1000 retainiq
USER retainiq
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "--factory", "app.main:app_factory", "--host", "0.0.0.0", "--port", "8000"]
