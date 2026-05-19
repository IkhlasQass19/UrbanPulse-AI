FROM node:22-bookworm-slim AS dashboard
WORKDIR /ui
COPY frontend/package*.json ./
ARG NPM_CONFIG_REGISTRY=https://registry.npmjs.org/
RUN npm ci --no-audit --no-fund --registry="$NPM_CONFIG_REGISTRY"
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 URBANPULSE_STATE=/var/lib/urbanpulse OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# Keep the large CPU wheel in its own layer across application dependency changes.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r requirements.txt

FROM runtime AS app
COPY urbanpulse/ ./urbanpulse/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/
COPY --from=dashboard /ui/dist ./frontend/dist
RUN useradd --create-home --uid 10001 urbanpulse && mkdir -p /var/lib/urbanpulse && chown urbanpulse /var/lib/urbanpulse
USER urbanpulse
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "urbanpulse.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
