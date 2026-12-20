# syntax=docker/dockerfile:1
# One container: the FastAPI gateway, serving the dashboard bundle it was built with.
#
# sentence-transformers is deliberately not installed here. It pulls torch, which costs
# several hundred MB of image and a few hundred MB of resident memory, and the semantic
# cache has a documented hashing embedder for exactly this case (EMBEDDING_BACKEND=hashing).
# The dashboard is built here rather than committed as an artifact: the bundle is a
# build output, and building it from the same commit the API was built from keeps the
# two in step.
FROM node:20-alpine AS web

WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./
# Everything the gateway needs except the torch-backed embedder.
RUN grep -v -E '^(sentence-transformers|qdrant-client)' requirements.txt > requirements-runtime.txt \
    && pip install -r requirements-runtime.txt qdrant-client

COPY backend/alembic.ini ./
COPY backend/migrations ./migrations
COPY backend/app ./app
COPY --from=web /web/dist ./static

ENV STATIC_DIR=/app/static
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "python -m alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
