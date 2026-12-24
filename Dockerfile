# Stage 1: Build the React frontend
FROM node:24-bookworm-slim AS frontend-build

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./

RUN npm ci

COPY frontend/ ./

RUN npm run build


# Stage 2: Python runtime
FROM python:3.13-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

COPY requirements-runtime.txt ./

RUN pip install --no-cache-dir -r requirements-runtime.txt

# Copy application source
COPY api/ ./api/
COPY agent_tools/ ./agent_tools/
COPY documents/ ./documents/
COPY embeddings/ ./embeddings/
COPY generation/ ./generation/
COPY graph/ ./graph/
COPY mcp_server/ ./mcp_server/
COPY memory/ ./memory/
COPY observability/ ./observability/
COPY orchestration/ ./orchestration/
COPY retrieval/ ./retrieval/
COPY vector_store/ ./vector_store/
COPY runtime_metadata.py ./

# Copy only the compiled frontend from Stage 1
COPY --from=frontend-build /frontend/dist ./frontend/dist

# Run the application as a non-root user
RUN useradd --create-home impacttrace \
    && mkdir -p /app/data/cache/query_embeddings \
    && chown -R impacttrace:impacttrace /app/data

USER impacttrace

ENV HOME=/home/impacttrace

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1"]