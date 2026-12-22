FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
LABEL org.opencontainers.image.source=https://github.com/rishindra1905/dispute-rules-rag
WORKDIR /app
ENV PYTHONUNBUFFERED=1 SOURCE_MODE=sample ANSWERER=extractive DUCKDB_PATH=/tmp/index.duckdb
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Bake the embedding model into the image, then stay offline: startup never depends on a download.
ENV EMBEDDER=onnx FASTEMBED_CACHE_PATH=/opt/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1
COPY dispute_rag/ dispute_rag/
COPY config/ config/
COPY corpus/ corpus/
COPY evals/ evals/
COPY --from=web /web/dist web/dist
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
CMD ["uvicorn", "dispute_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
