# Contract Intelligence: one image that serves the API and the web app.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Models live inside the image, so a cold start never downloads them.
    CI_MODEL_CACHE_DIR=/opt/models \
    CI_UPLOAD_DIR=/data/uploads \
    # Small machines: one thread per model keeps memory and CPU use predictable.
    OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first (cached until pyproject.toml changes), then the code.
COPY pyproject.toml ./
COPY src ./src
RUN pip install .

COPY alembic.ini ./
COPY migrations ./migrations
COPY docker/entrypoint.sh /entrypoint.sh
# Files edited on Windows may carry CRLF line endings or lose the run flag: fix both.
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

# Download the embedding and reranking models now, at build time.
RUN python -m contract_intel.retrieval.warmup

# Run as a normal user, never as root.
RUN useradd --create-home appuser \
    && mkdir -p /data/uploads \
    && chown -R appuser /data /opt/models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT','8000'))"

ENTRYPOINT ["/entrypoint.sh"]
