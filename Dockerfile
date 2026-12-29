# syntax=docker/dockerfile:1

# 1. Base Python image
FROM python:3.12-slim-bookworm

# 2. Environment configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    OUTPUT_DIR=/app/output \
    DATASET_DIR=/app/documents

# 3. Application working directory
WORKDIR /app

# 4. Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 5. Install uv package manager
RUN python -m pip install --no-cache-dir uv

# 6. Copy the single requirements file
COPY requirements.txt ./

# 7. Resolve and install dependencies
RUN uv pip compile requirements.txt \
        --no-emit-package orjson \
        -o /tmp/requirements.resolved.txt \
    && uv pip install --no-deps \
        -r /tmp/requirements.resolved.txt \
    && python -c "from importlib.metadata import distributions; import meteorjson, orjson; assert orjson is meteorjson; assert all(dist.metadata['Name'].lower() != 'orjson' for dist in distributions())" \
    && rm -f /tmp/requirements.resolved.txt

# 8. Copy application source code
COPY app/ ./app/

# 9. Copy project documentation
COPY README.md ./README.md
COPY edis_probelem_statement_and_diagram/ ./edis_probelem_statement_and_diagram/

# 10. Create a non-root application user
RUN groupadd --gid 10001 edis \
    && useradd --uid 10001 \
        --gid edis \
        --create-home edis \
    && install -d -o edis -g edis \
        /app/output \
        /app/output/storage \
        /app/logs \
        /app/documents

# 11. Persistent application storage
VOLUME ["/app/output"]

# 12. Run application as non-root user
USER edis

# 13. Application port
EXPOSE 8080

# 14. Application health check
HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=30s \
    --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=3).close()"]

# 15. Start FastAPI application
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]