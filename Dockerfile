# Two stages. The first installs dependencies; the second copies them into a
# clean image. Without the split, build tools and pip's cache stay in the final
# image, and this one is already large because PyTorch is.
FROM python:3.12-slim AS builder

# Compiling anything from source here would be a bug - every dependency is
# pinned to a version with a wheel - but gcc is kept for the rare transitive
# package that has none for this platform.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

# CPU-only torch. The default wheel carries CUDA libraries that add gigabytes
# and cannot be used without a GPU in the container anyway.
RUN pip install --no-cache-dir --prefix=/install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt


FROM python:3.12-slim

# Curl is needed for the container healthcheck below; nothing else is added.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user. Nothing here needs root, and a container that runs as
# root turns a code-execution bug into a host-level one.
RUN useradd --create-home --uid 10001 app

COPY --from=builder /install /usr/local

WORKDIR /app
COPY --chown=app:app src/ ./src/
COPY --chown=app:app api/ ./api/
COPY --chown=app:app scripts/ ./scripts/
COPY --chown=app:app pages/ ./pages/
COPY --chown=app:app tests/ ./tests/
COPY --chown=app:app app.py pyproject.toml ./
# The extracted filings and XBRL figures travel with the image, so the index
# can be built without reaching SEC EDGAR.
COPY --chown=app:app data/raw/ ./data/raw/

# Model weights land here on first use; a volume keeps them across restarts.
ENV HF_HOME=/home/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Inside compose, Ollama is another container rather than localhost.
    OLLAMA_HOST=http://ollama:11434

USER app

EXPOSE 8000 8501

# Reports unhealthy when the index is missing, not merely when the process is
# up: a service that cannot answer should not receive traffic.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/health | grep -q '"status":"ok"' || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
