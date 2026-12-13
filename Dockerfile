# ---------------------------------------------------------------------------
# Multi-stage build: wheels are compiled in the builder, so the runtime image
# carries no compilers and stays smaller.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# PyTorch's CPU index is added alongside PyPI, not instead of it: PyPI is
# still needed for fastapi and friends, which the CPU index does not host.
# pip picks the CPU wheel because PEP 440 sorts 2.x.y+cpu above 2.x.y.
# That keeps the image near 1 GB instead of 6 GB. If a release lands on
# PyPI before the CPU index, pip can fall back to the CUDA build - pin
# torch==<version>+cpu here if the image ever comes out oversized.
RUN pip install --prefix=/install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface \
    TS_WARMUP=1

WORKDIR /app

COPY --from=builder /install /usr/local

COPY src/ ./src/
COPY static/ ./static/
COPY templates/ ./templates/
COPY config/ ./config/
COPY params.yaml app.py main.py ./

# Run as a non-root user and give it the dirs the app writes to.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/logs /app/artifacts /app/.cache/huggingface \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).status==200 else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
