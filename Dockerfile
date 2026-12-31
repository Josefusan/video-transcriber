FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8420 \
    VT_TRANSCRIPTS_DIR=/data/transcripts \
    HF_HOME=/data/hf-cache \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        tesseract-ocr \
        tesseract-ocr-eng \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --frozen --no-dev \
    && mkdir -p /data/transcripts /data/hf-cache

EXPOSE 8420

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8420}/api/health" || exit 1

CMD ["sh", "-c", "/app/.venv/bin/video-transcriber-ui --host 0.0.0.0 --port ${PORT:-8420} --transcripts-dir ${VT_TRANSCRIPTS_DIR:-/data/transcripts}"]
