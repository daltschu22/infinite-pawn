FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    fonts-dejavu-core \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY infinite_pawn ./infinite_pawn

RUN pip install --no-cache-dir .

ENV PAWN_DATA_DIR=/data \
    PAWN_HOST=0.0.0.0 \
    PAWN_PORT=8095

VOLUME ["/data"]
EXPOSE 8095

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8095/api/health/broadcast', timeout=3)"

CMD ["infinite-pawn", "serve"]
