FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY infinite_pawn ./infinite_pawn
COPY bible ./bible
COPY web ./web

RUN pip install --no-cache-dir .

ENV PAWN_DATA_DIR=/data \
    PAWN_HOST=0.0.0.0 \
    PAWN_PORT=8095

VOLUME ["/data"]
EXPOSE 8095

CMD ["infinite-pawn", "serve"]
