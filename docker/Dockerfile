# docker/Dockerfile
# gaston_rag — imagen de la API

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.2.2+cpu && \
    pip install -r requirements.txt

COPY app/        ./app/
COPY scripts/    ./scripts/
COPY connectors/ ./connectors/
COPY data/       ./data/

EXPOSE 8000

CMD ["sh", "-c", "python scripts/ingest.py && uvicorn app.main:app --host 0.0.0.0 --port 8000"]