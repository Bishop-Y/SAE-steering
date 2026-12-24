FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/sae/.cache/huggingface

RUN groupadd --system sae \
    && useradd --system --gid sae --create-home sae

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu torch

COPY app/ app/
COPY migrations/ migrations/
COPY alembic.ini .

RUN python -m pip install --no-cache-dir ".[ui]"

RUN mkdir -p "$HF_HOME" \
    && chown -R sae:sae /app /home/sae

USER sae

EXPOSE 8000 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
