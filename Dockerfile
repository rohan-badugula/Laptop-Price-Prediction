FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install -e .

COPY src ./src
COPY scripts ./scripts
COPY app.py ./app.py
COPY data ./data
COPY artifacts ./artifacts

FROM base AS trainer
CMD ["python", "scripts/train_model.py"]

FROM base AS app
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
