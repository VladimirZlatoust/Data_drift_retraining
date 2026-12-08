FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

# libgomp1 — OpenMP-рантайм, необходимый LightGBM/XGBoost/CatBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src /app/src
COPY models /app/models
COPY artifacts /app/artifacts

EXPOSE 8000

CMD ["python", "-m", "driftmonitor.service"]
