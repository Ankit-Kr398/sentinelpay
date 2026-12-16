FROM python:3.13-slim
# libgomp is needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY app app
COPY ml ml
COPY monitoring monitoring
COPY gunicorn_conf.py .
RUN useradd --system app && mkdir -p /tmp/prometheus && chown app /tmp/prometheus
USER app
# Clear old metric files, then run several workers (the number comes from API_WORKERS).
CMD ["sh", "-c", "rm -f $PROMETHEUS_MULTIPROC_DIR/*; exec gunicorn app.main:app -k uvicorn_worker.UvicornWorker -w ${API_WORKERS:-2} -b 0.0.0.0:8000 -c gunicorn_conf.py"]
