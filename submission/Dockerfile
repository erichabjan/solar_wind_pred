FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    HOME=/tmp XDG_CONFIG_HOME=/tmp XDG_CACHE_HOME=/tmp
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY model.py ace_inputs.py ace_network.py ace_rnn_timse_v4_submission.msgpack run.sh upload.sh upload_forecast.py ./
RUN chmod +x run.sh upload.sh
USER 1000:1000
ENTRYPOINT ["/app/run.sh"]
