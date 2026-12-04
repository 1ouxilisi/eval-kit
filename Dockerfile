FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY . .

# Deterministic baseline needs no install; this is intentionally a no-op step
# so the image stays tiny and the build stays reproducible offline.
RUN pip install --no-cache-dir -r requirements.txt

CMD ["python3", "-m", "runner.main", "--data", "data/eval_set.jsonl", "--out", "out"]
