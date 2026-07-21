FROM python:3.12-slim AS base

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY config ./config
COPY sql ./sql

# Batch pipeline image: generate, train, threshold, score, monitor, export.
# Artifacts land in /app/artifacts; mount a volume to keep them.
CMD ["python", "-m", "frauddet.pipeline"]
