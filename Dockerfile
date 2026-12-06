FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY data/ ./data/

RUN pip install --no-cache-dir .

# Prefer the project source so PROJECT_ROOT resolves to /app.
ENV PYTHONPATH=/app/src

CMD ["python", "-m", "valora.main"]
