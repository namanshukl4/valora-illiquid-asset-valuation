FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app

COPY pyproject.toml constraints.txt ./
COPY src/ ./src/
COPY data/ ./data/

RUN pip install --no-cache-dir -c constraints.txt . \
    && useradd --create-home --uid 10001 valora \
    && chown -R valora:valora /app

USER valora

ENTRYPOINT ["python", "-m", "valora.main"]
