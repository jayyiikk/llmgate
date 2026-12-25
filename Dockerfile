FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir -e .

EXPOSE 8010
CMD ["python", "-m", "llmgate.cli", "serve", "--host", "0.0.0.0", "--port", "8010", "--db", "/app/data/llmgate.db"]
