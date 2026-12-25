FROM node:22-alpine AS ui-build
WORKDIR /frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY --from=ui-build /src/llmgate/api/dist ./src/llmgate/api/dist

RUN pip install --no-cache-dir -e .

EXPOSE 8010
CMD ["python", "-m", "llmgate.cli", "serve", "--host", "0.0.0.0", "--port", "8010", "--db", "/app/data/llmgate.db"]
