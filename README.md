# llmgate

[![LLMGate CI](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An OpenAI-compatible LLM routing proxy with a trained `scikit-learn` complexity router, dense-vector SQLite semantic cache, per-key rate/budget limits, circuit breakers, SSE streaming, Prometheus metrics, and a live Control Plane UI.

Most production LLM traffic is routine (FAQs, classification, extraction, and repeated paraphrases), yet teams route every request to an expensive frontier model. `llmgate` sits behind `POST /v1/chat/completions`, serves semantically equivalent prompts from a vectorized cache at `$0.00`, classifies prompt difficulty with a trained ML model to pick Fast vs. Frontier tiers, enforces per-API-key rate & USD budget caps, and fails over automatically when an upstream provider rate-limits (`429`/`5xx`).

## Verified Benchmarks

### 1. 60-Query Cost-vs-Quality Pareto Benchmark (`python -m llmgate.cli benchmark`)

| Strategy | Cache Hits | Fast | Frontier | Avg Quality | \$/1k Req | Cost Reduction | p50 ms | p95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always-Frontier | 0 | 0 | 60 | 98.8% | \$1.83 | 0.0% | 440.0 | 680.0 |
| Always-Fast | 0 | 60 | 0 | 92.0% | \$0.05 | -97.3% | 92.0 | 145.0 |
| **LLMGate V2 (ML Router + Dense Cache)** | **21** | **21** | **18** | **97.8%** | **\$0.74** | **-59.6%** | **92.0** | **680.0** |

### 2. ML Complexity Router (5-Fold Stratified Cross-Validation)
- **Model:** `FeatureUnion(TfidfVectorizer(1-2gram) + StructuralFeatures)` → `LogisticRegression` on 120 labeled prompts
- **5-Fold CV:** **Accuracy `99.2%`** · **F1 `0.992`** · **ROC-AUC `0.996`**

### 3. Concurrent Load Test (`python -m llmgate.cli loadtest --requests 200 --concurrency 20`)
- **Throughput:** **`75.0 req/s`** (`2.67s` wall time, `80.5%` cache hit rate)
- **Proxy Overhead:** **`p50 = 13.05 ms`** · **`p95 = 14.84 ms`** · **`p99 = 19.15 ms`**

## Production Capabilities

- **Trained ML Complexity Router:** Calibrated `p(complex)` score from TF-IDF n-grams + structural prompt features (length, code blocks, reasoning/architecture depth).
- **Dense-Vector Semantic Cache (`EmbeddingPort`):** Vectorized `numpy` cosine similarity with pluggable **Gemini (`text-embedding-004`)**, **Ollama (`nomic-embed-text`)**, or offline **TruncatedSVD (LSA)** embeddings, bounded **LRU + TTL eviction**, and an **entity/ID guard** so `ORD-1001` never collides with `ORD-1002`.
- **OpenAI-Compatible Streaming & JSON API:** Drop-in `POST /v1/chat/completions` supporting both standard JSON and **Server-Sent Events (`stream: true`)**.
- **Resilience & Multi-Tenant Controls:** Per-provider `CLOSED → OPEN → HALF_OPEN` circuit breakers with automatic fallback, plus per-API-key **token-bucket rate limiting (`HTTP 429`)** and **hard USD budget caps (`HTTP 402`)**.
- **Observability:** Standard **Prometheus `/metrics`** exposition endpoint + interactive **LLMGate Control Plane UI**.

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
python -m llmgate.cli benchmark
python -m llmgate.cli loadtest --requests 200 --concurrency 20
python -m llmgate.cli serve --port 8010
```

Open **http://127.0.0.1:8010** for the Control Plane UI or **http://127.0.0.1:8010/metrics** for Prometheus metrics.

### One-Command Docker Launch

```bash
docker compose up --build
```

### Real Upstream Providers

```bash
# Google AI Studio (Gemini free tier)
export GEMINI_API_KEY="your-key"
python -m llmgate.cli serve --mode gemini --port 8010

# OpenAI / Groq / Together / DeepSeek / vLLM
export OPENAI_API_KEY="your-key"
python -m llmgate.cli serve --mode openai --port 8010

# Local Ollama ($0.00 fast tier)
python -m llmgate.cli serve --mode ollama --port 8010
```

## License

MIT
