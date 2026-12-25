# llmgate

[![LLMGate CI](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An OpenAI-compatible, cost-aware LLM routing proxy with a SQLite semantic cache, per-provider circuit breakers, and a live Control Plane UI.

Most production LLM traffic is routine (FAQs, classification, extraction, and repeated paraphrases), yet teams route every prompt to an expensive frontier model. `llmgate` sits behind `POST /v1/chat/completions`, serves semantically equivalent prompts from cache at `$0.00`, routes simple queries to a fast/cheap tier, escalates hard reasoning to a frontier tier, and fails over automatically when an upstream provider rate-limits (`429`/`5xx`).

## 60-Query Pareto Benchmark Results

Reproduced via `python -m llmgate.cli benchmark` across 24 routine queries, 18 paraphrased repeats, and 18 complex architecture/coding/debugging prompts:

| Strategy | Cache Hits | Fast | Frontier | Avg Quality | \$/1k Req | Cost Reduction | p50 ms | p95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always-Frontier | 0 | 0 | 60 | 98.8% | \$1.83 | 0.0% | 440.0 | 680.0 |
| Always-Fast | 0 | 60 | 0 | 92.0% | \$0.05 | -97.3% | 92.0 | 145.0 |
| **LLMGate (Router + Cache)** | **14** | **29** | **17** | **97.6%** | **\$0.72** | **-60.8%** | **92.0** | **680.0** |

## What It Does

- **SQLite Semantic Cache (Entity-Guarded):** Matches paraphrased prompts by cosine similarity (`<2ms`, zero GPU/PyTorch dependency) while guarding numbers and IDs so `ORD-1001` never collides with `ORD-1002`.
- **Complexity Classifier (`<1ms`):** Scores prompt length, code blocks, architecture/math/debugging signals, and multi-step constraints to route between Fast and Frontier tiers.
- **Per-Tier Circuit Breakers (`CLOSED -> OPEN -> HALF_OPEN`):** Automatically trips on repeated `429`/`5xx`/timeouts and routes traffic to the healthy fallback tier.
- **OpenAI-Compatible API:** Point any OpenAI SDK client at `http://localhost:8010/v1` and inspect `x_llmgate` metadata on every response.
- **Live Control Plane UI (`llmgate serve`):** Interactive routing playground, Cost-vs-Quality Pareto chart, live circuit-breaker health + fault-injection button, and filterable request log.

## Quick Start

### 1. Run Locally (Tests, Benchmark & Control Plane)

```bash
pip install -e ".[dev]"
pytest -v
python -m llmgate.cli benchmark
python -m llmgate.cli serve --port 8010
```

Open **http://127.0.0.1:8010** to open the **LLMGate Control Plane**.

### 2. One-Command Docker Launch

```bash
docker compose up --build
```

### 3. Drop-In OpenAI SDK Usage

```python
import httpx

resp = httpx.post(
    "http://127.0.0.1:8010/v1/chat/completions",
    json={
        "model": "auto",
        "messages": [{"role": "user", "content": "What is the default port for PostgreSQL?"}],
    },
).json()

print(resp["choices"][0]["message"]["content"])
print(resp["x_llmgate"])  # tier, cache_hit, complexity_score, cost_usd, savings_usd
```

### 4. Real Providers (Gemini Free Tier or Local Ollama)

```bash
# Google AI Studio (Gemini free tier)
export GEMINI_API_KEY="your-key"
python -m llmgate.cli serve --mode gemini --port 8010

# Local Ollama fast tier ($0.00)
python -m llmgate.cli serve --mode ollama --port 8010
```

## Project Layout

```text
src/llmgate/
├── domain/      # Pydantic models (CompletionRequest/Response, RouteDecision, CircuitSnapshot)
├── routing/     # Deterministic complexity classifier
├── cache/       # SQLite semantic vector cache with entity guard & TTL
├── resilience/  # Per-provider CLOSED/OPEN/HALF_OPEN circuit breaker
├── adapters/    # Gemini REST, Ollama, and deterministic benchmark providers
├── gateway/     # 3-stage LLMGateway pipeline
├── store/       # SQLite request telemetry & savings accounting
├── benchmarks/  # 60-query Cost-vs-Quality Pareto benchmark
├── api/         # Starlette OpenAI-compatible proxy + Control Plane UI
└── cli.py       # CLI (`serve`, `benchmark`)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system diagram.

## License

MIT
