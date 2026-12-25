# System Architecture — `llmgate`

`llmgate` uses a lean **Hexagonal (Ports & Adapters)** layout so routing, semantic caching, and circuit-breaker state transitions are 100% deterministic and unit-testable without network calls.

```mermaid
flowchart LR
    Client["OpenAI SDK / HTTP Client / Control Plane"] --> API["api/ (OpenAI-compatible /v1/chat/completions)"]
    API --> Gateway["gateway/ (3-Stage Pipeline)"]
    Gateway --> Cache["cache/ (SQLite Semantic Vector Cache)"]
    Gateway --> Router["routing/ (Prompt Complexity Classifier)"]
    Gateway --> CB["resilience/ (Per-Tier Circuit Breaker + Fallback)"]
    CB --> Adapters["adapters/ (Gemini, Ollama, OpenAI-compat, Mock)"]
    Gateway --> Telemetry["store/ (SQLite Request Log & Savings Metrics)"]
```

## Request Pipeline
1. **Semantic Cache Lookup (<2ms):** Normalizes prompt, checks exact number/identifier guard (prevents cross-entity false hits), computes cosine similarity over normalized token/n-gram vectors in SQLite. If `similarity >= threshold` and not expired, returns immediately at `$0.00`.
2. **Complexity Classification (<1ms):** Scores prompt complexity (`0.0–1.0`) across length, code/architecture/math/reasoning signals, and multi-step constraints. Routes `< threshold` to **Fast Tier** (`gemini-2.0-flash` / `ollama/llama3.1`) and `>= threshold` to **Frontier Tier** (`gemini-2.5-pro` / `gpt-4o`).
3. **Circuit Breaker & Fallback:** Each tier has a `CLOSED -> OPEN -> HALF_OPEN` breaker. Repeated `429`/`5xx`/timeout failures trip the breaker open and automatically fail over to the healthy fallback tier.
4. **Telemetry & Savings Accounting:** Every request logs actual cost, baseline frontier cost, savings USD, latency, route decision, and cache similarity to SQLite.
