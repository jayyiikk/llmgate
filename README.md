# llmgate

[![LLMGate CI](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/llmgate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An OpenAI-compatible LLM routing proxy with a trained `scikit-learn` complexity router, dense-vector SQLite semantic cache, per-key rate/budget limits, circuit breakers, SSE streaming, Prometheus metrics, and a live Control Plane UI.

Many LLM workloads are routine (classification, extraction, summarization, and repeated paraphrases), yet teams often route every request to an expensive frontier model. `llmgate` sits behind `POST /v1/chat/completions`, serves semantically equivalent prompts from a vectorized cache at `$0.00`, predicts `p(complex)` in `1.4 ms` on CPU to route Fast vs. Frontier tiers, enforces per-API-key rate and USD budget caps, and fails over automatically when an upstream provider rate-limits (`429`/`5xx`).

---

## Real-Dataset Router Audit (`databricks-dolly-15k` + `openai/gsm8k`)

To avoid synthetic-corpus inflation, `llmgate` includes a reproducible real-data benchmark (`python -m llmgate.cli audit-real`) trained on **6,000 real prompts** and evaluated on **2,000 strictly held-out unseen prompts** (0 exact-prompt overlap; official `gsm8k/test` reserved exclusively for evaluation):

- **Fast Tier (`label = 0`, 4,000 prompts):** `databricks/databricks-dolly-15k` bounded tasks (`classification`, `information_extraction`, `closed_qa`, `summarization`).
- **Frontier Tier (`label = 1`, 4,000 prompts):** `openai/gsm8k` multi-step math word problems + `databricks-dolly-15k` open-ended synthesis (`brainstorming`, `creative_writing`, `general_qa`).
- **No Shortcut Leakage:** Dolly-15k `context` paragraphs are deliberately excluded from routing features so the model cannot cheat on context-presence tags and must classify pure user intent from the prompt text alone.

### 1. Held-Out Generalization & Calibration (`n = 2,000` Real Prompts)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **5-Fold Train CV ROC-AUC** | `0.9682` | `n = 6,000` stratified split |
| **Held-Out Test ROC-AUC** | **`0.9657`** | 95% Bootstrap CI: **`[0.9587, 0.9727]`** (200 resamples) |
| **Held-Out Accuracy / F1** | **`90.65%` / `0.9055`** | Confusion matrix: `TN=917, FP=83, FN=104, TP=896` |
| **Brier Score / 10-Bin ECE** | **`0.0719` / `0.0357`** | Well-calibrated `p(complex)` for threshold tuning |
| **Single-Prompt CPU Latency** | **`p50 = 1.41 ms`** | `p95 = 1.84 ms` · `p99 = 2.20 ms` (`n = 300` real prompts) |

![Held-Out ROC Curve and 10-Bin Reliability Diagram](docs/figures/01_real_router_roc_calibration.png)

### 2. Estimated Cost-vs-Quality Pareto Sweep (`n = 1,000` Held-Out Real Prompts)

Estimated using real prompt + reference-response token lengths, published API pricing (`$0.15/$0.60` per 1M tokens Fast vs. `$3.00/$15.00` per 1M tokens Frontier), a simulated 15% semantic cache repeat rate, and **assumed per-tier quality scores (not live LLM API evaluations)**:

| Operating Point | Cache | Fast | Frontier | Complex Miss (FNR) | Quality Retention | $/1k Req | Cost Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always-Frontier | 0% | 0.0% | 100.0% | 0.0% | 100.0% | $1.34 | 0.0% |
| Always-Fast | 0% | 100.0% | 0.0% | 100.0% | 81.2% | $0.05 | -95.9% |
| **LLMGate (`τ = 0.20`, Quality-First)** | **15%** | **30.8%** | **54.2%** | **2.6%** | **98.2%** | **$0.88** | **-34.4%** |
| **LLMGate (`τ = 0.50`, Balanced)** | **15%** | **44.0%** | **41.0%** | **9.9%** | **96.5%** | **$0.67** | **-49.8%** |
| **LLMGate (`τ = 0.80`, Cost-First)** | **15%** | **53.3%** | **31.7%** | **24.8%** | **93.8%** | **$0.52** | **-61.0%** |

![Cost-vs-Quality Pareto Frontier across Threshold Sweep](docs/figures/02_pareto_threshold_sweep.png)

**Quality-Gap Sensitivity Analysis (`τ = 0.50`, `-49.8%` estimated cost) & Model Comparison (`src/llmgate/benchmarks/sensitivity.py`):**
- **Quality-Gap Sensitivity:** Across narrow (`10pt`: Fast `0.87` vs Frontier `0.97`), baseline (`33pt`: `0.64` vs `0.97`), and wide (`45pt`: `0.52` vs `0.97`) assumed quality gaps, LLMGate retains **`98.1%`**, **`96.4%`**, and **`95.7%`** of Frontier quality (vs. `93.4%`, `81.1%`, and `75.0%` for Always-Fast).
- **Linear vs. Non-Linear GBDT:** Sparse `TF-IDF + StructuralFeatures` (`0.9657` AUC, `90.65%` acc, `1.45 ms`) outperforms a dense `SVD(64) + HistGradientBoostingClassifier` (`0.9635` AUC, `89.05%` acc, `4.97 ms`) at 3.4× lower latency.

#### Live Local Ollama Routing Evaluation (`qwen2.5:0.5b` vs. `llama3.2:1b`, `n = 40` Real Prompts)

Measured live via `src/llmgate/benchmarks/live_ollama_eval.py` on `20` held-out `openai/gsm8k` math problems + `20` `databricks-dolly-15k` routine prompts (exact numeric answer matching against GSM8K ground truth):

| Routing Strategy | Routed to Strong | GSM8K Exact Acc | p50 Latency | Wall Latency Saved | Generated Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Always-Fast (`qwen2.5:0.5b`) | `0.0%` | `15.0%` (`3/20`) | `444.6 ms` | — | `3,785` |
| Always-Strong (`llama3.2:1b`) | `100.0%` | `40.0%` (`8/20`) | `637.9 ms` | `0.0%` | `3,786` |
| **LLMGate ML Router** | **`52.5%`** | **`40.0%` (`8/20`)** | **`618.2 ms`** | **`-12.6%`** | **`3,504`** |

*Result:* On live local LLM inference, `llmgate` offloaded **47.5%** of requests to the smaller `qwen2.5:0.5b` model while retaining **100% of `llama3.2:1b`'s exact GSM8K math accuracy** (`40.0%` vs `15.0%` Always-Fast).

### 3. Per-Category Diagnostics & Honest Error Analysis

![Per-Category Routing Accuracy and CPU Latency](docs/figures/03_category_accuracy_and_latency.png)

Inspecting the highest-confidence misclassifications in `data/real_audit_report.json` surfaced two concrete findings:

1. **Label Noise in Public Benchmarks (`general_qa` = `67.2%`):** Several "false negatives" in Dolly-15k `general_qa` are actually routine classification tasks mislabeled by human annotators (e.g., *"What category do these items belong to: Apple, Pear, Banana ... Possible categories: Fruits, Vegetables, Minerals"*, predicted `p(complex) = 0.009`). Similarly, a "false positive" in `summarization` was *"How do you make wine?"* (`p = 0.958`), which is genuinely open-ended once stripped of its hidden Wikipedia context.
2. **Real Model Blind Spot:** Long technical prompts that embed inline structured logs (e.g., a JVM garbage-collection log parsing question, `p = 0.000`) look lexically similar to routine `information_extraction` tasks under TF-IDF n-grams. In production, pairing this `1.4 ms` linear router with a small bi-encoder fallback on uncertain prompts (`0.35 <= p <= 0.65`) closes that gap without blowing the latency budget.

---

## Live Proxy & Load-Test Benchmarks

### V4 Scaling: 2-Stage Cascade Ablation, Redis State, Kubernetes HPA & Grafana

- **2-Stage Cascading Router Ablation (`python -m llmgate.cli audit-cascade`):** Escalating the uncertain `0.30 <= p <= 0.70` band (`303 / 2,000` prompts = `15.2%`) from the `1.40 ms` Stage-1 linear router to a heavier multi-view word+char-ngram Calibrated `LinearSVC` yields **`0.9657 → 0.9657` ROC-AUC** (`p95` latency `1.84 ms → 5.44 ms`). **Takeaway:** classical n-gram stacking hits the Dolly-15k label-noise ceiling, so `llmgate` keeps the `1.4 ms` linear Stage-1 as default while exposing the `CascadingRouter` hook for GPU/ONNX transformer escalations.
- **Distributed Multi-Replica State (`src/llmgate/resilience/redis_store.py`):** `RedisStateStore` shares tenant spend & rate-limit state across replicas, with unit-tested automatic fallback to `InMemoryStateStore` when `REDIS_URL` is unreachable.
- **Kubernetes & Grafana Templates:** Deployment manifests in [deploy/k8s/deployment.yaml](deploy/k8s/deployment.yaml), [deploy/k8s/hpa.yaml](deploy/k8s/hpa.yaml) (`2 → 12` replicas at `65%` CPU), and import-ready [deploy/grafana/llmgate-dashboard.json](deploy/grafana/llmgate-dashboard.json).

![2-Stage Cascading Router Ablation and Latency Budget](docs/figures/04_cascading_router_eval.png)

- **Mock-Provider Async Load Test (`python -m llmgate.cli loadtest --requests 200 --concurrency 20`):** **`75.0 req/s`** (`2.67s` wall time, `80.5%` cache hit rate, proxy overhead `p50 = 13.05 ms`, `p95 = 14.84 ms`, `p99 = 19.15 ms` against the local mock provider).
- **60-Query Engineering Workload (`python -m llmgate.cli benchmark`):** **`-59.6%` cost reduction** (`$0.74` vs `$1.83` per 1k requests) at **`97.8%` quality** with `21` semantic cache hits.

## Core Capabilities

- **Trained ML Complexity Router:** Calibrated `p(complex)` score from TF-IDF n-grams + structural prompt features, tunable at runtime via `PATCH /api/config`.
- **Dense-Vector Semantic Cache (`EmbeddingPort`):** Vectorized `numpy` cosine similarity with pluggable **Gemini (`text-embedding-004`)**, **Ollama (`nomic-embed-text`)**, or offline **TruncatedSVD (LSA)** embeddings, SQLite WAL mode, bounded **LRU + TTL eviction**, and an **entity/ID guard** so `ORD-1001` never collides with `ORD-1002`.
- **OpenAI-Compatible Streaming & JSON API:** Drop-in `POST /v1/chat/completions` supporting both standard JSON and **Server-Sent Events (`stream: true`)**.
- **Resilience & Multi-Tenant Controls:** Per-provider `CLOSED → OPEN → HALF_OPEN` circuit breakers with automatic fallback, plus per-API-key **token-bucket rate limiting (`HTTP 429`)** and **hard USD budget caps (`HTTP 402`)**.
- **Observability:** Standard **Prometheus `/metrics`** exposition endpoint + interactive React 19 / TypeScript **LLMGate Control Plane UI**.

## Quick Start

```bash
pip install -e ".[dev,audit]"
pytest -v

# Reproduce the 8,000-prompt real-dataset audit + 3 figures
python -m llmgate.cli audit-real

# Run live proxy Pareto & concurrent load tests
python -m llmgate.cli benchmark
python -m llmgate.cli loadtest --requests 200 --concurrency 20

# Launch the OpenAI-compatible proxy + Control Plane UI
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
