from __future__ import annotations

import math
from pathlib import Path

from llmgate.domain.models import BenchmarkSummary, CompletionRequest, Tier
from llmgate.gateway.pipeline import LLMGateway

# 60 realistic mixed-traffic prompts:
# - 24 routine/simple queries (FAQ, classification, extraction, short definitions)
# - 18 semantically repeated paraphrases (realistic production cache-hit traffic)
# - 18 complex queries (distributed systems architecture, debugging, SQL/code, security audits)
WORKLOAD_60: list[str] = [
    # 24 simple / routine queries
    "What is the difference between HTTP 401 and HTTP 403?",
    "Summarize in one sentence what a REST API does.",
    "Classify this support ticket as billing, bug, or feature: My invoice PDF is blank.",
    "Classify this support ticket as billing, bug, or feature: Add dark mode to settings.",
    "Extract the email and company name from: Reach Sarah at sarah@acme.io from Acme Corp.",
    "Define idempotency in API design in two sentences.",
    "Translate 'Order confirmed and shipping soon' into Spanish.",
    "Translate 'Payment failed, please retry' into French.",
    "What is the default port for PostgreSQL?",
    "What is the default port for Redis?",
    "How do I reset my account password?",
    "What are your customer support hours?",
    "Classify sentiment (positive, neutral, negative): Delivery arrived two days early!",
    "Classify sentiment (positive, neutral, negative): App crashes when exporting CSV.",
    "Extract the date and amount from: Paid $149.00 on 2026-10-12.",
    "What does CRUD stand for in web development?",
    "Define rate limiting in one sentence.",
    "What is a webhook?",
    "Summarize in one sentence why HTTPS uses TLS.",
    "What HTTP status code indicates Too Many Requests?",
    "What is JSON Web Token used for?",
    "Define cold start in serverless functions.",
    "What is the difference between PUT and PATCH?",
    "Extract the SKU from: Replacement needed for SKU-KEYBOARD immediately.",
    # 18 realistic paraphrases (should hit semantic cache!)
    "Explain the difference between HTTP 401 and 403 status codes.",
    "Tell me the difference between HTTP 401 and HTTP 403?",
    "Give me a one sentence summary of what a REST API does.",
    "What is the standard default port for PostgreSQL?",
    "Which default port does Redis run on?",
    "How can I reset my password on my account?",
    "Please tell me your customer support hours.",
    "What does CRUD mean in web development?",
    "Explain rate limiting in one sentence.",
    "Can you explain what a webhook is?",
    "What HTTP status code means Too Many Requests?",
    "What are JSON Web Tokens used for?",
    "Explain cold start in serverless functions.",
    "Compare PUT and PATCH in HTTP.",
    "Define idempotency for API design in two sentences.",
    "Why does HTTPS use TLS? Summarize in one sentence.",
    "How do I reset account password?",
    "Default port for PostgreSQL database?",
    # 18 complex / frontier queries
    "Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs.",
    "Debug this deadlock in Python asyncio where two coroutines acquire locks in opposite order: ```python\nasync def a(): ...\n```",
    "Design a system design for a multi-tenant event-driven billing pipeline with idempotent retries and audit logs.",
    "Perform a security audit on an LLM agent with SQL execution tools and list concrete mitigations for prompt injection.",
    "Prove the time complexity of Dijkstra's algorithm with a binary heap vs Fibonacci heap step-by-step.",
    "Optimize this slow SQL query with 50M rows and explain the composite index strategy: SELECT user_id, SUM(amount) FROM ledger GROUP BY user_id",
    "Compare and contrast CQRS with event sourcing vs a modular monolith for a high-throughput fintech ledger.",
    "Write production-ready Python code for a token bucket rate limiter with unit tests and edge cases handled.",
    "Derive the backpropagation gradient for cross-entropy loss with softmax step-by-step.",
    "Refactor this legacy monolith into hexagonal architecture with ports and adapters and explain dependency boundaries.",
    "Analyze the root cause of memory leaks in long-running FastAPI workers using async SQLAlchemy sessions.",
    "Solve the knapsack problem using dynamic programming, explain space optimization to O(W), and write tests.",
    "Design a distributed consensus protocol comparison between Raft and Paxos under network partitions.",
    "Perform a security audit of OAuth2 PKCE flow for single-page apps and identify token exfiltration vectors.",
    "Architect a low-latency semantic caching layer with TTL eviction and entity guards for production LLM gateways.",
    "Optimize a PyTorch training loop with gradient accumulation, mixed precision, and deterministic seeding.",
    "Debug a subtle race condition in a multi-worker job queue where duplicate payments are triggered on timeout.",
    "Compare and contrast HNSW vs IVF-PQ vector indexing tradeoffs for 10M embeddings under strict p95 latency constraints.",
]


async def run_pareto_benchmark(tmp_dir: Path) -> list[BenchmarkSummary]:
    """Compare Always-Frontier vs Always-Fast vs LLMGate (Smart Router + Semantic Cache)."""
    strategies = [
        ("Always-Frontier", Tier.FRONTIER, True),
        ("Always-Fast", Tier.FAST, True),
        ("LLMGate (Router + Cache)", None, False),
    ]
    raw_results: list[tuple[str, list[dict[str, float | str | bool]]]] = []

    for name, forced_tier, bypass_cache in strategies:
        db_file = tmp_dir / f"bench_{name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('+', '')}.db"
        if db_file.exists():
            db_file.unlink()
        gw = LLMGateway(db_path=db_file)
        rows = []
        for prompt in WORKLOAD_60:
            resp = await gw.complete(
                CompletionRequest(prompt=prompt, force_tier=forced_tier, bypass_cache=bypass_cache)
            )
            rows.append(
                {
                    "tier": resp.tier.value,
                    "cache_hit": resp.cache_hit,
                    "cost": resp.cost_usd,
                    "latency": resp.latency_ms,
                    "quality": resp.quality_score,
                }
            )
        raw_results.append((name, rows))

    baseline_total_cost = sum(float(r["cost"]) for r in raw_results[0][1])
    summaries: list[BenchmarkSummary] = []

    for name, rows in raw_results:
        n = len(rows)
        total_cost = sum(float(r["cost"]) for r in rows)
        lats = sorted(float(r["latency"]) for r in rows)
        avg_q = sum(float(r["quality"]) for r in rows) / n
        reduction = ((baseline_total_cost - total_cost) / baseline_total_cost * 100.0) if baseline_total_cost > 0 else 0.0
        summaries.append(
            BenchmarkSummary(
                strategy=name,
                total_queries=n,
                cache_hits=sum(1 for r in rows if r["cache_hit"]),
                fast_routes=sum(1 for r in rows if r["tier"] == "fast"),
                frontier_routes=sum(1 for r in rows if r["tier"] == "frontier"),
                avg_quality=round(avg_q, 4),
                total_cost_usd=round(total_cost, 6),
                cost_per_1k_usd=round((total_cost / n) * 1000.0, 4),
                cost_reduction_pct=round(reduction, 1),
                p50_latency_ms=round(_pct(lats, 50), 1),
                p95_latency_ms=round(_pct(lats, 95), 1),
            )
        )
    return summaries


def _pct(sorted_vals: list[float], pct: float) -> float:
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])
