import asyncio
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from llmgate.adapters.providers import SimulatedProvider
from llmgate.api.app import create_app
from llmgate.benchmarks.loadtest import run_load_test
from llmgate.benchmarks.workload import run_pareto_benchmark
from llmgate.cache.semantic import SemanticCache
from llmgate.domain.models import CircuitState, CompletionRequest, Tier
from llmgate.gateway.pipeline import LLMGateway
from llmgate.resilience.circuit_breaker import CircuitBreaker
from llmgate.resilience.rate_limit import BudgetExceeded, RateLimitExceeded, TenantGuard
from llmgate.routing.classifier import MLComplexityRouter


def test_ml_complexity_router_cross_validation_and_predictions():
    router = MLComplexityRouter(frontier_threshold=0.50)
    assert router.metrics.roc_auc >= 0.90
    assert router.metrics.f1 >= 0.85

    simple = router.route("What is the default port for PostgreSQL?")
    assert simple.tier == Tier.FAST

    hard = router.route(
        "Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs."
    )
    assert hard.tier == Tier.FRONTIER


def test_dense_semantic_cache_hits_paraphrase_blocks_entity_and_evicts_lru(tmp_path: Path):
    cache = SemanticCache(db_path=tmp_path / "c.db", similarity_threshold=0.75, max_entries=3)
    cache.put("What is the default port for PostgreSQL?", "5432", "gemini-2.0-flash")
    hit = cache.lookup("What is the standard default port for PostgreSQL?")
    assert hit is not None
    assert hit.response == "5432"

    # Entity guard prevents cross-order collisions
    cache.put("Check status of order ORD-1001", "Order ORD-1001 delivered", "gemini-2.0-flash")
    assert cache.lookup("Check status of order ORD-1002") is None

    # Bounded LRU eviction keeps count <= max_entries
    cache.put("What is a webhook?", "HTTP callback", "gemini-2.0-flash")
    cache.put("What is CRUD?", "Create Read Update Delete", "gemini-2.0-flash")
    assert cache.count() <= 3


def test_tenant_guard_rate_limit_and_budget_cap():
    guard = TenantGuard(rpm=60.0, burst=2.0, default_budget_usd=0.01)
    guard.check_and_consume("team-a")
    guard.check_and_consume("team-a")
    with pytest.raises(RateLimitExceeded):
        guard.check_and_consume("team-a")

    guard.record_spend("team-b", 0.02)
    with pytest.raises(BudgetExceeded):
        guard.check_and_consume("team-b")


def test_circuit_breaker_trips_and_gateway_falls_back(tmp_path: Path):
    fast = SimulatedProvider("gemini-2.0-flash", Tier.FAST, fail_next=5)
    frontier = SimulatedProvider("gemini-2.5-pro", Tier.FRONTIER)
    gw = LLMGateway(fast_provider=fast, frontier_provider=frontier, db_path=tmp_path / "gw.db", failure_threshold=2)

    r1 = asyncio.run(gw.complete(CompletionRequest(prompt="What is a webhook?", bypass_cache=True)))
    assert r1.fallback_used
    assert r1.tier == Tier.FRONTIER

    r2 = asyncio.run(gw.complete(CompletionRequest(prompt="What is CRUD?", bypass_cache=True)))
    assert r2.fallback_used
    assert gw.breakers[Tier.FAST].state == CircuitState.OPEN


def test_circuit_breaker_half_open_recovery():
    cb = CircuitBreaker("fast", failure_threshold=2, recovery_timeout_s=0.0)
    cb.record_failure("429")
    cb.record_failure("429")
    assert cb.state == CircuitState.HALF_OPEN
    cb.record_success()
    assert cb.state == CircuitState.CLOSED


def test_pareto_benchmark_and_concurrent_loadtest(tmp_path: Path):
    summaries = asyncio.run(run_pareto_benchmark(tmp_path))
    by_name = {s.strategy: s for s in summaries}
    gate = by_name["LLMGate (Router + Cache)"]
    fast = by_name["Always-Fast"]

    assert gate.cost_reduction_pct >= 50.0
    assert gate.avg_quality > fast.avg_quality
    assert gate.avg_quality >= 0.96

    lt = asyncio.run(run_load_test(total_requests=60, concurrency=10, db_path=tmp_path / "lt.db"))
    assert lt["total_requests"] == 60
    assert lt["throughput_rps"] > 20.0


def test_openai_streaming_prometheus_and_control_plane_api(tmp_path: Path):
    app = create_app(db_path=tmp_path / "api.db", mode="mock", seed_demo=True)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["router_metrics"]["roc_auc"] >= 0.90

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "llmgate_requests_total" in prom.text
        assert "llmgate_router_roc_auc" in prom.text

        # Non-streaming OpenAI chat completion
        oai = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Define rate limiting in one sentence."}]},
        )
        assert oai.status_code == 200
        assert oai.json()["object"] == "chat.completion"

        # SSE Streaming OpenAI chat completion
        sse = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "What is a webhook?"}]},
        )
        assert sse.status_code == 200
        assert "text/event-stream" in sse.headers["content-type"]
        assert "chat.completion.chunk" in sse.text
        assert "data: [DONE]" in sse.text
        assert "x-request-id" in sse.headers

        # Runtime config API
        cfg = client.patch("/api/config", json={"frontier_threshold": 0.6, "similarity_threshold": 0.85})
        assert cfg.status_code == 200
        assert cfg.json()["frontier_threshold"] == 0.6
        assert cfg.json()["similarity_threshold"] == 0.85


def test_real_pareto_sweep_and_ece_math(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from llmgate.benchmarks.pareto_real import run_real_pareto_sweep
    from llmgate.benchmarks.real_dataset import _compute_ece

    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.05, 0.15, 0.25, 0.75, 0.85, 0.95], dtype=np.float64)
    ece, bins = _compute_ece(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece <= 0.30
    assert len(bins) >= 2

    df = pd.DataFrame(
        {
            "prompt": [f"prompt {i}" for i in range(100)],
            "reference_response": ["short answer" if i < 50 else "detailed multi-step reasoning " * 10 for i in range(100)],
            "label": [0] * 50 + [1] * 50,
            "prob": [0.15] * 45 + [0.65] * 5 + [0.35] * 5 + [0.88] * 45,
        }
    )
    points = run_real_pareto_sweep(df, report_out=tmp_path / "pareto.json", n_queries=100, cache_repeat_rate=0.15)
    by_label = {p.label: p for p in points}
    assert by_label["Always-Frontier"].cost_reduction_pct == 0.0
    assert by_label["LLMGate (tau=0.50)"].cost_reduction_pct > 25.0
    assert by_label["LLMGate (tau=0.50)"].quality_retention_pct > by_label["Always-Fast"].quality_retention_pct


def test_redis_state_store_graceful_fallback():
    from llmgate.resilience.redis_store import RedisStateStore

    store = RedisStateStore(redis_url="redis://127.0.0.1:19998/0")
    assert store.backend_name() == "in_memory_fallback"
    store.set_json("tenant:a", {"budget": 5.0}, ttl_s=60)
    assert store.get_json("tenant:a") == {"budget": 5.0}
    assert store.incr_float("spend:a", 0.25) == pytest.approx(0.25)
    assert store.incr_float("spend:a", 0.50) == pytest.approx(0.75)
