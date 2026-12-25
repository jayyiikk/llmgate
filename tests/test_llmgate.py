import asyncio
from pathlib import Path

from starlette.testclient import TestClient

from llmgate.adapters.providers import SimulatedProvider
from llmgate.api.app import create_app
from llmgate.benchmarks.workload import run_pareto_benchmark
from llmgate.cache.semantic import SemanticCache
from llmgate.domain.models import CircuitState, CompletionRequest, Tier
from llmgate.gateway.pipeline import LLMGateway
from llmgate.resilience.circuit_breaker import CircuitBreaker
from llmgate.routing.classifier import ComplexityRouter


def test_complexity_router_splits_simple_and_hard_prompts():
    router = ComplexityRouter(frontier_threshold=0.45)
    simple = router.route("What is the default port for PostgreSQL?")
    assert simple.tier == Tier.FAST
    assert simple.complexity_score < 0.45

    hard = router.route(
        "Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs."
    )
    assert hard.tier == Tier.FRONTIER
    assert hard.complexity_score >= 0.45


def test_semantic_cache_hits_paraphrase_and_blocks_entity_mismatch(tmp_path: Path):
    cache = SemanticCache(db_path=tmp_path / "c.db", similarity_threshold=0.78)
    cache.put("What is the default port for PostgreSQL?", "5432", "gemini-2.0-flash")
    hit = cache.lookup("What is the standard default port for PostgreSQL?")
    assert hit is not None
    assert hit.response == "5432"
    assert hit.similarity >= 0.78

    # Entity guard must prevent cross-order cache collisions
    cache.put("Check status of order ORD-1001", "Order ORD-1001 delivered", "gemini-2.0-flash")
    assert cache.lookup("Check status of order ORD-1002") is None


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


def test_pareto_benchmark_beats_frontier_on_cost_and_fast_on_quality(tmp_path: Path):
    summaries = asyncio.run(run_pareto_benchmark(tmp_path))
    by_name = {s.strategy: s for s in summaries}
    frontier = by_name["Always-Frontier"]
    fast = by_name["Always-Fast"]
    gate = by_name["LLMGate (Router + Cache)"]

    assert gate.cost_reduction_pct >= 50.0
    assert gate.avg_quality > fast.avg_quality
    assert gate.avg_quality >= 0.96
    assert gate.p50_latency_ms < frontier.p50_latency_ms
    assert gate.cache_hits >= 10


def test_openai_compatible_proxy_and_control_plane_api(tmp_path: Path):
    app = create_app(db_path=tmp_path / "api.db", mode="mock", seed_demo=True)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/metrics").json()["metrics"]["total_requests"] >= 20

        oai = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Define rate limiting in one sentence."}]},
        )
        assert oai.status_code == 200
        payload = oai.json()
        assert payload["object"] == "chat.completion"
        assert payload["choices"][0]["message"]["role"] == "assistant"
        assert "x_llmgate" in payload

        bench = client.get("/api/benchmark")
        assert bench.status_code == 200
        assert len(bench.json()["benchmarks"]) == 3
