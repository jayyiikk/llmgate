from __future__ import annotations

import time
import uuid
from pathlib import Path

from llmgate.adapters.providers import LLMProvider, SimulatedProvider, estimate_cost_usd
from llmgate.cache.semantic import EmbeddingPort, SemanticCache
from llmgate.domain.models import CircuitSnapshot, CircuitState, CompletionRequest, CompletionResponse, Tier
from llmgate.resilience.circuit_breaker import CircuitBreaker
from llmgate.resilience.rate_limit import TenantGuard
from llmgate.routing.classifier import MLComplexityRouter
from llmgate.store.telemetry import TelemetryStore


class LLMGateway:
    """Production 4-stage gateway: Rate/Budget Guard -> Dense Semantic Cache -> ML Router -> Circuit Breaker + Fallback."""

    def __init__(
        self,
        fast_provider: LLMProvider | None = None,
        frontier_provider: LLMProvider | None = None,
        db_path: Path = Path("data/llmgate.db"),
        similarity_threshold: float = 0.80,
        frontier_threshold: float = 0.50,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        max_cache_entries: int = 2000,
        embedder: EmbeddingPort | None = None,
        tenant_guard: TenantGuard | None = None,
    ) -> None:
        self.fast_provider = fast_provider or SimulatedProvider("gemini-2.0-flash", Tier.FAST)
        self.frontier_provider = frontier_provider or SimulatedProvider("gemini-2.5-pro", Tier.FRONTIER)
        self.router = MLComplexityRouter(frontier_threshold=frontier_threshold)
        self.cache = SemanticCache(
            db_path=db_path,
            similarity_threshold=similarity_threshold,
            max_entries=max_cache_entries,
            embedder=embedder,
        )
        self.telemetry = TelemetryStore(db_path=db_path)
        self.tenant_guard = tenant_guard or TenantGuard(rpm=600.0, burst=250.0, default_budget_usd=25.0)
        self.breakers: dict[Tier, CircuitBreaker] = {
            Tier.FAST: CircuitBreaker(self.fast_provider.model, failure_threshold, recovery_timeout_s),
            Tier.FRONTIER: CircuitBreaker(self.frontier_provider.model, failure_threshold, recovery_timeout_s),
        }

    def _provider_for(self, tier: Tier) -> LLMProvider:
        return self.frontier_provider if tier == Tier.FRONTIER else self.fast_provider

    async def complete(self, req: CompletionRequest, api_key: str = "default") -> CompletionResponse:
        # Stage 0: Per-key token-bucket rate limit & hard USD spend cap
        self.tenant_guard.check_and_consume(api_key)

        req_id = uuid.uuid4().hex[:10]
        decision = self.router.route(req.prompt, req.system_prompt, req.force_tier)

        # Stage 1: Dense Semantic Cache
        if not req.bypass_cache:
            t0 = time.perf_counter()
            hit = self.cache.lookup(req.prompt)
            if hit is not None:
                cache_ms = round(max(0.5, (time.perf_counter() - t0) * 1000.0), 2)
                est_in = max(60, int(len(req.prompt.split()) * 1.4) + 60)
                est_out = max(80, len(hit.response) // 4)
                baseline_cost = estimate_cost_usd(self.frontier_provider.model, est_in, est_out)
                resp = CompletionResponse(
                    request_id=req_id,
                    content=hit.response,
                    tier=Tier.CACHE,
                    model=f"cache({hit.model})",
                    cache_hit=True,
                    cache_similarity=hit.similarity,
                    fallback_used=False,
                    complexity_score=decision.complexity_score,
                    signals=decision.signals,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=cache_ms,
                    cost_usd=0.0,
                    baseline_frontier_cost_usd=baseline_cost,
                    savings_usd=baseline_cost,
                    quality_score=0.98,
                )
                self.telemetry.record(req.prompt, resp)
                return resp

        # Stage 2 & 3: ML Route + Circuit Breaker + Automatic Fallback
        primary_tier = decision.tier
        secondary_tier = Tier.FAST if primary_tier == Tier.FRONTIER else Tier.FRONTIER
        order = [primary_tier, secondary_tier]

        fallback_used = False
        last_error: Exception | None = None

        for idx, tier in enumerate(order):
            breaker = self.breakers[tier]
            provider = self._provider_for(tier)
            if not breaker.allow_request():
                fallback_used = True
                continue
            try:
                result = await provider.generate(req.prompt, req.system_prompt, req.max_tokens)
                breaker.record_success()
                if idx > 0:
                    fallback_used = True

                cost = estimate_cost_usd(result.model, result.prompt_tokens, result.completion_tokens)
                baseline_cost = estimate_cost_usd(
                    self.frontier_provider.model, result.prompt_tokens, result.completion_tokens
                )
                savings = round(max(0.0, baseline_cost - cost), 6)
                self.tenant_guard.record_spend(api_key, cost)

                if not req.bypass_cache:
                    self.cache.put(req.prompt, result.content, result.model)

                resp = CompletionResponse(
                    request_id=req_id,
                    content=result.content,
                    tier=tier,
                    model=result.model,
                    cache_hit=False,
                    cache_similarity=0.0,
                    fallback_used=fallback_used,
                    complexity_score=decision.complexity_score,
                    signals=decision.signals,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    latency_ms=result.latency_ms,
                    cost_usd=cost,
                    baseline_frontier_cost_usd=baseline_cost,
                    savings_usd=savings,
                    quality_score=result.quality_score,
                )
                self.telemetry.record(req.prompt, resp)
                return resp
            except Exception as exc:
                breaker.record_failure(str(exc))
                last_error = exc
                fallback_used = True

        raise RuntimeError(f"All LLM tiers unavailable. Last error: {last_error}")

    def circuit_snapshots(self) -> list[CircuitSnapshot]:
        return [b.snapshot() for b in self.breakers.values()]

    def render_prometheus_metrics(self) -> str:
        m = self.telemetry.metrics()
        rm = self.router.metrics
        state_num = {CircuitState.CLOSED: 0, CircuitState.HALF_OPEN: 1, CircuitState.OPEN: 2}
        lines = [
            "# HELP llmgate_requests_total Total routed LLM requests",
            "# TYPE llmgate_requests_total counter",
            f"llmgate_requests_total {m['total_requests']}",
            "# HELP llmgate_cache_hits_total Total semantic cache hits",
            "# TYPE llmgate_cache_hits_total counter",
            f"llmgate_cache_hits_total {m['cache_hits']}",
            "# HELP llmgate_cost_usd_total Cumulative upstream LLM spend in USD",
            "# TYPE llmgate_cost_usd_total counter",
            f"llmgate_cost_usd_total {m['total_cost_usd']}",
            "# HELP llmgate_savings_usd_total Cumulative savings vs Always-Frontier in USD",
            "# TYPE llmgate_savings_usd_total counter",
            f"llmgate_savings_usd_total {m['total_savings_usd']}",
            "# HELP llmgate_router_roc_auc 5-fold cross-validated ROC-AUC of ML complexity router",
            "# TYPE llmgate_router_roc_auc gauge",
            f"llmgate_router_roc_auc {rm.roc_auc}",
            "# HELP llmgate_circuit_breaker_state Circuit breaker state (0=closed, 1=half_open, 2=open)",
            "# TYPE llmgate_circuit_breaker_state gauge",
        ]
        for snap in self.circuit_snapshots():
            lines.append(
                f'llmgate_circuit_breaker_state{{provider="{snap.provider}"}} {state_num[snap.state]}'
            )
        return "\n".join(lines) + "\n"
