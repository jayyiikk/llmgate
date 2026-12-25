from __future__ import annotations

import time
import uuid
from pathlib import Path

from llmgate.adapters.providers import LLMProvider, SimulatedProvider, estimate_cost_usd
from llmgate.cache.semantic import SemanticCache
from llmgate.domain.models import CircuitSnapshot, CompletionRequest, CompletionResponse, Tier
from llmgate.resilience.circuit_breaker import CircuitBreaker
from llmgate.routing.classifier import ComplexityRouter
from llmgate.store.telemetry import TelemetryStore


class LLMGateway:
    """3-stage gateway: Semantic Cache -> Complexity Router -> Circuit Breaker + Fallback."""

    def __init__(
        self,
        fast_provider: LLMProvider | None = None,
        frontier_provider: LLMProvider | None = None,
        db_path: Path = Path("data/llmgate.db"),
        similarity_threshold: float = 0.80,
        frontier_threshold: float = 0.45,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.fast_provider = fast_provider or SimulatedProvider("gemini-2.0-flash", Tier.FAST)
        self.frontier_provider = frontier_provider or SimulatedProvider("gemini-2.5-pro", Tier.FRONTIER)
        self.router = ComplexityRouter(frontier_threshold=frontier_threshold)
        self.cache = SemanticCache(db_path=db_path, similarity_threshold=similarity_threshold)
        self.telemetry = TelemetryStore(db_path=db_path)
        self.breakers: dict[Tier, CircuitBreaker] = {
            Tier.FAST: CircuitBreaker(self.fast_provider.model, failure_threshold, recovery_timeout_s),
            Tier.FRONTIER: CircuitBreaker(self.frontier_provider.model, failure_threshold, recovery_timeout_s),
        }

    def _provider_for(self, tier: Tier) -> LLMProvider:
        return self.frontier_provider if tier == Tier.FRONTIER else self.fast_provider

    async def complete(self, req: CompletionRequest) -> CompletionResponse:
        req_id = uuid.uuid4().hex[:10]
        decision = self.router.route(req.prompt, req.system_prompt, req.force_tier)

        # Stage 1: Semantic Cache
        if not req.bypass_cache:
            t0 = time.perf_counter()
            hit = self.cache.lookup(req.prompt)
            if hit is not None:
                cache_ms = round(max(0.8, (time.perf_counter() - t0) * 1000.0), 2)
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

        # Stage 2 & 3: Route + Circuit Breaker + Automatic Fallback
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
