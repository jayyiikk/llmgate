from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Tier(str, Enum):
    CACHE = "cache"
    FAST = "fast"
    FRONTIER = "frontier"


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CompletionRequest(BaseModel):
    prompt: str
    system_prompt: str = ""
    force_tier: Tier | None = None
    bypass_cache: bool = False
    max_tokens: int = 512


class RouteDecision(BaseModel):
    tier: Tier
    complexity_score: float = Field(ge=0.0, le=1.0)
    signals: list[str] = Field(default_factory=list)
    reason: str = ""


class ProviderResult(BaseModel):
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    quality_score: float = 1.0


class CacheEntry(BaseModel):
    cache_id: str
    prompt: str
    response: str
    model: str
    similarity: float = 1.0
    created_at: float


class CompletionResponse(BaseModel):
    request_id: str
    content: str
    tier: Tier
    model: str
    cache_hit: bool = False
    cache_similarity: float = 0.0
    fallback_used: bool = False
    complexity_score: float = 0.0
    signals: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    baseline_frontier_cost_usd: float = 0.0
    savings_usd: float = 0.0
    quality_score: float = 1.0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RequestLog(BaseModel):
    request_id: str
    prompt: str
    tier: str
    model: str
    cache_hit: bool
    cache_similarity: float
    fallback_used: bool
    complexity_score: float
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    baseline_frontier_cost_usd: float
    savings_usd: float
    created_at: str


class CircuitSnapshot(BaseModel):
    provider: str
    state: CircuitState
    failure_count: int
    failure_threshold: int
    recovery_timeout_s: float
    last_error: str | None = None


class BenchmarkSummary(BaseModel):
    strategy: str
    total_queries: int
    cache_hits: int
    fast_routes: int
    frontier_routes: int
    avg_quality: float
    total_cost_usd: float
    cost_per_1k_usd: float
    cost_reduction_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    extra: dict[str, Any] = Field(default_factory=dict)
