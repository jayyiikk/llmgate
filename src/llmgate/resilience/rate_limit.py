from __future__ import annotations

import time
from dataclasses import dataclass


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_s: float) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(f"Rate limit exceeded. Retry after {retry_after_s:.1f}s.")


class BudgetExceeded(Exception):
    def __init__(self, key: str, spent_usd: float, limit_usd: float) -> None:
        self.key = key
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd
        super().__init__(f"Budget cap exceeded for '{key}': ${spent_usd:.4f} >= ${limit_usd:.4f}")


@dataclass
class _Bucket:
    tokens: float
    last_refill: float
    spent_usd: float = 0.0


class TenantGuard:
    """Per-API-key token-bucket rate limiter + hard USD spend cap."""

    def __init__(
        self,
        rpm: float = 120.0,
        burst: float = 30.0,
        default_budget_usd: float = 5.0,
    ) -> None:
        self.refill_per_sec = rpm / 60.0
        self.burst = burst
        self.default_budget_usd = default_budget_usd
        self._buckets: dict[str, _Bucket] = {}
        self._budget_overrides: dict[str, float] = {}

    def set_budget(self, api_key: str, limit_usd: float) -> None:
        self._budget_overrides[api_key] = limit_usd

    def _get(self, api_key: str) -> _Bucket:
        now = time.monotonic()
        bucket = self._buckets.get(api_key)
        if bucket is None:
            bucket = _Bucket(tokens=self.burst, last_refill=now)
            self._buckets[api_key] = bucket
            return bucket
        elapsed = max(0.0, now - bucket.last_refill)
        bucket.tokens = min(self.burst, bucket.tokens + elapsed * self.refill_per_sec)
        bucket.last_refill = now
        return bucket

    def check_and_consume(self, api_key: str = "default") -> None:
        bucket = self._get(api_key)
        limit = self._budget_overrides.get(api_key, self.default_budget_usd)
        if bucket.spent_usd >= limit:
            raise BudgetExceeded(api_key, bucket.spent_usd, limit)
        if bucket.tokens < 1.0:
            retry_s = (1.0 - bucket.tokens) / max(self.refill_per_sec, 0.01)
            raise RateLimitExceeded(retry_s)
        bucket.tokens -= 1.0

    def record_spend(self, api_key: str, cost_usd: float) -> None:
        bucket = self._get(api_key)
        bucket.spent_usd = round(bucket.spent_usd + cost_usd, 6)

    def snapshot(self) -> list[dict[str, float | str]]:
        out = []
        for key, b in self._buckets.items():
            limit = self._budget_overrides.get(key, self.default_budget_usd)
            out.append(
                {
                    "api_key": key,
                    "tokens_available": round(b.tokens, 1),
                    "spent_usd": round(b.spent_usd, 6),
                    "budget_usd": limit,
                    "utilization_pct": round((b.spent_usd / limit * 100.0) if limit > 0 else 0.0, 2),
                }
            )
        return out
