from __future__ import annotations

from contextlib import closing
import math
import sqlite3
from pathlib import Path
from typing import Any

from llmgate.domain.models import CompletionResponse, RequestLog

TELEMETRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    request_id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    tier TEXT NOT NULL,
    model TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    cache_similarity REAL NOT NULL,
    fallback_used INTEGER NOT NULL,
    complexity_score REAL NOT NULL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    baseline_frontier_cost_usd REAL NOT NULL,
    savings_usd REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_req_created ON request_logs(created_at DESC);
"""


class TelemetryStore:
    def __init__(self, db_path: Path = Path("data/llmgate.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(TELEMETRY_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def record(self, prompt: str, resp: CompletionResponse) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_logs (
                    request_id, prompt, tier, model, cache_hit, cache_similarity,
                    fallback_used, complexity_score, latency_ms, prompt_tokens,
                    completion_tokens, cost_usd, baseline_frontier_cost_usd,
                    savings_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp.request_id,
                    prompt[:500],
                    resp.tier.value,
                    resp.model,
                    int(resp.cache_hit),
                    resp.cache_similarity,
                    int(resp.fallback_used),
                    resp.complexity_score,
                    resp.latency_ms,
                    resp.prompt_tokens,
                    resp.completion_tokens,
                    resp.cost_usd,
                    resp.baseline_frontier_cost_usd,
                    resp.savings_usd,
                    resp.created_at,
                ),
            )
            conn.commit()

    def recent_logs(self, limit: int = 50, tier: str | None = None) -> list[RequestLog]:
        q = "SELECT * FROM request_logs "
        params: list[Any] = []
        if tier:
            q += "WHERE tier = ? "
            params.append(tier)
        q += "ORDER BY rowid DESC LIMIT ?"
        params.append(limit)
        with closing(self._connect()) as conn:
            rows = conn.execute(q, params).fetchall()
        return [
            RequestLog(
                request_id=r["request_id"],
                prompt=r["prompt"],
                tier=r["tier"],
                model=r["model"],
                cache_hit=bool(r["cache_hit"]),
                cache_similarity=r["cache_similarity"],
                fallback_used=bool(r["fallback_used"]),
                complexity_score=r["complexity_score"],
                latency_ms=r["latency_ms"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                cost_usd=r["cost_usd"],
                baseline_frontier_cost_usd=r["baseline_frontier_cost_usd"],
                savings_usd=r["savings_usd"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def metrics(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT tier, cache_hit, fallback_used, latency_ms, cost_usd, baseline_frontier_cost_usd, savings_usd "
                "FROM request_logs"
            ).fetchall()
        total = len(rows)
        if not total:
            return {
                "total_requests": 0,
                "cache_hits": 0,
                "cache_hit_rate": 0.0,
                "fast_routes": 0,
                "frontier_routes": 0,
                "fallbacks": 0,
                "total_cost_usd": 0.0,
                "baseline_cost_usd": 0.0,
                "total_savings_usd": 0.0,
                "cost_reduction_pct": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }
        cache_hits = sum(1 for r in rows if r["cache_hit"])
        fast_routes = sum(1 for r in rows if r["tier"] == "fast")
        frontier_routes = sum(1 for r in rows if r["tier"] == "frontier")
        fallbacks = sum(1 for r in rows if r["fallback_used"])
        total_cost = sum(r["cost_usd"] for r in rows)
        baseline_cost = sum(r["baseline_frontier_cost_usd"] for r in rows)
        savings = sum(r["savings_usd"] for r in rows)
        lats = sorted(r["latency_ms"] for r in rows)
        reduction = (savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0
        return {
            "total_requests": total,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / total, 4),
            "fast_routes": fast_routes,
            "frontier_routes": frontier_routes,
            "fallbacks": fallbacks,
            "total_cost_usd": round(total_cost, 6),
            "baseline_cost_usd": round(baseline_cost, 6),
            "total_savings_usd": round(savings, 6),
            "cost_reduction_pct": round(reduction, 2),
            "p50_latency_ms": round(_pct(lats, 50), 2),
            "p95_latency_ms": round(_pct(lats, 95), 2),
        }

    def clear(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM request_logs")
            conn.commit()


def _pct(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])
