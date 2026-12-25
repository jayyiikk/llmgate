from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

from llmgate.benchmarks.workload import WORKLOAD_60
from llmgate.domain.models import CompletionRequest
from llmgate.gateway.pipeline import LLMGateway


async def run_load_test(
    total_requests: int = 200,
    concurrency: int = 20,
    db_path: Path = Path("data/loadtest.db"),
) -> dict[str, Any]:
    """Measure real async proxy throughput (req/s) and p50/p95/p99 overhead under concurrent load."""
    if db_path.exists():
        db_path.unlink()
    gw = LLMGateway(db_path=db_path)
    sem = asyncio.Semaphore(max(1, concurrency))
    overheads_ms: list[float] = []
    cache_hits = 0

    async def _one(idx: int) -> None:
        nonlocal cache_hits
        prompt = WORKLOAD_60[idx % len(WORKLOAD_60)]
        async with sem:
            t0 = time.perf_counter()
            resp = await gw.complete(CompletionRequest(prompt=prompt))
            overheads_ms.append((time.perf_counter() - t0) * 1000.0)
            if resp.cache_hit:
                cache_hits += 1

    wall_t0 = time.perf_counter()
    await asyncio.gather(*(_one(i) for i in range(total_requests)))
    wall_s = max(0.001, time.perf_counter() - wall_t0)
    overheads_ms.sort()

    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "wall_time_s": round(wall_s, 3),
        "throughput_rps": round(total_requests / wall_s, 1),
        "cache_hit_rate": round(cache_hits / total_requests, 4),
        "proxy_p50_ms": round(_pct(overheads_ms, 50), 2),
        "proxy_p95_ms": round(_pct(overheads_ms, 95), 2),
        "proxy_p99_ms": round(_pct(overheads_ms, 99), 2),
    }


def _pct(sorted_vals: list[float], pct: float) -> float:
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])
