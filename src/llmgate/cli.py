from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from llmgate.benchmarks.loadtest import run_load_test
from llmgate.benchmarks.workload import run_pareto_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llmgate",
        description="Cost-aware semantic LLM router, dense cache, and circuit-breaker proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Start the OpenAI-compatible proxy and Control Plane UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8010)
    serve.add_argument("--mode", choices=["mock", "gemini", "openai", "ollama"], default="mock")
    serve.add_argument("--db", type=Path, default=Path("data/llmgate.db"))

    bench = sub.add_parser("benchmark", help="Run the 60-query Cost-vs-Quality Pareto benchmark")
    bench.add_argument("--out-dir", type=Path, default=Path("data/bench"))

    load = sub.add_parser("loadtest", help="Run async concurrent throughput & proxy overhead load test")
    load.add_argument("--requests", type=int, default=200)
    load.add_argument("--concurrency", type=int, default=20)
    load.add_argument("--db", type=Path, default=Path("data/loadtest.db"))

    args = parser.parse_args(argv)

    if args.command == "benchmark":
        summaries = asyncio.run(run_pareto_benchmark(args.out_dir))
        print("| Strategy | Cache Hits | Fast | Frontier | Avg Quality | $/1k Req | Cost Reduction | p50 ms | p95 ms |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in summaries:
            print(
                f"| {s.strategy} | {s.cache_hits} | {s.fast_routes} | {s.frontier_routes} | "
                f"{s.avg_quality:.1%} | ${s.cost_per_1k_usd:.2f} | -{s.cost_reduction_pct:.1f}% | "
                f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
            )
        return 0

    if args.command == "loadtest":
        res = asyncio.run(run_load_test(args.requests, args.concurrency, args.db))
        print(
            f"Load test ({res['total_requests']} reqs, concurrency={res['concurrency']}): "
            f"{res['throughput_rps']} req/s | wall={res['wall_time_s']}s | "
            f"cache_hit={res['cache_hit_rate']:.1%} | "
            f"proxy_p50={res['proxy_p50_ms']}ms | proxy_p95={res['proxy_p95_ms']}ms | proxy_p99={res['proxy_p99_ms']}ms"
        )
        return 0

    if args.command == "serve":
        import uvicorn

        from llmgate.api.app import create_app

        app = create_app(db_path=args.db, mode=args.mode, seed_demo=True)
        print(f"LLMGate Control Plane running at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
