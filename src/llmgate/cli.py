from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from llmgate.benchmarks.loadtest import run_load_test
from llmgate.benchmarks.pareto_real import run_real_pareto_sweep
from llmgate.benchmarks.real_dataset import train_and_audit_real_router
from llmgate.benchmarks.workload import run_pareto_benchmark
from llmgate.routing.cascade import evaluate_cascading_router
from llmgate.viz.charts import generate_all_charts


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

    real = sub.add_parser("audit-real", help="Train & audit ML router on 8,000 real Dolly-15k + GSM8K prompts")
    real.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    real.add_argument("--model-out", type=Path, default=Path("data/router_real.joblib"))
    real.add_argument("--report-out", type=Path, default=Path("data/real_audit_report.json"))
    real.add_argument("--pareto-out", type=Path, default=Path("data/real_pareto_sweep.json"))
    real.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))

    cas = sub.add_parser("audit-cascade", help="Evaluate 2-stage Cascading Router (Linear -> SVD+MLP) on 2,000 real prompts")
    cas.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    cas.add_argument("--report-out", type=Path, default=Path("data/cascade_report.json"))
    cas.add_argument("--fig-out", type=Path, default=Path("docs/figures/04_cascading_router_eval.png"))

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

    if args.command == "audit-real":
        _, audit, test_eval = train_and_audit_real_router(
            raw_dir=args.raw_dir,
            model_out=args.model_out,
            report_out=args.report_out,
        )
        pareto = run_real_pareto_sweep(test_eval=test_eval, report_out=args.pareto_out)
        figs = generate_all_charts(audit=audit, pareto=pareto, fig_dir=args.fig_dir)
        print(
            f"Real-Dataset Router Audit (train={audit.train_size}, test={audit.test_size}): "
            f"5-fold CV AUC={audit.cv_roc_auc:.4f} | Test AUC={audit.test_roc_auc:.4f} "
            f"[{audit.test_roc_auc_ci_low:.4f}, {audit.test_roc_auc_ci_high:.4f}] | "
            f"Acc={audit.test_accuracy:.1%} | F1={audit.test_f1:.4f} | "
            f"Brier={audit.test_brier:.4f} | ECE={audit.test_ece:.4f}"
        )
        print(
            f"Router Latency: p50={audit.latency_ms['p50']}ms | "
            f"p95={audit.latency_ms['p95']}ms | p99={audit.latency_ms['p99']}ms"
        )
        print("\n| Operating Point | Cache | Fast | Frontier | Complex Miss (FNR) | Quality Retention | $/1k Req | Cost Reduction |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in pareto:
            print(
                f"| {p.label} | {p.cache_hit_rate:.0%} | {p.fast_rate:.1%} | {p.frontier_rate:.1%} | "
                f"{p.complex_miss_rate:.1%} | {p.quality_retention_pct:.1f}% | ${p.cost_per_1k_usd:.2f} | -{p.cost_reduction_pct:.1f}% |"
            )
        print("\nGenerated charts:", ", ".join(str(f) for f in figs))
        return 0

    if args.command == "audit-cascade":
        rep = evaluate_cascading_router(
            raw_dir=args.raw_dir,
            report_out=args.report_out,
            fig_out=args.fig_out,
        )
        print(
            f"2-Stage Cascade Eval (n={rep.test_size}, escalated={rep.escalated_count} / {rep.escalation_rate:.1%}): "
            f"Stage-1 AUC={rep.stage1_auc:.4f} -> Cascade AUC={rep.cascade_auc:.4f} | "
            f"Acc: {rep.stage1_acc:.1%} -> {rep.cascade_acc:.1%} | "
            f"Uncertain-Band Acc: {rep.uncertain_zone_stage1_acc:.1%} -> {rep.uncertain_zone_cascade_acc:.1%} | "
            f"Latency p50={rep.cascade_p50_ms}ms, p95={rep.cascade_p95_ms}ms"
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
