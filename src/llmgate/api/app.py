from __future__ import annotations

from contextlib import asynccontextmanager
import time
from pathlib import Path
from typing import Any, AsyncIterator

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from llmgate.adapters.providers import GeminiProvider, LLMProvider, OllamaProvider, SimulatedProvider
from llmgate.benchmarks.workload import WORKLOAD_60, run_pareto_benchmark
from llmgate.domain.models import CompletionRequest, Tier
from llmgate.gateway.pipeline import LLMGateway

UI_HTML_PATH = Path(__file__).with_name("ui.html")


def _build_providers(mode: str) -> tuple[LLMProvider, LLMProvider]:
    if mode == "gemini":
        return (
            GeminiProvider("gemini-2.0-flash", Tier.FAST),
            GeminiProvider("gemini-2.5-pro", Tier.FRONTIER),
        )
    if mode == "ollama":
        return (
            OllamaProvider("llama3.1", Tier.FAST),
            SimulatedProvider("gemini-2.5-pro", Tier.FRONTIER),
        )
    return (
        SimulatedProvider("gemini-2.0-flash", Tier.FAST),
        SimulatedProvider("gemini-2.5-pro", Tier.FRONTIER),
    )


def create_app(
    db_path: Path = Path("data/llmgate.db"),
    mode: str = "mock",
    seed_demo: bool = True,
) -> Starlette:
    fast_p, frontier_p = _build_providers(mode)
    gw = LLMGateway(fast_provider=fast_p, frontier_provider=frontier_p, db_path=db_path)
    benchmark_cache: dict[str, Any] = {"results": None}

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        if seed_demo and gw.telemetry.metrics()["total_requests"] == 0:
            # Seed 24 representative requests so Control Plane shows live routing + cache hits immediately
            sample = WORKLOAD_60[:10] + WORKLOAD_60[24:31] + WORKLOAD_60[42:49]
            for prompt in sample:
                await gw.complete(CompletionRequest(prompt=prompt))
        yield

    async def index(_: Request) -> HTMLResponse:
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    async def health(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "mode": mode,
                "cache_entries": gw.cache.count(),
                "breakers": [b.model_dump() for b in gw.circuit_snapshots()],
            }
        )

    async def get_metrics(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "metrics": gw.telemetry.metrics(),
                "cache_entries": gw.cache.count(),
                "breakers": [b.model_dump() for b in gw.circuit_snapshots()],
            }
        )

    async def get_logs(request: Request) -> JSONResponse:
        tier = request.query_params.get("tier") or None
        limit = int(request.query_params.get("limit", "50"))
        logs = gw.telemetry.recent_logs(limit=limit, tier=tier)
        return JSONResponse({"logs": [log.model_dump() for log in logs]})

    async def get_benchmark(_: Request) -> JSONResponse:
        if benchmark_cache["results"] is None:
            summaries = await run_pareto_benchmark(db_path.parent / "bench_tmp")
            benchmark_cache["results"] = [s.model_dump() for s in summaries]
        return JSONResponse({"benchmarks": benchmark_cache["results"]})

    async def complete_playground(request: Request) -> JSONResponse:
        body = await request.json()
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            return JSONResponse({"error": "prompt is required"}, status_code=400)
        force_raw = body.get("force_tier")
        force_tier = Tier(force_raw) if force_raw in ("fast", "frontier") else None
        bypass_cache = bool(body.get("bypass_cache", False))
        try:
            resp = await gw.complete(
                CompletionRequest(prompt=prompt, force_tier=force_tier, bypass_cache=bypass_cache)
            )
            return JSONResponse(resp.model_dump())
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    async def openai_chat_completions(request: Request) -> JSONResponse:
        """OpenAI-compatible /v1/chat/completions endpoint."""
        body = await request.json()
        messages = body.get("messages") or []
        system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
        user_parts = [m.get("content", "") for m in messages if m.get("role") == "user"]
        prompt = "\n".join(str(p) for p in user_parts).strip()
        if not prompt:
            return JSONResponse({"error": {"message": "No user message provided"}}, status_code=400)

        bypass_cache = request.headers.get("x-llmgate-bypass-cache", "").lower() == "true"
        try:
            resp = await gw.complete(
                CompletionRequest(
                    prompt=prompt,
                    system_prompt="\n".join(str(s) for s in system_parts),
                    bypass_cache=bypass_cache,
                    max_tokens=int(body.get("max_tokens", 512)),
                )
            )
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=503)

        return JSONResponse(
            {
                "id": f"chatcmpl-{resp.request_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": resp.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": resp.content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.prompt_tokens + resp.completion_tokens,
                },
                "x_llmgate": {
                    "tier": resp.tier.value,
                    "cache_hit": resp.cache_hit,
                    "cache_similarity": resp.cache_similarity,
                    "fallback_used": resp.fallback_used,
                    "complexity_score": resp.complexity_score,
                    "cost_usd": resp.cost_usd,
                    "savings_usd": resp.savings_usd,
                    "latency_ms": resp.latency_ms,
                },
            }
        )

    async def inject_fault(request: Request) -> JSONResponse:
        body = await request.json()
        target = str(body.get("tier", "fast"))
        provider = gw.frontier_provider if target == "frontier" else gw.fast_provider
        if isinstance(provider, SimulatedProvider):
            provider.fail_next = int(body.get("failures", 3))
            return JSONResponse({"ok": True, "tier": target, "fail_next": provider.fail_next})
        return JSONResponse({"error": "Fault injection is only available in mock mode"}, status_code=400)

    async def reset_breakers(_: Request) -> JSONResponse:
        for b in gw.breakers.values():
            b.reset()
        for p in (gw.fast_provider, gw.frontier_provider):
            if isinstance(p, SimulatedProvider):
                p.fail_next = 0
        return JSONResponse({"ok": True, "breakers": [b.model_dump() for b in gw.circuit_snapshots()]})

    routes = [
        Route("/", index),
        Route("/api/health", health),
        Route("/api/metrics", get_metrics),
        Route("/api/logs", get_logs),
        Route("/api/benchmark", get_benchmark),
        Route("/api/complete", complete_playground, methods=["POST"]),
        Route("/api/fault", inject_fault, methods=["POST"]),
        Route("/api/reset-breakers", reset_breakers, methods=["POST"]),
        Route("/v1/chat/completions", openai_chat_completions, methods=["POST"]),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
