from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from llmgate.adapters.providers import (
    GeminiProvider,
    LLMProvider,
    OllamaProvider,
    OpenAICompatProvider,
    SimulatedProvider,
)
from llmgate.benchmarks.loadtest import run_load_test
from llmgate.benchmarks.workload import WORKLOAD_60, run_pareto_benchmark
from llmgate.domain.models import CompletionRequest, Tier
from llmgate.gateway.pipeline import LLMGateway
from llmgate.resilience.rate_limit import BudgetExceeded, RateLimitExceeded

UI_HTML_PATH = Path(__file__).with_name("ui.html")
DIST_DIR = Path(__file__).with_name("dist")


def _build_providers(mode: str) -> tuple[LLMProvider, LLMProvider]:
    if mode == "gemini":
        return (
            GeminiProvider("gemini-2.0-flash", Tier.FAST),
            GeminiProvider("gemini-2.5-pro", Tier.FRONTIER),
        )
    if mode == "openai":
        return (
            OpenAICompatProvider("gpt-4o-mini", Tier.FAST),
            OpenAICompatProvider("gpt-4o", Tier.FRONTIER),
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


def _extract_api_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()[:32] or "default"
    return request.headers.get("x-api-key", "default")[:32] or "default"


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
            sample = WORKLOAD_60[:10] + WORKLOAD_60[24:31] + WORKLOAD_60[42:49]
            for prompt in sample:
                await gw.complete(CompletionRequest(prompt=prompt))
        yield

    async def index(_: Request) -> HTMLResponse:
        built_index = DIST_DIR / "index.html"
        if built_index.exists():
            return HTMLResponse(built_index.read_text(encoding="utf-8"))
        return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))

    async def health(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "mode": mode,
                "embedder": gw.cache.embedder.name,
                "router_metrics": asdict(gw.router.metrics),
                "cache_entries": gw.cache.count(),
                "breakers": [b.model_dump() for b in gw.circuit_snapshots()],
            }
        )

    async def prometheus_metrics(_: Request) -> PlainTextResponse:
        return PlainTextResponse(
            gw.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    async def get_metrics(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "metrics": gw.telemetry.metrics(),
                "cache_entries": gw.cache.count(),
                "embedder": gw.cache.embedder.name,
                "router_metrics": asdict(gw.router.metrics),
                "tenants": gw.tenant_guard.snapshot(),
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

    async def trigger_loadtest(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        total = min(500, int(body.get("requests", 200)))
        conc = min(50, int(body.get("concurrency", 20)))
        res = await run_load_test(total_requests=total, concurrency=conc, db_path=db_path.parent / "loadtest_ui.db")
        return JSONResponse(res)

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
                CompletionRequest(prompt=prompt, force_tier=force_tier, bypass_cache=bypass_cache),
                api_key=_extract_api_key(request),
            )
            return JSONResponse(resp.model_dump())
        except RateLimitExceeded as exc:
            return JSONResponse({"error": str(exc)}, status_code=429, headers={"Retry-After": str(int(exc.retry_after_s) + 1)})
        except BudgetExceeded as exc:
            return JSONResponse({"error": str(exc)}, status_code=402)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    async def openai_chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        """OpenAI-compatible /v1/chat/completions supporting both JSON and SSE stream: true."""
        body = await request.json()
        messages = body.get("messages") or []
        system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
        user_parts = [m.get("content", "") for m in messages if m.get("role") == "user"]
        prompt = "\n".join(str(p) for p in user_parts).strip()
        if not prompt:
            return JSONResponse({"error": {"message": "No user message provided"}}, status_code=400)

        bypass_cache = request.headers.get("x-llmgate-bypass-cache", "").lower() == "true"
        stream = bool(body.get("stream", False))
        api_key = _extract_api_key(request)

        try:
            resp = await gw.complete(
                CompletionRequest(
                    prompt=prompt,
                    system_prompt="\n".join(str(s) for s in system_parts),
                    bypass_cache=bypass_cache,
                    max_tokens=int(body.get("max_tokens", 512)),
                ),
                api_key=api_key,
            )
        except RateLimitExceeded as exc:
            return JSONResponse(
                {"error": {"message": str(exc), "type": "rate_limit_error"}},
                status_code=429,
                headers={"Retry-After": str(int(exc.retry_after_s) + 1)},
            )
        except BudgetExceeded as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "budget_exceeded"}}, status_code=402)
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=503)

        if stream:
            async def _sse_gen() -> AsyncIterator[str]:
                created = int(time.time())
                words = resp.content.split(" ")
                for i, word in enumerate(words):
                    token = word if i == 0 else " " + word
                    chunk = {
                        "id": f"chatcmpl-{resp.request_id}",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": resp.model,
                        "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    await asyncio.sleep(0)
                final_chunk = {
                    "id": f"chatcmpl-{resp.request_id}",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "x_llmgate": {"tier": resp.tier.value, "cache_hit": resp.cache_hit, "cost_usd": resp.cost_usd},
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_gen(), media_type="text/event-stream")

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

    async def get_config(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "frontier_threshold": gw.router.frontier_threshold,
                "similarity_threshold": gw.cache.similarity_threshold,
                "max_cache_entries": gw.cache.max_entries,
                "fast_model": gw.fast_provider.model,
                "frontier_model": gw.frontier_provider.model,
            }
        )

    async def patch_config(request: Request) -> JSONResponse:
        body = await request.json()
        if "frontier_threshold" in body:
            val = float(body["frontier_threshold"])
            if not 0.05 <= val <= 0.95:
                return JSONResponse({"error": "frontier_threshold must be between 0.05 and 0.95"}, status_code=400)
            gw.router.frontier_threshold = round(val, 3)
        if "similarity_threshold" in body:
            val = float(body["similarity_threshold"])
            if not 0.50 <= val <= 0.99:
                return JSONResponse({"error": "similarity_threshold must be between 0.50 and 0.99"}, status_code=400)
            gw.cache.similarity_threshold = round(val, 3)
        return await get_config(request)

    class GatewayHeadersMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next: Any) -> Any:
            t0 = time.perf_counter()
            req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-LLMGate-Proxy-Ms"] = f"{(time.perf_counter() - t0) * 1000.0:.2f}"
            return response

    routes: list[Route | Mount] = [
        Route("/", index),
        Route("/metrics", prometheus_metrics),
        Route("/api/health", health),
        Route("/api/config", get_config, methods=["GET"]),
        Route("/api/config", patch_config, methods=["PATCH"]),
        Route("/api/metrics", get_metrics),
        Route("/api/logs", get_logs),
        Route("/api/benchmark", get_benchmark),
        Route("/api/loadtest", trigger_loadtest, methods=["POST"]),
        Route("/api/complete", complete_playground, methods=["POST"]),
        Route("/api/fault", inject_fault, methods=["POST"]),
        Route("/api/reset-breakers", reset_breakers, methods=["POST"]),
        Route("/v1/chat/completions", openai_chat_completions, methods=["POST"]),
    ]
    assets_dir = DIST_DIR / "assets"
    if assets_dir.exists():
        routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="assets"))
    middleware = [
        Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
        Middleware(GatewayHeadersMiddleware),
    ]
    return Starlette(routes=routes, lifespan=lifespan, middleware=middleware)
