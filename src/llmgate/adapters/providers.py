from __future__ import annotations

import os
import time
from typing import Protocol

import httpx

from llmgate.domain.models import ProviderResult, Tier

# USD per 1M tokens: (input_usd, output_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "ollama/llama3.1": (0.00, 0.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    key = model.lower().strip()
    if key.startswith("ollama/"):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, (0.15, 0.60))
    return round((prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate, 6)


class LLMProvider(Protocol):
    model: str
    tier: Tier

    async def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 512) -> ProviderResult:
        ...


class SimulatedProvider:
    """Deterministic provider with realistic latency, token, quality, and fault profiles."""

    def __init__(self, model: str, tier: Tier, fail_next: int = 0) -> None:
        self.model = model
        self.tier = tier
        self.fail_next = fail_next

    async def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 512) -> ProviderResult:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError(f"HTTP 429 rate limit exceeded on {self.model}")

        words = max(4, len(prompt.split()))
        prompt_tokens = int(words * 1.4) + 60
        is_hard = any(
            kw in prompt.lower()
            for kw in ("architect", "distributed", "prove", "optimize", "security audit", "```", "dynamic programming", "deadlock", "sharding", "root cause")
        )

        if self.tier == Tier.FRONTIER:
            completion_tokens = 260 if is_hard else 140
            latency_ms = 680.0 if is_hard else 440.0
            quality = 0.98 if is_hard else 0.99
            content = f"[{self.model} · frontier] Detailed, verified answer for: {prompt[:90]}"
        else:
            completion_tokens = 150 if is_hard else 95
            latency_ms = 145.0 if is_hard else 92.0
            quality = 0.72 if is_hard else 0.97
            content = f"[{self.model} · fast] Concise answer for: {prompt[:90]}"

        return ProviderResult(
            content=content,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            quality_score=quality,
        )


class GeminiProvider:
    """Async Google AI Studio Gemini REST provider (free tier compatible)."""

    def __init__(self, model: str, tier: Tier, api_key: str | None = None) -> None:
        self.model = model
        self.tier = tier
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiProvider")

    async def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 512) -> ProviderResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                json={
                    "contents": [{"parts": [{"text": full_prompt}]}],
                    "generationConfig": {"maxOutputTokens": max_tokens},
                },
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata") or {}
        return ProviderResult(
            content=text,
            model=self.model,
            prompt_tokens=int(usage.get("promptTokenCount") or len(full_prompt) // 4),
            completion_tokens=int(usage.get("candidatesTokenCount") or len(text) // 4),
            latency_ms=latency_ms,
        )


class OllamaProvider:
    """Async local Ollama provider ($0.00 API cost)."""

    def __init__(self, model: str = "llama3.1", tier: Tier = Tier.FAST, base_url: str | None = None) -> None:
        self.model = f"ollama/{model}" if not model.startswith("ollama/") else model
        self._raw_model = model.removeprefix("ollama/")
        self.tier = tier
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    async def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 512) -> ProviderResult:
        full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": self._raw_model, "prompt": full_prompt, "stream": False},
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = str(data.get("response", ""))
        return ProviderResult(
            content=text,
            model=self.model,
            prompt_tokens=int(data.get("prompt_eval_count") or len(full_prompt) // 4),
            completion_tokens=int(data.get("eval_count") or len(text) // 4),
            latency_ms=latency_ms,
        )


class OpenAICompatProvider:
    """Async OpenAI-compatible provider (OpenAI, Groq, Together, DeepSeek, vLLM)."""

    def __init__(
        self,
        model: str,
        tier: Tier,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.tier = tier
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatProvider")

    async def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 512) -> ProviderResult:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "max_tokens": max_tokens},
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        return ProviderResult(
            content=text,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens") or len(prompt) // 4),
            completion_tokens=int(usage.get("completion_tokens") or len(text) // 4),
            latency_ms=latency_ms,
        )
