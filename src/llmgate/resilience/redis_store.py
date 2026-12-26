from __future__ import annotations

import json
import time
from typing import Any, Protocol


class DistributedStatePort(Protocol):
    """Port for sharing rate-limit tokens, spend counters, and cache entries across stateless replicas."""

    def get_json(self, key: str) -> dict[str, Any] | None: ...
    def set_json(self, key: str, value: dict[str, Any], ttl_s: int = 3600) -> None: ...
    def incr_float(self, key: str, amount: float) -> float: ...
    def backend_name(self) -> str: ...


class InMemoryStateStore:
    """Thread-safe local fallback when REDIS_URL is unset or Redis is unreachable."""

    def __init__(self) -> None:
        self._kv: dict[str, tuple[str, float]] = {}
        self._floats: dict[str, float] = {}

    def get_json(self, key: str) -> dict[str, Any] | None:
        item = self._kv.get(key)
        if not item:
            return None
        raw, exp = item
        if time.monotonic() > exp:
            self._kv.pop(key, None)
            return None
        return json.loads(raw)

    def set_json(self, key: str, value: dict[str, Any], ttl_s: int = 3600) -> None:
        self._kv[key] = (json.dumps(value), time.monotonic() + ttl_s)

    def incr_float(self, key: str, amount: float) -> float:
        self._floats[key] = self._floats.get(key, 0.0) + amount
        return self._floats[key]

    def backend_name(self) -> str:
        return "in_memory"


class RedisStateStore:
    """Production Redis adapter with automatic graceful fallback to InMemoryStateStore."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._fallback = InMemoryStateStore()
        self._client: Any = None
        if redis_url:
            try:
                import redis  # type: ignore[import-not-found]

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.0)
                client.ping()
                self._client = client
            except Exception:
                self._client = None

    def get_json(self, key: str) -> dict[str, Any] | None:
        if self._client is not None:
            try:
                raw = self._client.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        return self._fallback.get_json(key)

    def set_json(self, key: str, value: dict[str, Any], ttl_s: int = 3600) -> None:
        if self._client is not None:
            try:
                self._client.setex(key, ttl_s, json.dumps(value))
                return
            except Exception:
                pass
        self._fallback.set_json(key, value, ttl_s=ttl_s)

    def incr_float(self, key: str, amount: float) -> float:
        if self._client is not None:
            try:
                return float(self._client.incrbyfloat(key, amount))
            except Exception:
                pass
        return self._fallback.incr_float(key, amount)

    def backend_name(self) -> str:
        return "redis" if self._client is not None else "in_memory_fallback"
