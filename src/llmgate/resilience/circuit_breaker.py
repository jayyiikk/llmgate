from __future__ import annotations

import time

from llmgate.domain.models import CircuitSnapshot, CircuitState


class CircuitBreaker:
    """Per-provider CLOSED -> OPEN -> HALF_OPEN circuit breaker."""

    def __init__(
        self,
        provider: str,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.provider = provider
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float = 0.0
        self._last_error: str | None = None

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._opened_at >= self.recovery_timeout_s:
                self._state = CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> bool:
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        self._failures = 0
        self._last_error = None
        self._state = CircuitState.CLOSED

    def record_failure(self, error: str) -> None:
        self._failures += 1
        self._last_error = error
        if self._failures >= self.failure_threshold or self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()

    def reset(self) -> None:
        self.record_success()

    def snapshot(self) -> CircuitSnapshot:
        return CircuitSnapshot(
            provider=self.provider,
            state=self.state,
            failure_count=self._failures,
            failure_threshold=self.failure_threshold,
            recovery_timeout_s=self.recovery_timeout_s,
            last_error=self._last_error,
        )
