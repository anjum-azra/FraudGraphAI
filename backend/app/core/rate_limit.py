"""In-memory sliding-window rate limiter for API and authentication protection."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of a single rate-limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> RateLimitResult:
        """Record a hit for `key` if allowed and return remaining quota metadata."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                reset_in = max(1, int(self.window_seconds - (now - oldest)) + 1)
                return RateLimitResult(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    reset_seconds=reset_in,
                )

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            oldest = bucket[0]
            reset_in = max(1, int(self.window_seconds - (now - oldest)) + 1)
            return RateLimitResult(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                reset_seconds=reset_in,
            )

    def reset(self) -> None:
        """Clear all stored rate-limit buckets (used in tests)."""
        with self._lock:
            self._buckets.clear()

