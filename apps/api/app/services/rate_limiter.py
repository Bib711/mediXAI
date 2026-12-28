"""In-memory sliding-window rate limiter for sensitive admin operations."""
from collections import deque
import threading
import time


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, *, max_attempts: int, window_seconds: float) -> None:
        self._max_attempts = max_attempts
        self._window_seconds = window_seconds
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Record an attempt for ``key`` and return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._events.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_attempts:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded attempts (intended for isolated test suites)."""
        with self._lock:
            self._events.clear()


# Protect password reset endpoint against excessive attempts per admin and per target user.
admin_password_reset_limiter = SlidingWindowRateLimiter(
    max_attempts=10, window_seconds=60.0
)
target_password_reset_limiter = SlidingWindowRateLimiter(
    max_attempts=5, window_seconds=60.0
)


def reset_password_rate_limiters() -> None:
    """Clear password reset rate limit buckets (used in tests)."""
    admin_password_reset_limiter.reset()
    target_password_reset_limiter.reset()
