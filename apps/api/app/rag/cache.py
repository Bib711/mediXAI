"""Thread-safe bounded TTL cache for Hybrid RAG explanations and retrievals.

Keys are derived solely from non-identifying structured model outputs, KB version,
model configuration, and sanitized clinical context — never from patient PII.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import threading
import time
from typing import Any


class ExplanationTTLCache:
    """In-memory LRU + TTL cache safe for async FastAPI threadpools."""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: int = 3600) -> None:
        self._max_entries = max(16, int(max_entries))
        self._ttl_seconds = max(0, int(ttl_seconds))
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def build_key(payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        if self._ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._items.pop(key, None)
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        if self._ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._items[key] = (expires_at, value)
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._items),
                "max_entries": self._max_entries,
                "ttl_seconds": self._ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
            }
