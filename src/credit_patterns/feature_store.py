"""Phase 4 · Lightweight thread-safe online Feature Store with TTL eviction.

Supports low-latency feature enrichment by `applicant_id` while preventing training-serving
skew alongside `Pattern 21` (`CreditPatternFeatureBuilder`).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict


class InMemoryFeatureStore:
    """Thread-safe LRU + TTL online feature store keyed by entity (`applicant_id`)."""

    def __init__(self, max_items: int = 10_000, ttl_seconds: float = 3600.0) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, dict[str, object]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def put(self, entity_id: str, features: dict[str, object]) -> None:
        """Upsert entity features with monotonic expiration timestamp."""
        now = time.monotonic()
        with self._lock:
            if entity_id in self._store:
                self._store.move_to_end(entity_id)
            self._store[entity_id] = (now + self.ttl_seconds, dict(features))
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def get(self, entity_id: str) -> dict[str, object] | None:
        """Fetch non-expired entity features or return None on miss/expiry."""
        now = time.monotonic()
        with self._lock:
            item = self._store.get(entity_id)
            if item is None:
                self.misses += 1
                return None
            expires_at, feats = item
            if now >= expires_at:
                del self._store[entity_id]
                self.misses += 1
                return None
            self._store.move_to_end(entity_id)
            self.hits += 1
            return dict(feats)

    def stats(self) -> dict[str, int | float]:
        """Return cache occupancy and hit ratio for observability."""
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }
