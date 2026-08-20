"""A small per-client rate limit for the generation endpoints.

Every /ask costs a language model call - seconds of CPU locally, money on a
hosted provider - so an unprotected endpoint is both a denial-of-service target
and a bill. A token bucket in process memory is the right size for this: it
needs no Redis, no coordination and no configuration, and a single instance is
what this project deploys as.

Its limits are honest ones. Memory-only state resets on restart and is not
shared between replicas, so this throttles casual abuse rather than a
determined attacker. Anything stronger belongs at the proxy or gateway, not in
the application.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from src import config


@dataclass
class _Bucket:
    tokens: float
    updated: float


@dataclass
class TokenBucket:
    """Allows `rate` requests per second with bursts up to `capacity`."""

    rate: float
    capacity: int
    _buckets: dict[str, _Bucket] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def allow(self, key: str) -> tuple[bool, float]:
        """Consume a token for `key`. Returns (allowed, seconds to wait)."""
        now = time.monotonic()

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self.capacity, updated=now)
                self._buckets[key] = bucket

            elapsed = now - bucket.updated
            bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.rate)
            bucket.updated = now

            if bucket.tokens >= 1:
                bucket.tokens -= 1
                return True, 0.0

            # Buckets for clients that stopped calling are dropped once the map
            # grows, so a stream of unique addresses cannot exhaust memory.
            if len(self._buckets) > 10_000:
                cutoff = now - 3600
                self._buckets = {k: v for k, v in self._buckets.items() if v.updated > cutoff}

            # A rate of zero means "never refill", which is a valid way to
            # configure a hard cap and must not divide by zero.
            wait = (1 - bucket.tokens) / self.rate if self.rate > 0 else float("inf")
            return False, wait


limiter = TokenBucket(rate=config.RATE_LIMIT_PER_MINUTE / 60, capacity=config.RATE_LIMIT_BURST)


def client_key(request) -> str:
    """Identify the caller.

    Behind a proxy the socket address is the proxy's, so the forwarded header
    is preferred - and only its first entry, since the rest can be set by the
    client and trusted headers are how rate limits get bypassed.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
