"""Redis-backed cache service with graceful failure handling."""

import logging
from typing import Optional

import redis
import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


class CacheService:
    """Async Redis cache with TTL-based expiry.

    All operations handle Redis connection failures gracefully —
    the system continues to work without caching when Redis is unavailable.
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        self._redis: aioredis.Redis = aioredis.from_url(
            redis_url, decode_responses=True
        )

    async def get(self, key: str) -> Optional[str]:
        """Return the cached value for *key*, or ``None`` on miss / error."""
        try:
            return await self._redis.get(key)
        except redis.RedisError as exc:
            logger.warning("Cache GET failed for key=%s: %s", key, exc)
            return None

    async def set(self, key: str, value: str, ttl: int = 3600) -> None:
        """Store *value* under *key* with a TTL (seconds)."""
        try:
            await self._redis.set(key, value, ex=ttl)
        except redis.RedisError as exc:
            logger.warning("Cache SET failed for key=%s: %s", key, exc)

    async def delete(self, key: str) -> None:
        """Remove *key* from the cache."""
        try:
            await self._redis.delete(key)
        except redis.RedisError as exc:
            logger.warning("Cache DELETE failed for key=%s: %s", key, exc)

    async def ping(self) -> bool:
        """Return ``True`` if Redis is reachable."""
        try:
            return await self._redis.ping()
        except redis.RedisError as exc:
            logger.warning("Cache PING failed: %s", exc)
            return False
