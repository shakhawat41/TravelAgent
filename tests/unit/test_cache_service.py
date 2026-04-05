"""Unit tests for CacheService (mocked Redis — no running instance required)."""

from unittest.mock import AsyncMock, patch

import pytest
import redis

from travel_planner.services.cache_service import CacheService


@pytest.fixture
def cache() -> CacheService:
    """Return a CacheService whose internal Redis client is mocked."""
    svc = CacheService.__new__(CacheService)
    svc._redis = AsyncMock()
    return svc


# ── GET ──────────────────────────────────────────────────────────────────

async def test_get_returns_value(cache: CacheService) -> None:
    cache._redis.get.return_value = "cached-value"
    result = await cache.get("key1")
    assert result == "cached-value"
    cache._redis.get.assert_awaited_once_with("key1")


async def test_get_returns_none_on_miss(cache: CacheService) -> None:
    cache._redis.get.return_value = None
    assert await cache.get("missing") is None


async def test_get_returns_none_on_redis_error(cache: CacheService) -> None:
    cache._redis.get.side_effect = redis.RedisError("connection lost")
    result = await cache.get("key1")
    assert result is None


# ── SET ──────────────────────────────────────────────────────────────────

async def test_set_stores_with_default_ttl(cache: CacheService) -> None:
    await cache.set("k", "v")
    cache._redis.set.assert_awaited_once_with("k", "v", ex=3600)


async def test_set_stores_with_custom_ttl(cache: CacheService) -> None:
    await cache.set("k", "v", ttl=60)
    cache._redis.set.assert_awaited_once_with("k", "v", ex=60)


async def test_set_swallows_redis_error(cache: CacheService) -> None:
    cache._redis.set.side_effect = redis.RedisError("write failed")
    # Should not raise
    await cache.set("k", "v")


# ── DELETE ───────────────────────────────────────────────────────────────

async def test_delete_removes_key(cache: CacheService) -> None:
    await cache.delete("k")
    cache._redis.delete.assert_awaited_once_with("k")


async def test_delete_swallows_redis_error(cache: CacheService) -> None:
    cache._redis.delete.side_effect = redis.RedisError("delete failed")
    await cache.delete("k")


# ── PING ─────────────────────────────────────────────────────────────────

async def test_ping_returns_true(cache: CacheService) -> None:
    cache._redis.ping.return_value = True
    assert await cache.ping() is True


async def test_ping_returns_false_on_error(cache: CacheService) -> None:
    cache._redis.ping.side_effect = redis.RedisError("unreachable")
    assert await cache.ping() is False


# ── CONSTRUCTOR ──────────────────────────────────────────────────────────

def test_constructor_uses_provided_url() -> None:
    with patch("travel_planner.services.cache_service.aioredis.from_url") as mock_from_url:
        mock_from_url.return_value = AsyncMock()
        svc = CacheService("redis://custom:6380/1")
        mock_from_url.assert_called_once_with(
            "redis://custom:6380/1", decode_responses=True
        )
