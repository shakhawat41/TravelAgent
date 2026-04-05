"""Unit tests for session_consumer and helpers."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from travel_planner.models.session_models import SessionRecord
from travel_planner.services.session_consumer import (
    _write_record,
    _write_with_retry,
    session_consumer,
)


def _make_record(**overrides) -> SessionRecord:
    defaults = dict(
        session_id="cons-test-1",
        request_json={"budget": 5000},
        response_json={"status": "success"},
        elapsed_seconds=2.0,
    )
    defaults.update(overrides)
    return SessionRecord(**defaults)


class TestWriteRecord:
    async def test_calls_execute(self):
        pool = AsyncMock()
        pool.execute = AsyncMock(return_value="INSERT 0 1")
        record = _make_record()
        await _write_record(pool, record)
        pool.execute.assert_awaited_once()
        # First positional arg is the SQL
        call_args = pool.execute.call_args[0]
        assert "INSERT INTO session_records" in call_args[0]
        assert call_args[1] == record.session_id


class TestWriteWithRetry:
    async def test_success_on_first_try(self):
        pool = AsyncMock()
        pool.execute = AsyncMock(return_value="INSERT 0 1")
        record = _make_record()
        await _write_with_retry(pool, record)
        assert pool.execute.await_count == 1

    @patch("travel_planner.services.session_consumer.asyncio.sleep", new_callable=AsyncMock)
    async def test_retries_on_failure(self, mock_sleep):
        pool = AsyncMock()
        pool.execute = AsyncMock(
            side_effect=[Exception("db error"), Exception("db error"), "INSERT 0 1"]
        )
        record = _make_record()
        await _write_with_retry(pool, record)
        assert pool.execute.await_count == 3
        assert mock_sleep.await_count == 2

    @patch("travel_planner.services.session_consumer.asyncio.sleep", new_callable=AsyncMock)
    async def test_exhausts_retries(self, mock_sleep):
        pool = AsyncMock()
        pool.execute = AsyncMock(side_effect=Exception("persistent failure"))
        record = _make_record()
        # Should not raise — just logs
        await _write_with_retry(pool, record)
        assert pool.execute.await_count == 3


def _make_pubsub(messages):
    """Create a mock pubsub that yields *messages* from listen()."""
    pubsub = AsyncMock()
    pubsub.subscribe = AsyncMock()
    pubsub.unsubscribe = AsyncMock()

    async def _listen():
        for m in messages:
            yield m

    pubsub.listen = _listen
    return pubsub


def _make_redis_client(pubsub):
    """Create a mock redis client whose .pubsub() returns *pubsub* synchronously."""
    redis_client = MagicMock()
    redis_client.pubsub.return_value = pubsub
    return redis_client


class TestSessionConsumer:
    async def test_processes_valid_message(self):
        record = _make_record(session_id="consumer-msg")
        payload = record.model_dump_json()

        messages = [
            {"type": "subscribe", "data": None},
            {"type": "message", "data": payload},
        ]

        pubsub = _make_pubsub(messages)
        redis_client = _make_redis_client(pubsub)

        db_pool = AsyncMock()
        db_pool.execute = AsyncMock(return_value="INSERT 0 1")

        await session_consumer(redis_client, db_pool)
        db_pool.execute.assert_awaited_once()

    async def test_skips_non_message_types(self):
        messages = [
            {"type": "subscribe", "data": None},
            {"type": "pong", "data": None},
        ]

        pubsub = _make_pubsub(messages)
        redis_client = _make_redis_client(pubsub)

        db_pool = AsyncMock()
        db_pool.execute = AsyncMock()

        await session_consumer(redis_client, db_pool)
        db_pool.execute.assert_not_awaited()
