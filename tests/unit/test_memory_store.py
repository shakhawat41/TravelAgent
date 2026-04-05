"""Unit tests for MemoryStore."""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from platform.memory_store import MemoryStore, _estimate_token_count
from platform.models import MemoryEntry, MemoryRole, MemoryType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(
    agent_id: str = "agent-1",
    session_id: str = "sess-1",
    role: MemoryRole = MemoryRole.USER,
    content: str = "hello",
    memory_type: MemoryType = MemoryType.SHORT_TERM,
    token_count: int = 5,
    timestamp: datetime | None = None,
) -> MemoryEntry:
    return MemoryEntry(
        agent_id=agent_id,
        session_id=session_id,
        role=role,
        content=content,
        memory_type=memory_type,
        token_count=token_count,
        timestamp=timestamp or datetime.now(timezone.utc),
    )


def _make_pool() -> MagicMock:
    """Create a mock asyncpg pool with an acquire context manager."""
    pool = MagicMock()
    conn = AsyncMock()
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = ctx
    return pool, conn


def _make_pool_with_transaction() -> tuple:
    """Create a mock pool whose connection also supports transaction().

    asyncpg's ``conn.transaction()`` is a *synchronous* call that returns an
    async context manager, so we use ``MagicMock`` for the method and an
    ``AsyncMock`` for the context manager it returns.
    """
    pool, conn = _make_pool()
    tx_ctx = AsyncMock()
    tx_ctx.__aenter__ = AsyncMock()
    tx_ctx.__aexit__ = AsyncMock(return_value=False)
    # transaction() is a regular (non-async) method returning an async CM
    conn.transaction = MagicMock(return_value=tx_ctx)
    return pool, conn


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_save_calls_insert():
    pool, conn = _make_pool()
    store = MemoryStore(pool, token_limit=4096)
    entry = _make_entry()

    await store.save(entry)

    conn.execute.assert_awaited_once()
    sql = conn.execute.call_args[0][0]
    assert "INSERT INTO memory_entries" in sql


@pytest.mark.asyncio
async def test_load_history_empty():
    pool, conn = _make_pool()
    conn.fetch.return_value = []
    store = MemoryStore(pool, token_limit=4096)

    result = await store.load_history("agent-1", "sess-1")

    assert result == []
    conn.fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_load_history_returns_entries():
    pool, conn = _make_pool()
    ts = datetime.now(timezone.utc)
    conn.fetch.return_value = [
        {
            "agent_id": "a1",
            "session_id": "s1",
            "role": "user",
            "content": "hi",
            "timestamp": ts,
            "memory_type": "short_term",
            "token_count": 2,
        },
    ]
    store = MemoryStore(pool, token_limit=4096)

    result = await store.load_history("a1", "s1")

    assert len(result) == 1
    assert result[0].agent_id == "a1"
    assert result[0].role == MemoryRole.USER
    assert result[0].content == "hi"
    assert result[0].memory_type == MemoryType.SHORT_TERM


@pytest.mark.asyncio
async def test_load_history_query_filters_agent_and_session():
    pool, conn = _make_pool()
    conn.fetch.return_value = []
    store = MemoryStore(pool, token_limit=4096)

    await store.load_history("agent-x", "sess-y")

    args = conn.fetch.call_args[0]
    assert args[1] == "agent-x"
    assert args[2] == "sess-y"


@pytest.mark.asyncio
async def test_summarize_if_needed_no_op_under_limit():
    pool, conn = _make_pool()
    conn.fetchval.return_value = 100
    store = MemoryStore(pool, token_limit=4096)

    await store.summarize_if_needed("a1", "s1")

    # Should only query total, no fetch/delete
    conn.fetchval.assert_awaited_once()
    conn.fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_summarize_if_needed_replaces_older_entries():
    pool, conn = _make_pool_with_transaction()
    conn.fetchval.return_value = 500  # exceeds limit of 200

    # keep_budget = 200 // 2 = 100
    # newest (id=2, 50 tokens) fits in budget, oldest (id=1, 400 tokens) doesn't
    conn.fetch.return_value = [
        {"id": 2, "content": "recent msg", "token_count": 50},
        {"id": 1, "content": "old msg", "token_count": 400},
    ]
    store = MemoryStore(pool, token_limit=200)

    await store.summarize_if_needed("a1", "s1")

    # Should have called execute twice inside transaction: DELETE + INSERT
    assert conn.execute.await_count == 2
    delete_call = conn.execute.call_args_list[0]
    assert "DELETE" in delete_call[0][0]
    insert_call = conn.execute.call_args_list[1]
    assert "INSERT" in insert_call[0][0]


@pytest.mark.asyncio
async def test_delete_agent_memory():
    pool, conn = _make_pool()
    store = MemoryStore(pool, token_limit=4096)

    await store.delete_agent_memory("agent-1")

    conn.execute.assert_awaited_once()
    sql = conn.execute.call_args[0][0]
    assert "DELETE FROM memory_entries" in sql
    assert conn.execute.call_args[0][1] == "agent-1"


@pytest.mark.asyncio
async def test_delete_nonexistent_agent_no_error():
    """Deleting memory for an agent with no entries should not raise."""
    pool, conn = _make_pool()
    store = MemoryStore(pool, token_limit=4096)

    # Should complete without error even if no rows matched
    await store.delete_agent_memory("nonexistent-agent")
    conn.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_summarize_summary_token_count_is_estimated():
    """The summary entry's token_count should be estimated from its text, not
    copied from the sum of the old entries."""
    pool, conn = _make_pool_with_transaction()
    conn.fetchval.return_value = 10000  # way over limit

    conn.fetch.return_value = [
        {"id": 3, "content": "newest", "token_count": 10},
        {"id": 2, "content": "middle entry", "token_count": 5000},
        {"id": 1, "content": "oldest entry", "token_count": 5000},
    ]
    store = MemoryStore(pool, token_limit=200)

    await store.summarize_if_needed("a1", "s1")

    # The INSERT call is the second execute; grab the token_count arg (position 6, 0-indexed)
    insert_call = conn.execute.call_args_list[1]
    inserted_token_count = insert_call[0][7]  # 8th positional arg
    # The summary text is short — it should NOT be 10000
    assert inserted_token_count <= 200


def test_estimate_token_count_basic():
    assert _estimate_token_count("hello world") == 2


def test_estimate_token_count_empty():
    assert _estimate_token_count("") >= 1  # minimum 1
