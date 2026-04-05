"""Unit tests for ModelRegistry."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from platform.model_registry import ModelRegistry
from platform.models import ModelRecord, ModelStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    model_name: str = "my-model",
    base_model: str = "llama3",
    dataset_ref: str = "data/train.jsonl",
    status: ModelStatus = ModelStatus.PENDING,
    created_at: datetime | None = None,
) -> ModelRecord:
    return ModelRecord(
        model_name=model_name,
        base_model=base_model,
        dataset_ref=dataset_ref,
        status=status,
        created_at=created_at or datetime.now(timezone.utc),
    )


def _make_pool() -> tuple[MagicMock, AsyncMock]:
    """Create a mock asyncpg pool with an acquire context manager."""
    pool = MagicMock()
    conn = AsyncMock()
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = ctx
    return pool, conn


# ---------------------------------------------------------------------------
# Tests — register
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_calls_insert():
    pool, conn = _make_pool()
    registry = ModelRegistry(pool)
    record = _make_record()

    await registry.register(record)

    conn.execute.assert_awaited_once()
    sql = conn.execute.call_args[0][0]
    assert "INSERT INTO model_registry" in sql


@pytest.mark.asyncio
async def test_register_passes_correct_values():
    pool, conn = _make_pool()
    registry = ModelRegistry(pool)
    record = _make_record(model_name="fine-tuned-v1", base_model="llama3")

    await registry.register(record)

    args = conn.execute.call_args[0]
    assert args[1] == "fine-tuned-v1"
    assert args[2] == "llama3"
    assert args[5] == "pending"


# ---------------------------------------------------------------------------
# Tests — list_models
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_models_empty():
    pool, conn = _make_pool()
    conn.fetch.return_value = []
    registry = ModelRegistry(pool)

    result = await registry.list_models()

    assert result == []
    conn.fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_models_returns_records():
    pool, conn = _make_pool()
    ts = datetime.now(timezone.utc)
    conn.fetch.return_value = [
        {
            "model_name": "model-a",
            "base_model": "llama3",
            "dataset_ref": "ds1.jsonl",
            "created_at": ts,
            "status": "available",
        },
        {
            "model_name": "model-b",
            "base_model": None,
            "dataset_ref": None,
            "created_at": ts,
            "status": "pending",
        },
    ]
    registry = ModelRegistry(pool)

    result = await registry.list_models()

    assert len(result) == 2
    assert result[0].model_name == "model-a"
    assert result[0].status == ModelStatus.AVAILABLE
    assert result[1].model_name == "model-b"
    assert result[1].base_model is None
    assert result[1].status == ModelStatus.PENDING


# ---------------------------------------------------------------------------
# Tests — get
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_existing_model():
    pool, conn = _make_pool()
    ts = datetime.now(timezone.utc)
    conn.fetchrow.return_value = {
        "model_name": "my-model",
        "base_model": "llama3",
        "dataset_ref": "train.jsonl",
        "created_at": ts,
        "status": "available",
    }
    registry = ModelRegistry(pool)

    record = await registry.get("my-model")

    assert record is not None
    assert record.model_name == "my-model"
    assert record.status == ModelStatus.AVAILABLE
    conn.fetchrow.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_nonexistent_model_returns_none():
    pool, conn = _make_pool()
    conn.fetchrow.return_value = None
    registry = ModelRegistry(pool)

    record = await registry.get("no-such-model")

    assert record is None


# ---------------------------------------------------------------------------
# Tests — update_status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_status_calls_update():
    pool, conn = _make_pool()
    registry = ModelRegistry(pool)

    await registry.update_status("my-model", "available")

    conn.execute.assert_awaited_once()
    sql = conn.execute.call_args[0][0]
    assert "UPDATE model_registry" in sql
    assert conn.execute.call_args[0][1] == "available"
    assert conn.execute.call_args[0][2] == "my-model"


@pytest.mark.asyncio
async def test_update_status_invalid_status_raises():
    pool, conn = _make_pool()
    registry = ModelRegistry(pool)

    with pytest.raises(ValueError):
        await registry.update_status("my-model", "bogus")
