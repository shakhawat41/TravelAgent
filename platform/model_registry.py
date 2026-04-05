"""ModelRegistry: Tracks available models and their metadata using PostgreSQL."""

from datetime import datetime, timezone
from typing import Optional

import asyncpg

from platform.models import ModelRecord, ModelStatus


class ModelRegistry:
    """Manages model registration and status tracking via asyncpg.

    All operations are backed by the ``model_registry`` PostgreSQL table.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def register(self, record: ModelRecord) -> None:
        """Register a new model in the registry."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO model_registry
                    (model_name, base_model, dataset_ref, created_at, status)
                VALUES ($1, $2, $3, $4, $5)
                """,
                record.model_name,
                record.base_model,
                record.dataset_ref,
                record.created_at,
                record.status.value,
            )

    async def list_models(self) -> list[ModelRecord]:
        """List all registered models."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT model_name, base_model, dataset_ref, created_at, status
                FROM model_registry
                ORDER BY created_at DESC
                """
            )
        return [
            ModelRecord(
                model_name=row["model_name"],
                base_model=row["base_model"],
                dataset_ref=row["dataset_ref"],
                created_at=row["created_at"],
                status=ModelStatus(row["status"]),
            )
            for row in rows
        ]

    async def get(self, model_name: str) -> Optional[ModelRecord]:
        """Get a model record by name. Returns ``None`` if not found."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT model_name, base_model, dataset_ref, created_at, status
                FROM model_registry
                WHERE model_name = $1
                """,
                model_name,
            )
        if row is None:
            return None
        return ModelRecord(
            model_name=row["model_name"],
            base_model=row["base_model"],
            dataset_ref=row["dataset_ref"],
            created_at=row["created_at"],
            status=ModelStatus(row["status"]),
        )

    async def update_status(self, model_name: str, status: str) -> None:
        """Update the availability status of a model.

        Parameters
        ----------
        model_name:
            The name of the model to update.
        status:
            One of ``"available"``, ``"pending"``, or ``"unavailable"``.
            Validated via the ``ModelStatus`` enum.
        """
        # Validate the status value through the enum
        validated = ModelStatus(status)
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE model_registry
                SET status = $1
                WHERE model_name = $2
                """,
                validated.value,
                model_name,
            )
