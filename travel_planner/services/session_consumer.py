"""Session consumer — background task that persists SessionRecords to PostgreSQL.

Subscribes to the Redis pub/sub channel ``travel_planner:sessions`` and
writes each received record to the ``session_records`` table.  Retries
up to 3 times with exponential backoff on write failures.
"""

import asyncio
import json
import logging

import redis.asyncio as aioredis

from travel_planner.models.session_models import SessionRecord

logger = logging.getLogger(__name__)

CHANNEL = "travel_planner:sessions"
MAX_RETRIES = 3
BACKOFF_BASE_S = 1.0

INSERT_SQL = """
INSERT INTO session_records (
    session_id, user_id, request_json, api_interactions_json,
    agent_outputs_json, response_json, feedback_rating,
    feedback_comment, created_at, elapsed_seconds
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
ON CONFLICT (session_id) DO NOTHING
"""


async def _write_record(db_pool, record: SessionRecord) -> None:
    """Insert a single SessionRecord into PostgreSQL via *db_pool*."""
    await db_pool.execute(
        INSERT_SQL,
        record.session_id,
        record.user_id,
        json.dumps(record.request_json),
        json.dumps([i.model_dump() for i in record.api_interactions]),
        json.dumps(record.agent_outputs.model_dump()),
        json.dumps(record.response_json),
        record.feedback_rating,
        record.feedback_comment,
        record.created_at,
        record.elapsed_seconds,
    )


async def _write_with_retry(db_pool, record: SessionRecord) -> None:
    """Attempt to write *record*, retrying up to MAX_RETRIES times."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            await _write_record(db_pool, record)
            logger.debug("Persisted session %s", record.session_id)
            return
        except Exception as exc:
            logger.error(
                "Write attempt %d/%d failed for session %s: %s",
                attempt,
                MAX_RETRIES,
                record.session_id,
                exc,
            )
            if attempt < MAX_RETRIES:
                delay = BACKOFF_BASE_S * (2 ** (attempt - 1))
                await asyncio.sleep(delay)
    logger.error(
        "All %d write attempts exhausted for session %s",
        MAX_RETRIES,
        record.session_id,
    )


async def session_consumer(
    redis_client: aioredis.Redis,
    db_pool,
) -> None:
    """Subscribe to the sessions channel and persist records.

    Designed to run as a background ``asyncio.Task`` during the
    FastAPI lifespan.
    """
    pubsub = redis_client.pubsub()
    await pubsub.subscribe(CHANNEL)
    logger.info("Session consumer subscribed to %s", CHANNEL)
    try:
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                record = SessionRecord.model_validate_json(message["data"])
                await _write_with_retry(db_pool, record)
            except Exception as exc:
                snippet = str(message.get("data", ""))[:80]
                logger.error(
                    "Failed to process session message (%s): %s",
                    snippet,
                    exc,
                )
    except asyncio.CancelledError:
        logger.info("Session consumer cancelled, shutting down")
    finally:
        await pubsub.unsubscribe(CHANNEL)
