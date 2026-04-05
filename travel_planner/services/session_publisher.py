"""Session publisher — publishes SessionRecord JSON to Redis pub/sub.

Fires after the API response is returned so it never blocks the user.
Publish failures are logged and swallowed.
"""

import logging

import redis.asyncio as aioredis

from travel_planner.models.session_models import SessionRecord

logger = logging.getLogger(__name__)

CHANNEL = "travel_planner:sessions"


class SessionPublisher:
    """Publishes session records to a Redis pub/sub channel."""

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client

    async def publish(self, record: SessionRecord) -> bool:
        """Publish *record* as JSON to the sessions channel.

        Returns ``True`` on success, ``False`` on failure.
        """
        try:
            payload = record.model_dump_json()
            await self._redis.publish(CHANNEL, payload)
            logger.debug("Published session %s", record.session_id)
            return True
        except Exception as exc:
            logger.error(
                "Failed to publish session %s: %s", record.session_id, exc
            )
            return False
