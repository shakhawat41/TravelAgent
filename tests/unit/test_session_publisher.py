"""Unit tests for SessionPublisher."""

from unittest.mock import AsyncMock

import pytest

from travel_planner.models.session_models import SessionRecord
from travel_planner.services.session_publisher import CHANNEL, SessionPublisher


def _make_record(**overrides) -> SessionRecord:
    defaults = dict(
        session_id="pub-test-1",
        request_json={"budget": 5000},
        response_json={"status": "success"},
        elapsed_seconds=2.0,
    )
    defaults.update(overrides)
    return SessionRecord(**defaults)


@pytest.fixture()
def mock_redis():
    r = AsyncMock()
    r.publish = AsyncMock(return_value=1)
    return r


class TestSessionPublisher:
    async def test_publish_success(self, mock_redis):
        publisher = SessionPublisher(mock_redis)
        record = _make_record()
        result = await publisher.publish(record)
        assert result is True
        mock_redis.publish.assert_awaited_once()
        call_args = mock_redis.publish.call_args
        assert call_args[0][0] == CHANNEL

    async def test_publish_sends_json(self, mock_redis):
        publisher = SessionPublisher(mock_redis)
        record = _make_record(session_id="json-check")
        await publisher.publish(record)
        payload = mock_redis.publish.call_args[0][1]
        restored = SessionRecord.model_validate_json(payload)
        assert restored.session_id == "json-check"

    async def test_publish_failure_returns_false(self, mock_redis):
        mock_redis.publish.side_effect = ConnectionError("Redis down")
        publisher = SessionPublisher(mock_redis)
        result = await publisher.publish(_make_record())
        assert result is False

    async def test_publish_failure_does_not_raise(self, mock_redis):
        mock_redis.publish.side_effect = RuntimeError("unexpected")
        publisher = SessionPublisher(mock_redis)
        # Should not raise
        result = await publisher.publish(_make_record())
        assert result is False
