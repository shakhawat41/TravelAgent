"""Unit tests for session data pipeline models."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from travel_planner.models.session_models import (
    AgentOutputs,
    APIInteraction,
    FeedbackRequest,
    SessionRecord,
)


class TestAPIInteraction:
    def test_valid_interaction(self):
        interaction = APIInteraction(
            provider="amadeus",
            endpoint="/v2/shopping/flight-offers",
            request_params={"origin": "YYZ", "destination": "DXB"},
            response_status=200,
            response_data={"data": []},
            elapsed_ms=150.5,
        )
        assert interaction.provider == "amadeus"
        assert interaction.response_status == 200

    def test_serialization_round_trip(self):
        interaction = APIInteraction(
            provider="hotels",
            endpoint="/search",
            request_params={"city": "Dubai"},
            response_status=200,
            response_data={"results": [{"name": "Hotel A"}]},
            elapsed_ms=200.0,
        )
        json_str = interaction.model_dump_json()
        restored = APIInteraction.model_validate_json(json_str)
        assert restored == interaction


class TestAgentOutputs:
    def test_defaults_to_none(self):
        outputs = AgentOutputs()
        assert outputs.budget_allocation is None
        assert outputs.flight_results is None
        assert outputs.hotel_results is None
        assert outputs.transport_results is None
        assert outputs.activity_results is None

    def test_with_data(self):
        outputs = AgentOutputs(
            budget_allocation={"flights": 1000},
            flight_results={"options": []},
        )
        assert outputs.budget_allocation == {"flights": 1000}


class TestSessionRecord:
    def test_valid_record(self):
        record = SessionRecord(
            session_id="abc-123",
            request_json={"budget": 5000},
            response_json={"status": "success"},
            elapsed_seconds=3.5,
        )
        assert record.session_id == "abc-123"
        assert record.user_id is None
        assert record.feedback_rating is None
        assert record.api_interactions == []
        assert isinstance(record.created_at, datetime)

    def test_created_at_uses_utc(self):
        record = SessionRecord(
            session_id="utc-test",
            request_json={},
            response_json={},
            elapsed_seconds=1.0,
        )
        assert record.created_at.tzinfo is not None

    def test_feedback_rating_range(self):
        record = SessionRecord(
            session_id="rated",
            request_json={},
            response_json={},
            elapsed_seconds=1.0,
            feedback_rating=5,
        )
        assert record.feedback_rating == 5

    def test_feedback_rating_too_low(self):
        with pytest.raises(ValidationError):
            SessionRecord(
                session_id="bad",
                request_json={},
                response_json={},
                elapsed_seconds=1.0,
                feedback_rating=0,
            )

    def test_feedback_rating_too_high(self):
        with pytest.raises(ValidationError):
            SessionRecord(
                session_id="bad",
                request_json={},
                response_json={},
                elapsed_seconds=1.0,
                feedback_rating=6,
            )

    def test_negative_elapsed_rejected(self):
        with pytest.raises(ValidationError):
            SessionRecord(
                session_id="neg",
                request_json={},
                response_json={},
                elapsed_seconds=-1.0,
            )

    def test_json_round_trip(self):
        record = SessionRecord(
            session_id="rt-test",
            user_id="user-1",
            request_json={"budget": 3000},
            api_interactions=[
                APIInteraction(
                    provider="amadeus",
                    endpoint="/flights",
                    request_params={},
                    response_status=200,
                    response_data={},
                    elapsed_ms=100.0,
                )
            ],
            agent_outputs=AgentOutputs(budget_allocation={"flights": 500}),
            response_json={"status": "success"},
            elapsed_seconds=2.5,
        )
        json_str = record.model_dump_json()
        restored = SessionRecord.model_validate_json(json_str)
        assert restored.session_id == record.session_id
        assert len(restored.api_interactions) == 1
        assert restored.agent_outputs.budget_allocation == {"flights": 500}


class TestFeedbackRequest:
    def test_valid_feedback(self):
        fb = FeedbackRequest(session_id="s1", rating=4, comment="Great!")
        assert fb.rating == 4
        assert fb.comment == "Great!"

    def test_no_comment(self):
        fb = FeedbackRequest(session_id="s2", rating=3)
        assert fb.comment is None

    def test_rating_too_low(self):
        with pytest.raises(ValidationError):
            FeedbackRequest(session_id="s3", rating=0)

    def test_rating_too_high(self):
        with pytest.raises(ValidationError):
            FeedbackRequest(session_id="s4", rating=6)

    def test_empty_session_id_rejected(self):
        with pytest.raises(ValidationError):
            FeedbackRequest(session_id="", rating=3)
