"""Unit tests for POST /api/feedback endpoint."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from travel_planner.main import create_app


@pytest.fixture()
def mock_db_pool():
    pool = AsyncMock()
    pool.execute = AsyncMock(return_value="UPDATE 1")
    return pool


@pytest.fixture()
def client(mock_db_pool):
    """TestClient with mocked dependencies including db_pool."""

    @asynccontextmanager
    async def _noop_lifespan(app):
        app.state.db_pool = mock_db_pool
        # Provide minimal stubs for other state attrs used by other routes
        app.state.planner_agent = AsyncMock()
        app.state.rag_service = AsyncMock()
        app.state.cache_service = AsyncMock()
        yield

    app = create_app()
    app.router.lifespan_context = _noop_lifespan

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestFeedbackEndpoint:
    def test_feedback_success(self, client, mock_db_pool):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-1", "rating": 4, "comment": "Nice!"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["message"] == "Feedback recorded"
        mock_db_pool.execute.assert_awaited_once()

    def test_feedback_without_comment(self, client, mock_db_pool):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-2", "rating": 5},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_feedback_session_not_found(self, client, mock_db_pool):
        mock_db_pool.execute.return_value = "UPDATE 0"
        resp = client.post(
            "/api/feedback",
            json={"session_id": "nonexistent", "rating": 3},
        )
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_feedback_rating_too_low(self, client):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-x", "rating": 0},
        )
        assert resp.status_code == 422

    def test_feedback_rating_too_high(self, client):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-x", "rating": 6},
        )
        assert resp.status_code == 422

    def test_feedback_missing_session_id(self, client):
        resp = client.post(
            "/api/feedback",
            json={"rating": 4},
        )
        assert resp.status_code == 422

    def test_feedback_missing_rating(self, client):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-x"},
        )
        assert resp.status_code == 422

    def test_feedback_empty_session_id(self, client):
        resp = client.post(
            "/api/feedback",
            json={"session_id": "", "rating": 3},
        )
        assert resp.status_code == 422

    def test_feedback_db_unavailable(self, client):
        """When db_pool is not set on app.state, return 503."""
        # Remove db_pool from state
        del client.app.state.db_pool
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-1", "rating": 4},
        )
        assert resp.status_code == 503

    def test_feedback_db_error(self, client, mock_db_pool):
        mock_db_pool.execute.side_effect = RuntimeError("connection lost")
        resp = client.post(
            "/api/feedback",
            json={"session_id": "sess-1", "rating": 4},
        )
        assert resp.status_code == 500
