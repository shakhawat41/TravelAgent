"""Unit tests for FastAPI endpoints: /api/plan, /api/query, /api/health."""

import uuid
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from travel_planner.main import create_app
from travel_planner.models.agent_models import (
    ActivityEntry,
    ActivityResults,
    DaySchedule,
    FlightOption,
    FlightResults,
    HotelOption,
    HotelResults,
    RouteSegment,
    TransportOption,
    TransportResults,
)
from travel_planner.models.budget_models import (
    BudgetAllocation,
    BudgetInfeasibilityReport,
    MinimumCostBreakdown,
)
from travel_planner.models.plan_models import CostBreakdown, DualPlanResponse, TravelPlan


# ── Fixtures ─────────────────────────────────────────────────────────


def _make_travel_plan(plan_type: str, total: float = 1000.0) -> TravelPlan:
    """Build a minimal valid TravelPlan."""
    now = datetime.now(timezone.utc)
    flight = FlightOption(
        airline="TestAir",
        departure_time=now,
        arrival_time=now,
        price=300.0,
        stops=0,
        duration_minutes=120,
        data_source="mock",
    )
    hotel = HotelOption(
        name="Test Hotel",
        star_rating=3,
        price_per_night=50.0,
        total_cost=200.0,
        location="Downtown",
        data_source="mock",
    )
    activity = ActivityEntry(
        name="Sightseeing",
        estimated_cost=50.0,
        duration_hours=2.0,
        travel_time_minutes=10,
        data_source="mock",
    )
    day = DaySchedule(
        day=1,
        city="TestCity",
        date=date(2025, 8, 1),
        morning=activity,
        afternoon=activity,
        evening=activity,
        food_cost=100.0,
    )
    breakdown = CostBreakdown(
        flights=300.0,
        accommodation=200.0,
        transport=100.0,
        activities=150.0,
        food=100.0,
        miscellaneous=total - 300.0 - 200.0 - 100.0 - 150.0 - 100.0,
    )
    return TravelPlan(
        plan_type=plan_type,
        total_cost=total,
        currency="USD",
        cost_breakdown=breakdown,
        flight_details=[flight],
        hotel_details=[hotel],
        transport_mode="taxi",
        transport_cost=100.0,
        itinerary=[day],
        confidence_score=0.85,
        data_sources=["flights:mock"],
    )


def _make_dual_plan_response(status: str = "success") -> DualPlanResponse:
    """Build a minimal valid DualPlanResponse."""
    now = datetime.now(timezone.utc)
    if status == "success":
        return DualPlanResponse(
            status="success",
            cost_optimized=_make_travel_plan("cost_optimized"),
            experience_optimized=_make_travel_plan("experience_optimized"),
            request_id=str(uuid.uuid4()),
            generated_at=now,
        )
    elif status == "budget_infeasible":
        return DualPlanResponse(
            status="budget_infeasible",
            infeasibility_report=BudgetInfeasibilityReport(
                minimum_viable_cost=5000.0,
                currency="USD",
                minimum_breakdown=MinimumCostBreakdown(
                    flights=2000.0,
                    accommodation=1500.0,
                    transport=500.0,
                    food=1000.0,
                ),
                suggestions=["Increase budget"],
            ),
            request_id=str(uuid.uuid4()),
            generated_at=now,
        )
    else:
        return DualPlanResponse(
            status="partial",
            cost_optimized=_make_travel_plan("cost_optimized"),
            experience_optimized=_make_travel_plan("experience_optimized"),
            warnings=["Cost plan exceeds budget by 12%"],
            request_id=str(uuid.uuid4()),
            generated_at=now,
        )


@pytest.fixture()
def mock_planner():
    """Return an AsyncMock PlannerAgent."""
    planner = AsyncMock()
    planner.generate_plan = AsyncMock(return_value=_make_dual_plan_response("success"))
    return planner


@pytest.fixture()
def mock_rag():
    """Return a MagicMock RAGService."""
    rag = MagicMock()
    rag.retrieve_context = MagicMock(return_value=[])
    return rag


@pytest.fixture()
def mock_cache():
    """Return an AsyncMock CacheService."""
    cache = AsyncMock()
    cache.ping = AsyncMock(return_value=True)
    return cache


@pytest.fixture()
def client(mock_planner, mock_rag, mock_cache):
    """Create a TestClient with mocked dependencies (no real lifespan)."""
    from contextlib import asynccontextmanager

    from travel_planner.dependencies import get_cache_service, get_planner_agent, get_rag_service

    @asynccontextmanager
    async def _noop_lifespan(app):
        # Inject mocks onto app.state so dependency functions work
        app.state.planner_agent = mock_planner
        app.state.rag_service = mock_rag
        app.state.cache_service = mock_cache
        yield

    app = create_app()
    app.router.lifespan_context = _noop_lifespan

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _valid_travel_request() -> dict:
    """Return a valid TravelRequest payload."""
    return {
        "budget": 5000.0,
        "currency": "USD",
        "travelers": {"adults": 2, "children": 0},
        "destinations": ["Toronto"],
        "start_date": "2025-08-01",
        "end_date": "2025-08-07",
        "activity_interests": ["history"],
    }


# ── POST /api/plan ───────────────────────────────────────────────────


class TestPlanEndpoint:
    """Tests for POST /api/plan."""

    def test_plan_success(self, client, mock_planner):
        resp = client.post("/api/plan", json=_valid_travel_request())
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["cost_optimized"] is not None
        assert body["experience_optimized"] is not None
        mock_planner.generate_plan.assert_awaited_once()

    def test_plan_budget_infeasible(self, client, mock_planner):
        mock_planner.generate_plan = AsyncMock(
            return_value=_make_dual_plan_response("budget_infeasible")
        )
        resp = client.post("/api/plan", json=_valid_travel_request())
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "budget_infeasible"
        assert body["infeasibility_report"] is not None

    def test_plan_partial(self, client, mock_planner):
        mock_planner.generate_plan = AsyncMock(
            return_value=_make_dual_plan_response("partial")
        )
        resp = client.post("/api/plan", json=_valid_travel_request())
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "partial"
        assert len(body["warnings"]) > 0

    def test_plan_invalid_request_missing_budget(self, client):
        payload = _valid_travel_request()
        del payload["budget"]
        resp = client.post("/api/plan", json=payload)
        assert resp.status_code == 422

    def test_plan_invalid_request_bad_dates(self, client):
        payload = _valid_travel_request()
        payload["start_date"] = "2025-08-10"
        payload["end_date"] = "2025-08-01"
        resp = client.post("/api/plan", json=payload)
        assert resp.status_code == 422

    def test_plan_invalid_request_no_destinations(self, client):
        payload = _valid_travel_request()
        payload["destinations"] = []
        resp = client.post("/api/plan", json=payload)
        assert resp.status_code == 422

    def test_plan_invalid_request_zero_adults(self, client):
        payload = _valid_travel_request()
        payload["travelers"]["adults"] = 0
        resp = client.post("/api/plan", json=payload)
        assert resp.status_code == 422

    def test_plan_internal_error(self, client, mock_planner):
        mock_planner.generate_plan = AsyncMock(side_effect=RuntimeError("boom"))
        resp = client.post("/api/plan", json=_valid_travel_request())
        assert resp.status_code == 500


# ── POST /api/query ──────────────────────────────────────────────────


class TestQueryEndpoint:
    """Tests for POST /api/query."""

    def test_query_no_context(self, client, mock_rag):
        mock_rag.retrieve_context.return_value = []
        resp = client.post("/api/query", json={"question": "What is the visa policy?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "Insufficient data available"
        assert body["sources"] == []
        assert body["confidence"] == 0.0

    def test_query_with_context(self, client, mock_rag):
        mock_rag.retrieve_context.return_value = [
            {
                "id": "doc1",
                "content": "Toronto requires no visa for US citizens.",
                "metadata": {"source": "travel_guide", "city": "Toronto"},
                "distance": 0.2,
            },
        ]
        resp = client.post("/api/query", json={"question": "Visa for Toronto?"})
        assert resp.status_code == 200
        body = resp.json()
        assert "Toronto" in body["answer"]
        assert "travel_guide" in body["sources"]
        assert body["confidence"] > 0.0

    def test_query_empty_question(self, client):
        resp = client.post("/api/query", json={"question": ""})
        assert resp.status_code == 422

    def test_query_missing_question(self, client):
        resp = client.post("/api/query", json={})
        assert resp.status_code == 422


# ── GET /api/health ──────────────────────────────────────────────────


class TestHealthEndpoint:
    """Tests for GET /api/health."""

    @patch("travel_planner.routes.health._check_chromadb", new_callable=AsyncMock)
    @patch("travel_planner.routes.health._check_ollama", new_callable=AsyncMock)
    @patch("travel_planner.routes.health._check_postgres", new_callable=AsyncMock)
    def test_health_all_ok(self, mock_pg, mock_ollama, mock_chroma, client, mock_cache):
        mock_chroma.return_value = "ok"
        mock_ollama.return_value = "ok"
        mock_pg.return_value = "ok"
        mock_cache.ping.return_value = True

        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["services"]["redis"] == "ok"
        assert body["services"]["chromadb"] == "ok"
        assert body["services"]["ollama"] == "ok"
        assert body["services"]["postgresql"] == "ok"

    @patch("travel_planner.routes.health._check_chromadb", new_callable=AsyncMock)
    @patch("travel_planner.routes.health._check_ollama", new_callable=AsyncMock)
    @patch("travel_planner.routes.health._check_postgres", new_callable=AsyncMock)
    def test_health_degraded(self, mock_pg, mock_ollama, mock_chroma, client, mock_cache):
        mock_chroma.return_value = "unavailable"
        mock_ollama.return_value = "ok"
        mock_pg.return_value = "unavailable"
        mock_cache.ping.return_value = False

        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["services"]["redis"] == "unavailable"
        assert body["services"]["chromadb"] == "unavailable"
        assert body["services"]["postgresql"] == "unavailable"
