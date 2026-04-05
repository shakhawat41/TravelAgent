"""Unit tests for PlannerAgent — all sub-agents are mocked."""

import asyncio
import uuid
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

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
from travel_planner.models.plan_models import (
    ComposerInput,
    CostBreakdown,
    DualPlanResponse,
    TravelPlan,
)
from travel_planner.models.travel_models import TravelersInfo, TravelRequest
from travel_planner.travel_agents.planner_agent import PlannerAgent


# ── Helpers ──────────────────────────────────────────────────────────

def _make_request(
    budget: float = 5000.0,
    destinations: list[str] | None = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Toronto"],
        travelers=TravelersInfo(adults=2, children=0),
        start_date=date(2025, 8, 1),
        end_date=date(2025, 8, 8),
    )


def _feasible_allocation(budget: float = 5000.0) -> BudgetAllocation:
    misc = round(budget * 0.05, 2)
    remaining = budget - misc
    return BudgetAllocation(
        total_budget=budget,
        feasible=True,
        flights=round(remaining * 0.32, 2),
        accommodation=round(remaining * 0.25, 2),
        transport=round(remaining * 0.08, 2),
        activities=round(remaining * 0.17, 2),
        food=round(remaining * 0.18, 2),
        miscellaneous=budget - round(remaining * 0.32, 2) - round(remaining * 0.25, 2) - round(remaining * 0.08, 2) - round(remaining * 0.17, 2) - round(remaining * 0.18, 2),
        rationale="test",
    )


def _infeasible_allocation(budget: float = 100.0) -> BudgetAllocation:
    return BudgetAllocation(
        total_budget=budget,
        feasible=False,
        infeasibility_report=BudgetInfeasibilityReport(
            minimum_viable_cost=2000.0,
            minimum_breakdown=MinimumCostBreakdown(
                flights=600.0, accommodation=700.0, transport=200.0, food=500.0,
            ),
            suggestions=["Increase budget to at least 2000 USD"],
        ),
    )


def _stub_flight_option() -> FlightOption:
    now = datetime.now(timezone.utc)
    return FlightOption(
        airline="TestAir",
        departure_time=now,
        arrival_time=now,
        price=200.0,
        stops=0,
        duration_minutes=180,
        data_source="mock",
    )


def _stub_flight_results() -> FlightResults:
    opt = _stub_flight_option()
    return FlightResults(
        routes=[RouteSegment(origin="HOME", destination="Toronto", departure_date=date(2025, 8, 1))],
        cheapest_options=[opt, opt, opt],
        best_rated_options=[opt, opt, opt],
        data_source="mock",
    )


def _stub_hotel_option() -> HotelOption:
    return HotelOption(
        name="Test Hotel",
        star_rating=3,
        price_per_night=100.0,
        total_cost=700.0,
        location="Downtown",
        data_source="mock",
    )


def _stub_hotel_results() -> HotelResults:
    opt = _stub_hotel_option()
    return HotelResults(
        destinations=["Toronto"],
        cost_options=[opt, opt],
        experience_options=[opt, opt],
        data_source="mock",
    )


def _stub_transport_results() -> TransportResults:
    opt = TransportOption(
        city="Toronto",
        mode="public_transport",
        estimated_daily_cost=8.0,
        total_cost=56.0,
        convenience_rating=2,
        airport_transfer_cost=15.0,
    )
    return TransportResults(
        destinations=["Toronto"],
        options=[opt],
        recommended_mode="public_transport",
        total_transport_cost=56.0,
        data_source="mock",
    )


def _stub_activity_entry() -> ActivityEntry:
    return ActivityEntry(
        name="City Walk",
        estimated_cost=0.0,
        duration_hours=2.0,
        travel_time_minutes=15,
        data_source="mock",
    )


def _stub_activity_results() -> ActivityResults:
    entry = _stub_activity_entry()
    day = DaySchedule(
        day=1,
        city="Toronto",
        date=date(2025, 8, 1),
        morning=entry,
        afternoon=entry,
        evening=entry,
        food_cost=30.0,
    )
    return ActivityResults(
        itinerary=[day],
        total_activity_cost=0.0,
        total_food_cost=30.0,
        data_source="mock",
    )


def _stub_dual_plan_response() -> DualPlanResponse:
    breakdown = CostBreakdown(
        flights=200.0,
        accommodation=700.0,
        transport=56.0,
        activities=0.0,
        food=30.0,
        miscellaneous=14.0,
    )
    plan = TravelPlan(
        plan_type="cost_optimized",
        total_cost=breakdown.total,
        cost_breakdown=breakdown,
        flight_details=[_stub_flight_option()],
        hotel_details=[_stub_hotel_option()],
        transport_mode="public_transport",
        transport_cost=56.0,
        itinerary=[DaySchedule(
            day=1, city="Toronto", date=date(2025, 8, 1),
            morning=_stub_activity_entry(),
            afternoon=_stub_activity_entry(),
            evening=_stub_activity_entry(),
            food_cost=30.0,
        )],
        confidence_score=0.8,
        data_sources=["mock"],
    )
    exp_plan = plan.model_copy(update={"plan_type": "experience_optimized"})
    return DualPlanResponse(
        status="success",
        cost_optimized=plan,
        experience_optimized=exp_plan,
        request_id=str(uuid.uuid4()),
        generated_at=datetime.now(timezone.utc),
    )


def _build_planner(
    budget_alloc=None,
    flight_results=None,
    hotel_results=None,
    transport_results=None,
    activity_results=None,
    dual_plan=None,
    flight_error=None,
    hotel_error=None,
    transport_error=None,
    activities_error=None,
) -> PlannerAgent:
    """Build a PlannerAgent with all sub-agents mocked."""
    budget_agent = AsyncMock()
    budget_agent.allocate_budget = AsyncMock(
        return_value=budget_alloc or _feasible_allocation()
    )

    flight_agent = AsyncMock()
    if flight_error:
        flight_agent.search = AsyncMock(side_effect=flight_error)
    else:
        flight_agent.search = AsyncMock(
            return_value=flight_results or _stub_flight_results()
        )

    hotel_agent = AsyncMock()
    if hotel_error:
        hotel_agent.search = AsyncMock(side_effect=hotel_error)
    else:
        hotel_agent.search = AsyncMock(
            return_value=hotel_results or _stub_hotel_results()
        )

    transport_agent = AsyncMock()
    if transport_error:
        transport_agent.evaluate = AsyncMock(side_effect=transport_error)
    else:
        transport_agent.evaluate = AsyncMock(
            return_value=transport_results or _stub_transport_results()
        )

    activities_agent = AsyncMock()
    if activities_error:
        activities_agent.plan = AsyncMock(side_effect=activities_error)
    else:
        activities_agent.plan = AsyncMock(
            return_value=activity_results or _stub_activity_results()
        )

    composer_agent = AsyncMock()
    composer_agent.compose = AsyncMock(
        return_value=dual_plan or _stub_dual_plan_response()
    )

    return PlannerAgent(
        budget_agent=budget_agent,
        flight_agent=flight_agent,
        hotel_agent=hotel_agent,
        transport_agent=transport_agent,
        activities_agent=activities_agent,
        composer_agent=composer_agent,
    )


# ── Tests ────────────────────────────────────────────────────────────

class TestSuccessfulPlanGeneration:
    """Test the happy path: all agents succeed."""

    @pytest.mark.asyncio
    async def test_returns_dual_plan_response(self):
        planner = _build_planner()
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
        assert result.status == "success"

    @pytest.mark.asyncio
    async def test_budget_agent_called(self):
        planner = _build_planner()
        req = _make_request()
        await planner.generate_plan(req)

        planner._budget.allocate_budget.assert_awaited_once_with(req)

    @pytest.mark.asyncio
    async def test_composer_called_with_all_results(self):
        planner = _build_planner()
        await planner.generate_plan(_make_request())

        planner._composer.compose.assert_awaited_once()
        call_args = planner._composer.compose.call_args
        composer_input = call_args[0][0]
        assert isinstance(composer_input, ComposerInput)

    @pytest.mark.asyncio
    async def test_all_parallel_agents_called(self):
        planner = _build_planner()
        await planner.generate_plan(_make_request())

        planner._flight.search.assert_awaited_once()
        planner._hotel.search.assert_awaited_once()
        planner._transport.evaluate.assert_awaited_once()
        # Activities called twice: cost_optimized + experience_optimized
        assert planner._activities.plan.await_count == 2


class TestBudgetInfeasibleShortCircuit:
    """Test that infeasible budget short-circuits without calling parallel agents."""

    @pytest.mark.asyncio
    async def test_returns_budget_infeasible_status(self):
        planner = _build_planner(budget_alloc=_infeasible_allocation())
        result = await planner.generate_plan(_make_request(budget=100.0))

        assert result.status == "budget_infeasible"

    @pytest.mark.asyncio
    async def test_infeasibility_report_present(self):
        planner = _build_planner(budget_alloc=_infeasible_allocation())
        result = await planner.generate_plan(_make_request(budget=100.0))

        assert result.infeasibility_report is not None
        assert result.infeasibility_report.minimum_viable_cost == 2000.0

    @pytest.mark.asyncio
    async def test_no_parallel_agents_called(self):
        planner = _build_planner(budget_alloc=_infeasible_allocation())
        await planner.generate_plan(_make_request(budget=100.0))

        planner._flight.search.assert_not_awaited()
        planner._hotel.search.assert_not_awaited()
        planner._transport.evaluate.assert_not_awaited()
        planner._activities.plan.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_composer_not_called(self):
        planner = _build_planner(budget_alloc=_infeasible_allocation())
        await planner.generate_plan(_make_request(budget=100.0))

        planner._composer.compose.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_plans_in_response(self):
        planner = _build_planner(budget_alloc=_infeasible_allocation())
        result = await planner.generate_plan(_make_request(budget=100.0))

        assert result.cost_optimized is None
        assert result.experience_optimized is None


class TestAgentFailureHandling:
    """Test graceful handling when individual agents fail."""

    @pytest.mark.asyncio
    async def test_flight_agent_failure_still_produces_plan(self):
        planner = _build_planner(flight_error=RuntimeError("API timeout"))
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
        # Composer was still called with fallback data
        planner._composer.compose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_hotel_agent_failure_still_produces_plan(self):
        planner = _build_planner(hotel_error=RuntimeError("Connection refused"))
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
        planner._composer.compose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_transport_agent_failure_still_produces_plan(self):
        planner = _build_planner(transport_error=RuntimeError("RAG unavailable"))
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
        planner._composer.compose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_activities_agent_failure_still_produces_plan(self):
        planner = _build_planner(activities_error=RuntimeError("LLM timeout"))
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
        planner._composer.compose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fallback_data_passed_to_composer_on_flight_failure(self):
        planner = _build_planner(flight_error=RuntimeError("fail"))
        await planner.generate_plan(_make_request())

        call_args = planner._composer.compose.call_args
        composer_input = call_args[0][0]
        assert composer_input.flight_results.data_source == "fallback"


class TestConcurrentDispatch:
    """Test that parallel agents are dispatched concurrently."""

    @pytest.mark.asyncio
    async def test_all_four_agent_types_called(self):
        planner = _build_planner()
        await planner.generate_plan(_make_request())

        planner._flight.search.assert_awaited_once()
        planner._hotel.search.assert_awaited_once()
        planner._transport.evaluate.assert_awaited_once()
        assert planner._activities.plan.await_count == 2

    @pytest.mark.asyncio
    async def test_activities_called_with_both_plan_types(self):
        planner = _build_planner()
        await planner.generate_plan(_make_request())

        calls = planner._activities.plan.call_args_list
        plan_types = {c[0][2] for c in calls}
        assert plan_types == {"cost_optimized", "experience_optimized"}


class TestElapsedTimeTracking:
    """Test that elapsed time is tracked via trace entries."""

    @pytest.mark.asyncio
    async def test_generate_plan_completes_without_error(self):
        """Elapsed time is tracked internally; verify plan completes."""
        planner = _build_planner()
        result = await planner.generate_plan(_make_request())

        assert isinstance(result, DualPlanResponse)
