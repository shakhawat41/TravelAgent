"""Unit tests for plan output data models."""

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from travel_planner.models.budget_models import (
    BudgetAllocation,
    BudgetInfeasibilityReport,
    MinimumCostBreakdown,
)
from travel_planner.models.plan_models import (
    AgentTraceEntry,
    ComposerInput,
    CostBreakdown,
    DualPlanResponse,
    PlannerResult,
    TravelPlan,
)


# --- Helpers ---


def _cost_breakdown(**overrides) -> CostBreakdown:
    base = dict(flights=300, accommodation=200, transport=50, activities=100, food=80, miscellaneous=70)
    base.update(overrides)
    return CostBreakdown(**base)


def _flight_option():
    from travel_planner.models.agent_models import FlightOption
    return FlightOption(
        airline="TestAir",
        departure_time=datetime(2025, 7, 1, 8, 0),
        arrival_time=datetime(2025, 7, 1, 12, 0),
        price=300,
        stops=0,
        duration_minutes=240,
    )


def _hotel_option():
    from travel_planner.models.agent_models import HotelOption
    return HotelOption(
        name="Test Hotel",
        star_rating=3,
        price_per_night=100,
        total_cost=200,
        location="Downtown",
    )


def _day_schedule():
    from travel_planner.models.agent_models import ActivityEntry, DaySchedule
    activity = ActivityEntry(name="Visit Museum", estimated_cost=20, duration_hours=2, travel_time_minutes=15)
    return DaySchedule(
        day=1,
        city="Toronto",
        date=date(2025, 7, 1),
        morning=activity,
        afternoon=activity,
        evening=activity,
        food_cost=30,
    )


def _travel_plan(**overrides) -> dict:
    breakdown = _cost_breakdown()
    base = dict(
        plan_type="cost_optimized",
        total_cost=breakdown.total,
        cost_breakdown=breakdown,
        flight_details=[_flight_option()],
        hotel_details=[_hotel_option()],
        transport_mode="public_transport",
        transport_cost=50,
        itinerary=[_day_schedule()],
        confidence_score=0.85,
    )
    base.update(overrides)
    return base


# --- CostBreakdown tests ---


class TestCostBreakdown:
    def test_total_property(self):
        cb = _cost_breakdown()
        assert cb.total == 300 + 200 + 50 + 100 + 80 + 70

    def test_zero_values(self):
        cb = CostBreakdown(flights=0, accommodation=0, transport=0, activities=0, food=0, miscellaneous=0)
        assert cb.total == 0

    def test_negative_value_rejected(self):
        with pytest.raises(ValidationError):
            CostBreakdown(flights=-1, accommodation=0, transport=0, activities=0, food=0, miscellaneous=0)

    def test_total_is_sum_of_all_fields(self):
        cb = CostBreakdown(flights=1.5, accommodation=2.5, transport=3.0, activities=4.0, food=5.0, miscellaneous=6.0)
        assert abs(cb.total - 22.0) < 0.001


# --- TravelPlan tests ---


class TestTravelPlan:
    def test_valid_plan(self):
        plan = TravelPlan(**_travel_plan())
        assert plan.plan_type == "cost_optimized"
        assert plan.confidence_score == 0.85

    def test_validate_cost_sum_passes(self):
        plan = TravelPlan(**_travel_plan())
        assert abs(plan.cost_breakdown.total - plan.total_cost) <= 0.01

    def test_validate_cost_sum_fails_on_mismatch(self):
        with pytest.raises(ValidationError, match="Cost breakdown sum"):
            TravelPlan(**_travel_plan(total_cost=9999.0))

    def test_confidence_score_bounds(self):
        plan = TravelPlan(**_travel_plan(confidence_score=0.0))
        assert plan.confidence_score == 0.0
        plan = TravelPlan(**_travel_plan(confidence_score=1.0))
        assert plan.confidence_score == 1.0

    def test_confidence_score_above_1_rejected(self):
        with pytest.raises(ValidationError):
            TravelPlan(**_travel_plan(confidence_score=1.1))

    def test_confidence_score_below_0_rejected(self):
        with pytest.raises(ValidationError):
            TravelPlan(**_travel_plan(confidence_score=-0.1))

    def test_negative_total_cost_rejected(self):
        with pytest.raises(ValidationError):
            TravelPlan(**_travel_plan(total_cost=-100))

    def test_default_data_sources(self):
        plan = TravelPlan(**_travel_plan())
        assert plan.data_sources == []

    def test_default_currency(self):
        plan = TravelPlan(**_travel_plan())
        assert plan.currency == "USD"


# --- DualPlanResponse tests ---


def _infeasibility_report():
    return BudgetInfeasibilityReport(
        minimum_viable_cost=2000,
        minimum_breakdown=MinimumCostBreakdown(flights=800, accommodation=600, transport=200, food=400),
        suggestions=["Increase budget"],
    )


class TestDualPlanResponse:
    def test_success_requires_both_plans(self):
        plan = TravelPlan(**_travel_plan())
        exp_plan = TravelPlan(**_travel_plan(plan_type="experience_optimized"))
        resp = DualPlanResponse(
            status="success",
            cost_optimized=plan,
            experience_optimized=exp_plan,
            request_id="req-1",
            generated_at=datetime.now(timezone.utc),
        )
        assert resp.status == "success"

    def test_success_missing_cost_plan_rejected(self):
        exp_plan = TravelPlan(**_travel_plan(plan_type="experience_optimized"))
        with pytest.raises(ValidationError, match="Both plans are required"):
            DualPlanResponse(
                status="success",
                experience_optimized=exp_plan,
                request_id="req-1",
                generated_at=datetime.now(timezone.utc),
            )

    def test_success_missing_experience_plan_rejected(self):
        plan = TravelPlan(**_travel_plan())
        with pytest.raises(ValidationError, match="Both plans are required"):
            DualPlanResponse(
                status="success",
                cost_optimized=plan,
                request_id="req-1",
                generated_at=datetime.now(timezone.utc),
            )

    def test_budget_infeasible_requires_report(self):
        with pytest.raises(ValidationError, match="infeasibility_report is required"):
            DualPlanResponse(
                status="budget_infeasible",
                request_id="req-1",
                generated_at=datetime.now(timezone.utc),
            )

    def test_budget_infeasible_with_report(self):
        resp = DualPlanResponse(
            status="budget_infeasible",
            infeasibility_report=_infeasibility_report(),
            request_id="req-1",
            generated_at=datetime.now(timezone.utc),
        )
        assert resp.status == "budget_infeasible"
        assert resp.infeasibility_report is not None

    def test_partial_requires_at_least_one_plan(self):
        with pytest.raises(ValidationError, match="At least one plan is required"):
            DualPlanResponse(
                status="partial",
                request_id="req-1",
                generated_at=datetime.now(timezone.utc),
            )

    def test_partial_with_one_plan(self):
        plan = TravelPlan(**_travel_plan())
        resp = DualPlanResponse(
            status="partial",
            cost_optimized=plan,
            warnings=["Experience plan exceeded budget"],
            request_id="req-1",
            generated_at=datetime.now(timezone.utc),
        )
        assert resp.status == "partial"
        assert len(resp.warnings) == 1

    def test_default_warnings_empty(self):
        plan = TravelPlan(**_travel_plan())
        exp_plan = TravelPlan(**_travel_plan(plan_type="experience_optimized"))
        resp = DualPlanResponse(
            status="success",
            cost_optimized=plan,
            experience_optimized=exp_plan,
            request_id="req-1",
            generated_at=datetime.now(timezone.utc),
        )
        assert resp.warnings == []


# --- AgentTraceEntry tests ---


class TestAgentTraceEntry:
    def test_valid(self):
        entry = AgentTraceEntry(
            agent_name="Budget_Agent",
            input_summary="Budget request for $5000",
            output_summary="Allocated across 6 categories",
        )
        assert entry.agent_name == "Budget_Agent"
        assert entry.elapsed_seconds == 0.0
        assert entry.timestamp is not None

    def test_negative_elapsed_rejected(self):
        with pytest.raises(ValidationError):
            AgentTraceEntry(
                agent_name="Test",
                input_summary="in",
                output_summary="out",
                elapsed_seconds=-1.0,
            )


# --- PlannerResult tests ---


class TestPlannerResult:
    def test_success_result(self):
        result = PlannerResult(status="success")
        assert result.status == "success"
        assert result.dual_plan is None
        assert result.error is None
        assert result.trace == []
        assert result.elapsed_seconds == 0.0

    def test_error_result(self):
        result = PlannerResult(status="error", error="Something went wrong")
        assert result.error == "Something went wrong"

    def test_infeasible_result(self):
        result = PlannerResult(
            status="budget_infeasible",
            infeasibility_report=_infeasibility_report(),
        )
        assert result.infeasibility_report is not None


# --- ComposerInput tests ---


class TestComposerInput:
    def test_valid(self):
        from travel_planner.models.agent_models import (
            ActivityEntry,
            ActivityResults,
            DaySchedule,
            FlightResults,
            HotelResults,
            RouteSegment,
            TransportOption,
            TransportResults,
        )
        from travel_planner.models.travel_models import TravelersInfo, TravelRequest

        request = TravelRequest(
            budget=5000,
            travelers=TravelersInfo(adults=2),
            destinations=["Toronto"],
            start_date=date(2025, 7, 1),
            end_date=date(2025, 7, 8),
        )
        budget = BudgetAllocation(
            total_budget=5000,
            flights=1500,
            accommodation=1200,
            transport=400,
            activities=600,
            food=800,
            miscellaneous=500,
        )
        route = RouteSegment(origin="NYC", destination="YYZ", departure_date=date(2025, 7, 1))
        flights = FlightResults(
            routes=[route],
            cheapest_options=[_flight_option(), _flight_option(), _flight_option()],
            best_rated_options=[_flight_option(), _flight_option(), _flight_option()],
        )
        hotels = HotelResults(
            destinations=["Toronto"],
            cost_options=[_hotel_option(), _hotel_option()],
            experience_options=[_hotel_option(), _hotel_option()],
        )
        transport = TransportResults(
            destinations=["Toronto"],
            options=[TransportOption(city="Toronto", mode="public_transport", estimated_daily_cost=10, total_cost=70, convenience_rating=3, airport_transfer_cost=25)],
            recommended_mode="public_transport",
            total_transport_cost=70,
        )
        activity = ActivityEntry(name="CN Tower", estimated_cost=30, duration_hours=2, travel_time_minutes=20)
        day = DaySchedule(day=1, city="Toronto", date=date(2025, 7, 1), morning=activity, afternoon=activity, evening=activity, food_cost=40)
        activities = ActivityResults(itinerary=[day], total_activity_cost=90, total_food_cost=40)

        composer_input = ComposerInput(
            travel_request=request,
            budget_allocation=budget,
            flight_results=flights,
            hotel_results=hotels,
            transport_results=transport,
            activity_results_cost=activities,
            activity_results_experience=activities,
        )
        assert composer_input.travel_request.budget == 5000
        assert composer_input.budget_allocation.total_budget == 5000
