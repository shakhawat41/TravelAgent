"""Unit tests for the Composer_Agent."""

from datetime import date, datetime, timezone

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
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.plan_models import ComposerInput
from travel_planner.models.travel_models import TravelersInfo, TravelRequest
from travel_planner.travel_agents.composer_agent import (
    ComposerAgent,
    _check_budget_adherence,
    _collect_data_sources,
    _compute_confidence,
    _count_mock_sources,
    _select_best_rated_flight,
    _select_best_rated_hotel,
    _select_cheapest_flight,
    _select_cheapest_hotel,
)


# ---------------------------------------------------------------------------
# Helpers to build realistic test data
# ---------------------------------------------------------------------------

def _make_flight(price: float, stops: int = 0, duration: int = 300, source: str = "live") -> FlightOption:
    return FlightOption(
        airline="TestAir",
        departure_time=datetime(2025, 8, 1, 8, 0, tzinfo=timezone.utc),
        arrival_time=datetime(2025, 8, 1, 13, 0, tzinfo=timezone.utc),
        price=price,
        stops=stops,
        duration_minutes=duration,
        data_source=source,
    )


def _make_hotel(
    total_cost: float, star_rating: int = 3, amenities: list[str] | None = None, source: str = "live"
) -> HotelOption:
    return HotelOption(
        name="Test Hotel",
        star_rating=star_rating,
        price_per_night=total_cost / 3,
        total_cost=total_cost,
        location="Downtown",
        amenities=amenities or [],
        data_source=source,
    )


def _make_activity(cost: float = 10.0) -> ActivityEntry:
    return ActivityEntry(
        name="Test Activity",
        estimated_cost=cost,
        duration_hours=2.0,
        travel_time_minutes=15,
        data_source="live",
    )


def _make_day_schedule(day: int = 1, food_cost: float = 30.0, activity_cost: float = 10.0) -> DaySchedule:
    return DaySchedule(
        day=day,
        city="Dubai",
        date=date(2025, 8, day),
        morning=_make_activity(activity_cost),
        afternoon=_make_activity(activity_cost),
        evening=_make_activity(activity_cost),
        food_cost=food_cost,
    )


def _make_activity_results(
    total_activity_cost: float = 180.0,
    total_food_cost: float = 90.0,
    source: str = "live",
) -> ActivityResults:
    days = [_make_day_schedule(d, food_cost=30.0, activity_cost=20.0) for d in range(1, 4)]
    return ActivityResults(
        itinerary=days,
        total_activity_cost=total_activity_cost,
        total_food_cost=total_food_cost,
        data_source=source,
    )


def _make_transport_option(
    mode: str = "public_transport", total_cost: float = 100.0, convenience: int = 3
) -> TransportOption:
    return TransportOption(
        city="Dubai",
        mode=mode,
        estimated_daily_cost=total_cost / 3,
        total_cost=total_cost,
        convenience_rating=convenience,
        airport_transfer_cost=20.0,
    )


def _make_composer_input(
    budget: float = 5000.0,
    flight_source: str = "live",
    hotel_source: str = "live",
    transport_source: str = "rag",
    activity_cost_source: str = "live",
    activity_exp_source: str = "live",
) -> ComposerInput:
    request = TravelRequest(
        budget=budget,
        travelers=TravelersInfo(adults=2, children=0),
        destinations=["Dubai"],
        start_date=date(2025, 8, 1),
        end_date=date(2025, 8, 4),
    )

    # Scale allocation proportionally to budget
    allocation = BudgetAllocation(
        total_budget=budget,
        flights=round(budget * 0.30, 2),
        accommodation=round(budget * 0.24, 2),
        transport=round(budget * 0.06, 2),
        activities=round(budget * 0.15, 2),
        food=round(budget * 0.10, 2),
        miscellaneous=round(
            budget
            - round(budget * 0.30, 2)
            - round(budget * 0.24, 2)
            - round(budget * 0.06, 2)
            - round(budget * 0.15, 2)
            - round(budget * 0.10, 2),
            2,
        ),
    )

    flights = FlightResults(
        routes=[
            RouteSegment(origin="HOME", destination="Dubai", departure_date=date(2025, 8, 1)),
        ],
        cheapest_options=[
            _make_flight(400.0, stops=1, duration=480),
            _make_flight(450.0, stops=0, duration=360),
            _make_flight(500.0, stops=2, duration=600),
        ],
        best_rated_options=[
            _make_flight(700.0, stops=0, duration=300),
            _make_flight(650.0, stops=0, duration=320),
            _make_flight(600.0, stops=1, duration=350),
        ],
        data_source=flight_source,
    )

    hotels = HotelResults(
        destinations=["Dubai"],
        cost_options=[
            _make_hotel(300.0, star_rating=2),
            _make_hotel(450.0, star_rating=3),
        ],
        experience_options=[
            _make_hotel(900.0, star_rating=5, amenities=["pool", "spa", "gym"]),
            _make_hotel(750.0, star_rating=4, amenities=["pool", "gym"]),
        ],
        data_source=hotel_source,
    )

    transport = TransportResults(
        destinations=["Dubai"],
        options=[
            _make_transport_option("public_transport", 100.0, convenience=2),
            _make_transport_option("taxi", 300.0, convenience=5),
            _make_transport_option("rental_car", 200.0, convenience=4),
        ],
        recommended_mode="public_transport",
        total_transport_cost=100.0,
        data_source=transport_source,
    )

    activity_cost = _make_activity_results(180.0, 90.0, source=activity_cost_source)
    activity_exp = _make_activity_results(400.0, 150.0, source=activity_exp_source)

    return ComposerInput(
        travel_request=request,
        budget_allocation=allocation,
        flight_results=flights,
        hotel_results=hotels,
        transport_results=transport,
        activity_results_cost=activity_cost,
        activity_results_experience=activity_exp,
    )


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------


class TestSelectionHelpers:
    def test_select_cheapest_flight(self):
        options = [_make_flight(500), _make_flight(300), _make_flight(400)]
        result = _select_cheapest_flight(options)
        assert len(result) == 1
        assert result[0].price == 300

    def test_select_cheapest_flight_empty(self):
        assert _select_cheapest_flight([]) == []

    def test_select_best_rated_flight(self):
        options = [
            _make_flight(500, stops=2, duration=600),
            _make_flight(700, stops=0, duration=300),
            _make_flight(600, stops=1, duration=400),
        ]
        result = _select_best_rated_flight(options)
        assert len(result) == 1
        assert result[0].stops == 0
        assert result[0].duration_minutes == 300

    def test_select_cheapest_hotel(self):
        options = [_make_hotel(500), _make_hotel(300), _make_hotel(400)]
        result = _select_cheapest_hotel(options)
        assert len(result) == 1
        assert result[0].total_cost == 300

    def test_select_best_rated_hotel(self):
        options = [
            _make_hotel(300, star_rating=3, amenities=[]),
            _make_hotel(900, star_rating=5, amenities=["pool", "spa"]),
            _make_hotel(600, star_rating=4, amenities=["pool"]),
        ]
        result = _select_best_rated_hotel(options)
        assert len(result) == 1
        assert result[0].star_rating == 5


class TestDataSources:
    def test_collect_data_sources(self):
        ci = _make_composer_input()
        sources = _collect_data_sources(ci)
        assert len(sources) == 5
        assert "flights:live" in sources
        assert "transport:rag" in sources

    def test_count_mock_sources_none(self):
        sources = ["flights:live", "hotels:live", "transport:rag"]
        assert _count_mock_sources(sources) == 0

    def test_count_mock_sources_some(self):
        sources = ["flights:mock", "hotels:live", "transport:mock"]
        assert _count_mock_sources(sources) == 2


class TestConfidenceScore:
    def test_full_confidence_no_mocks_no_deviation(self):
        sources = ["flights:live", "hotels:live"]
        score = _compute_confidence(sources, 5000.0, 5000.0)
        assert score == 1.0

    def test_reduced_by_mock_sources(self):
        sources = ["flights:mock", "hotels:mock", "transport:live"]
        score = _compute_confidence(sources, 5000.0, 5000.0)
        assert abs(score - 0.8) < 0.01

    def test_reduced_by_deviation(self):
        sources = ["flights:live"]
        # 20% deviation → 0.2 * 0.5 = 0.1 reduction
        score = _compute_confidence(sources, 6000.0, 5000.0)
        assert abs(score - 0.9) < 0.01

    def test_clamped_to_zero(self):
        sources = [f"s{i}:mock" for i in range(15)]
        score = _compute_confidence(sources, 10000.0, 5000.0)
        assert score == 0.0

    def test_confidence_in_range(self):
        sources = ["flights:mock", "hotels:mock"]
        score = _compute_confidence(sources, 5500.0, 5000.0)
        assert 0.0 <= score <= 1.0


class TestBudgetAdherence:
    def test_within_tolerance(self):
        assert _check_budget_adherence(5000.0, 5000.0) is True
        assert _check_budget_adherence(5400.0, 5000.0) is True  # 8%
        assert _check_budget_adherence(4600.0, 5000.0) is True  # 8%

    def test_exceeds_tolerance(self):
        assert _check_budget_adherence(5600.0, 5000.0) is False  # 12%
        assert _check_budget_adherence(4400.0, 5000.0) is False  # 12%

    def test_zero_budget(self):
        assert _check_budget_adherence(100.0, 0.0) is False


# ---------------------------------------------------------------------------
# Integration tests for ComposerAgent.compose
# ---------------------------------------------------------------------------


class TestComposerAgentCompose:
    async def test_produces_both_plans(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        assert result.cost_optimized is not None
        assert result.experience_optimized is not None
        assert result.cost_optimized.plan_type == "cost_optimized"
        assert result.experience_optimized.plan_type == "experience_optimized"

    async def test_cost_breakdown_sums_correctly(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        for plan in [result.cost_optimized, result.experience_optimized]:
            assert plan is not None
            cb = plan.cost_breakdown
            expected_total = cb.flights + cb.accommodation + cb.transport + cb.activities + cb.food + cb.miscellaneous
            assert abs(expected_total - plan.total_cost) < 0.02

    async def test_confidence_score_in_range(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        for plan in [result.cost_optimized, result.experience_optimized]:
            assert plan is not None
            assert 0.0 <= plan.confidence_score <= 1.0

    async def test_data_sources_tracked(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        for plan in [result.cost_optimized, result.experience_optimized]:
            assert plan is not None
            assert len(plan.data_sources) > 0
            assert any("flights" in s for s in plan.data_sources)

    async def test_mock_sources_reduce_confidence(self):
        agent = ComposerAgent()
        ci_live = _make_composer_input(budget=5000.0)
        ci_mock = _make_composer_input(
            budget=5000.0,
            flight_source="mock",
            hotel_source="mock",
            activity_cost_source="mock",
            activity_exp_source="mock",
        )

        result_live = await agent.compose(ci_live)
        result_mock = await agent.compose(ci_mock)

        assert result_live.cost_optimized is not None
        assert result_mock.cost_optimized is not None
        assert result_mock.cost_optimized.confidence_score < result_live.cost_optimized.confidence_score

    async def test_cost_plan_selects_cheapest(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        assert result.cost_optimized is not None
        # Cheapest flight is 400
        assert result.cost_optimized.flight_details[0].price == 400.0
        # Cheapest hotel is 300
        assert result.cost_optimized.hotel_details[0].total_cost == 300.0

    async def test_experience_plan_selects_best_rated(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        assert result.experience_optimized is not None
        # Best-rated flight: 0 stops, 300 min
        assert result.experience_optimized.flight_details[0].stops == 0
        # Best-rated hotel: 5 stars
        assert result.experience_optimized.hotel_details[0].star_rating == 5

    async def test_request_id_and_generated_at(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        assert result.request_id is not None
        assert len(result.request_id) > 0
        assert result.generated_at is not None

    async def test_status_success_when_within_budget(self):
        # Build a scenario where both plans are within ±10% of budget.
        # We control all component costs and set budget to match.
        agent = ComposerAgent()
        ci = _make_composer_input(budget=1200.0)
        # Override all options so both plans have similar totals near 1200
        ci.flight_results.cheapest_options = [
            _make_flight(350.0, stops=1, duration=480),
            _make_flight(360.0, stops=0, duration=360),
            _make_flight(370.0, stops=2, duration=600),
        ]
        ci.flight_results.best_rated_options = [
            _make_flight(360.0, stops=0, duration=300),
            _make_flight(370.0, stops=0, duration=320),
            _make_flight(380.0, stops=1, duration=350),
        ]
        ci.hotel_results.cost_options = [
            _make_hotel(300.0, star_rating=3),
            _make_hotel(320.0, star_rating=3),
        ]
        ci.hotel_results.experience_options = [
            _make_hotel(310.0, star_rating=5, amenities=["pool", "spa"]),
            _make_hotel(320.0, star_rating=4, amenities=["pool"]),
        ]
        ci.transport_results.options = [
            _make_transport_option("public_transport", 80.0, convenience=2),
            _make_transport_option("taxi", 90.0, convenience=5),
        ]
        ci.activity_results_cost = _make_activity_results(150.0, 80.0)
        ci.activity_results_experience = _make_activity_results(160.0, 85.0)
        # cost plan: 350+300+80+150+80+misc(180) = 1140 → 5% under 1200 → OK
        # exp plan: 360+310+90+160+85+misc(180) = 1185 → 1.25% under 1200 → OK
        result = await agent.compose(ci)
        assert result.status == "success"

    async def test_both_plans_within_budget_gives_success(self):
        """When both plans are within ±10% of budget, status is 'success'."""
        agent = ComposerAgent()
        ci = _make_composer_input(budget=1200.0)
        ci.budget_allocation = BudgetAllocation(
            total_budget=1200.0,
            flights=400.0,
            accommodation=300.0,
            transport=100.0,
            activities=180.0,
            food=90.0,
            miscellaneous=130.0,
        )
        # Make both plans have similar costs near 1200
        ci.flight_results.cheapest_options = [
            _make_flight(350.0), _make_flight(360.0), _make_flight(370.0),
        ]
        ci.flight_results.best_rated_options = [
            _make_flight(360.0, stops=0, duration=300),
            _make_flight(370.0, stops=0, duration=320),
            _make_flight(380.0, stops=1, duration=350),
        ]
        ci.hotel_results.cost_options = [
            _make_hotel(300.0, star_rating=3), _make_hotel(310.0, star_rating=3),
        ]
        ci.hotel_results.experience_options = [
            _make_hotel(310.0, star_rating=5, amenities=["pool", "spa"]),
            _make_hotel(320.0, star_rating=4, amenities=["pool"]),
        ]
        ci.transport_results.options = [
            _make_transport_option("public_transport", 80.0, convenience=2),
            _make_transport_option("taxi", 90.0, convenience=5),
        ]
        ci.activity_results_cost = _make_activity_results(150.0, 80.0)
        ci.activity_results_experience = _make_activity_results(160.0, 85.0)
        # cost plan: 350+300+80+150+80+130 = 1090 → 9.2% under → OK
        # exp plan: 360+310+90+160+85+130 = 1135 → 5.4% under → OK
        result = await agent.compose(ci)
        assert result.status == "success"

    async def test_status_partial_when_over_budget(self):
        # Set budget so plans clearly exceed it by >10%
        budget = 500.0
        agent = ComposerAgent()
        ci = _make_composer_input(budget=budget)
        ci.budget_allocation = BudgetAllocation(
            total_budget=budget,
            flights=150.0,
            accommodation=120.0,
            transport=60.0,
            activities=50.0,
            food=40.0,
            miscellaneous=80.0,
        )
        # Flight/hotel costs are much higher than budget
        # cost plan: 400+300+100+180+90+80 = 1150 → 130% over 500 → partial
        result = await agent.compose(ci)
        assert result.status == "partial"
        assert len(result.warnings) > 0

    async def test_currency_propagated(self):
        agent = ComposerAgent()
        ci = _make_composer_input(budget=5000.0)
        result = await agent.compose(ci)

        assert result.cost_optimized is not None
        assert result.cost_optimized.currency == "USD"
