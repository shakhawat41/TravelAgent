"""Unit tests for ActivitiesAgent — activity planning with mocked providers and RAG."""

from datetime import date
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from travel_planner.models.agent_models import ActivityResults, DaySchedule
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import (
    FoodPreference,
    TravelersInfo,
    TravelRequest,
)
from travel_planner.travel_agents.activities_agent import (
    ActivitiesAgent,
    _DEFAULT_FOOD_COSTS,
    _PLAN_FOOD_COSTS,
    _get_food_cost_per_person,
    _is_outdoor_unfriendly,
    _parse_activities,
    _parse_rag_food_data,
    _parse_weather,
    _select_activity,
    _split_destinations,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _make_request(
    destinations: list[str] | None = None,
    budget: float = 5000.0,
    adults: int = 2,
    children: int = 0,
    start_date: date | None = None,
    end_date: date | None = None,
    food_preference: Optional[FoodPreference] = None,
    activity_interests: list[str] | None = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Dubai"],
        travelers=TravelersInfo(adults=adults, children=children),
        start_date=start_date or date(2025, 8, 1),
        end_date=end_date or date(2025, 8, 8),
        food_preference=food_preference,
        activity_interests=activity_interests or ["history", "nature"],
    )


def _make_allocation(budget: float = 5000.0, activities: float = 500.0) -> BudgetAllocation:
    remaining = budget - activities
    misc = budget * 0.05
    remaining_after_misc = remaining - misc
    return BudgetAllocation(
        total_budget=budget,
        feasible=True,
        flights=round(remaining_after_misc * 0.4, 2),
        accommodation=round(remaining_after_misc * 0.3, 2),
        transport=round(remaining_after_misc * 0.15, 2),
        activities=activities,
        food=round(remaining_after_misc * 0.15, 2),
        miscellaneous=round(
            budget
            - activities
            - round(remaining_after_misc * 0.4, 2)
            - round(remaining_after_misc * 0.3, 2)
            - round(remaining_after_misc * 0.15, 2)
            - round(remaining_after_misc * 0.15, 2),
            2,
        ),
    )


def _make_mock_activity_provider(activities: list[dict] | None = None) -> AsyncMock:
    """Create a mock activity provider returning configurable activities."""
    provider = AsyncMock()
    default_activities = [
        {
            "name": "Historical Walking Tour",
            "estimated_cost": 25.0,
            "duration_hours": 3.0,
            "category": "history",
            "data_source": "mock",
        },
        {
            "name": "National Museum",
            "estimated_cost": 15.0,
            "duration_hours": 2.0,
            "category": "culture",
            "data_source": "mock",
        },
        {
            "name": "Street Food Tour",
            "estimated_cost": 35.0,
            "duration_hours": 2.5,
            "category": "food",
            "data_source": "mock",
        },
        {
            "name": "Sunset Cruise",
            "estimated_cost": 60.0,
            "duration_hours": 2.0,
            "category": "adventure",
            "data_source": "mock",
        },
        {
            "name": "Botanical Gardens",
            "estimated_cost": 0.0,
            "duration_hours": 1.5,
            "category": "nature",
            "data_source": "mock",
        },
        {
            "name": "Local Market Shopping",
            "estimated_cost": 10.0,
            "duration_hours": 2.0,
            "category": "shopping",
            "data_source": "mock",
        },
    ]
    act = activities if activities is not None else default_activities
    provider.search_activities.return_value = {
        "city": "Dubai",
        "interests": [],
        "activities": act,
        "data_source": "mock",
    }
    return provider


def _make_mock_rag(return_chunks: list[dict] | None = None) -> MagicMock:
    """Create a mock RAG service."""
    rag = MagicMock()
    rag.retrieve_context.return_value = return_chunks if return_chunks is not None else []
    return rag


def _make_mock_weather_provider(forecasts: list[dict] | None = None) -> AsyncMock:
    """Create a mock weather provider."""
    provider = AsyncMock()
    default_forecasts = [
        {"date": "2025-08-01", "condition": "Sunny"},
        {"date": "2025-08-02", "condition": "Partly Cloudy"},
        {"date": "2025-08-03", "condition": "Rain"},
        {"date": "2025-08-04", "condition": "Sunny"},
        {"date": "2025-08-05", "condition": "Cloudy"},
        {"date": "2025-08-06", "condition": "Sunny"},
        {"date": "2025-08-07", "condition": "Light Rain"},
    ]
    fc = forecasts if forecasts is not None else default_forecasts
    provider.get_forecast.return_value = {
        "city": "Dubai",
        "forecasts": fc,
        "data_source": "mock",
    }
    return provider


def _make_rag_food_chunks(cost: float = 20.0) -> list[dict]:
    """Build RAG chunks with food cost metadata."""
    return [
        {
            "id": "chunk_1",
            "content": "Food cost data",
            "metadata": {"food_cost_per_day": cost},
            "distance": 0.1,
        }
    ]


# ── _parse_activities tests ─────────────────────────────────────────


class TestParseActivities:
    def test_extracts_activities_list(self):
        raw = {"activities": [{"name": "A"}, {"name": "B"}]}
        assert len(_parse_activities(raw)) == 2

    def test_empty_when_no_key(self):
        assert _parse_activities({}) == []


# ── _parse_weather tests ────────────────────────────────────────────


class TestParseWeather:
    def test_builds_date_condition_map(self):
        raw = {"forecasts": [{"date": "2025-08-01", "condition": "Sunny"}]}
        result = _parse_weather(raw)
        assert result == {"2025-08-01": "Sunny"}

    def test_empty_forecasts(self):
        assert _parse_weather({"forecasts": []}) == {}

    def test_missing_forecasts_key(self):
        assert _parse_weather({}) == {}


# ── _is_outdoor_unfriendly tests ────────────────────────────────────


class TestIsOutdoorUnfriendly:
    def test_rain_is_unfriendly(self):
        assert _is_outdoor_unfriendly("Rain") is True

    def test_sunny_is_friendly(self):
        assert _is_outdoor_unfriendly("Sunny") is False

    def test_heavy_rain_is_unfriendly(self):
        assert _is_outdoor_unfriendly("Heavy Rain") is True

    def test_partly_cloudy_is_friendly(self):
        assert _is_outdoor_unfriendly("Partly Cloudy") is False


# ── _parse_rag_food_data tests ──────────────────────────────────────


class TestParseRagFoodData:
    def test_extracts_food_cost(self):
        chunks = _make_rag_food_chunks(22.0)
        assert _parse_rag_food_data(chunks) == 22.0

    def test_returns_none_for_empty(self):
        assert _parse_rag_food_data([]) is None

    def test_returns_none_for_no_matching_key(self):
        chunks = [{"id": "c1", "content": "text", "metadata": {"other": 10}, "distance": 0.1}]
        assert _parse_rag_food_data(chunks) is None


# ── _get_food_cost_per_person tests ─────────────────────────────────


class TestGetFoodCostPerPerson:
    def test_rag_data_takes_priority(self):
        result = _get_food_cost_per_person("cost_optimized", "budget", 18.0)
        assert result == 18.0

    def test_food_preference_used_when_no_rag(self):
        result = _get_food_cost_per_person("cost_optimized", "premium", None)
        assert result == _DEFAULT_FOOD_COSTS["premium"]

    def test_plan_type_default_when_no_rag_no_pref(self):
        result = _get_food_cost_per_person("cost_optimized", None, None)
        assert result == _PLAN_FOOD_COSTS["cost_optimized"]

    def test_experience_optimized_default(self):
        result = _get_food_cost_per_person("experience_optimized", None, None)
        assert result == _PLAN_FOOD_COSTS["experience_optimized"]


# ── _split_destinations tests ───────────────────────────────────────


class TestSplitDestinations:
    def test_single_destination(self):
        request = _make_request(destinations=["Dubai"])
        result = _split_destinations(request)
        assert len(result) == 1
        assert result[0].city == "Dubai"
        assert result[0].days == 7

    def test_two_destinations_split_evenly(self):
        request = _make_request(
            destinations=["Dubai", "Paris"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 7),
        )
        result = _split_destinations(request)
        assert len(result) == 2
        assert result[0].days == 3
        assert result[1].days == 3  # 6 - 3 = 3

    def test_last_destination_gets_remainder(self):
        request = _make_request(
            destinations=["Dubai", "Paris"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 8),
        )
        result = _split_destinations(request)
        assert result[0].days == 3
        assert result[1].days == 4  # 7 - 3 = 4


# ── _select_activity tests ─────────────────────────────────────────


class TestSelectActivity:
    def _sample_activities(self):
        return [
            {"name": "Free Park", "estimated_cost": 0.0, "duration_hours": 1.5, "category": "nature"},
            {"name": "Museum", "estimated_cost": 15.0, "duration_hours": 2.0, "category": "culture"},
            {"name": "Cruise", "estimated_cost": 60.0, "duration_hours": 2.0, "category": "adventure"},
        ]

    def test_cost_optimized_picks_cheapest(self):
        activities = self._sample_activities()
        entry = _select_activity(activities, "morning", "cost_optimized", set())
        assert entry.name == "Free Park"

    def test_experience_optimized_picks_most_expensive(self):
        activities = self._sample_activities()
        entry = _select_activity(activities, "morning", "experience_optimized", set())
        assert entry.name == "Cruise"

    def test_avoids_used_names(self):
        activities = self._sample_activities()
        used = {"Free Park"}
        entry = _select_activity(activities, "afternoon", "cost_optimized", used)
        assert entry.name != "Free Park"

    def test_empty_activities_returns_default(self):
        entry = _select_activity([], "morning", "cost_optimized", set())
        assert "exploration" in entry.name.lower()
        assert entry.data_source == "default"

    def test_bad_weather_deprioritizes_outdoor(self):
        activities = self._sample_activities()
        entry = _select_activity(activities, "morning", "cost_optimized", set(), "Rain")
        # Should pick Museum (cheapest indoor) instead of Free Park (nature/outdoor)
        assert entry.name == "Museum"


# ── ActivitiesAgent.plan tests ──────────────────────────────────────


class TestActivitiesAgentPlan:
    @pytest.mark.asyncio
    async def test_returns_activity_results(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert isinstance(result, ActivityResults)

    @pytest.mark.asyncio
    async def test_itinerary_has_correct_day_count(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])  # 7 days
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert len(result.itinerary) == 7

    @pytest.mark.asyncio
    async def test_each_day_has_three_slots(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        for day in result.itinerary:
            assert day.morning is not None
            assert day.afternoon is not None
            assert day.evening is not None

    @pytest.mark.asyncio
    async def test_day_numbers_are_sequential(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        for i, day in enumerate(result.itinerary):
            assert day.day == i + 1

    @pytest.mark.asyncio
    async def test_cost_optimized_uses_budget_food(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()  # No RAG data → falls back to plan type default
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"], adults=1, children=0)
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        # $15/person/day for cost_optimized, 1 traveler
        for day in result.itinerary:
            assert day.food_cost == 15.0

    @pytest.mark.asyncio
    async def test_experience_optimized_uses_moderate_food(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"], adults=1, children=0)
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "experience_optimized")

        # $30/person/day for experience_optimized, 1 traveler
        for day in result.itinerary:
            assert day.food_cost == 30.0

    @pytest.mark.asyncio
    async def test_food_cost_scales_with_travelers(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"], adults=2, children=1)
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        # $15/person/day × 3 travelers = $45/day
        for day in result.itinerary:
            assert day.food_cost == 45.0

    @pytest.mark.asyncio
    async def test_total_food_cost_is_sum_of_daily(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        expected = sum(day.food_cost for day in result.itinerary)
        assert result.total_food_cost == round(expected, 2)

    @pytest.mark.asyncio
    async def test_total_activity_cost_is_sum_of_daily(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        expected = sum(
            day.morning.estimated_cost + day.afternoon.estimated_cost + day.evening.estimated_cost
            for day in result.itinerary
        )
        assert result.total_activity_cost == round(expected, 2)

    @pytest.mark.asyncio
    async def test_multi_destination_splits_days(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(
            destinations=["Dubai", "Paris"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 8),
        )
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert len(result.itinerary) == 7
        dubai_days = [d for d in result.itinerary if d.city == "Dubai"]
        paris_days = [d for d in result.itinerary if d.city == "Paris"]
        assert len(dubai_days) == 3
        assert len(paris_days) == 4

    @pytest.mark.asyncio
    async def test_rag_food_cost_used_when_available(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag(return_chunks=_make_rag_food_chunks(22.0))
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"], adults=1, children=0)
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        for day in result.itinerary:
            assert day.food_cost == 22.0

    @pytest.mark.asyncio
    async def test_food_preference_overrides_plan_default(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()  # No RAG data
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(
            destinations=["Dubai"],
            adults=1,
            children=0,
            food_preference=FoodPreference.PREMIUM,
        )
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        # Premium food preference = $40/person/day
        for day in result.itinerary:
            assert day.food_cost == 40.0

    @pytest.mark.asyncio
    async def test_weather_provider_used_when_available(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        weather = _make_mock_weather_provider()
        agent = ActivitiesAgent(
            activity_provider=provider, rag_service=rag, weather_provider=weather,
        )
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        await agent.plan(request, allocation, "cost_optimized")

        weather.get_forecast.assert_called_once()

    @pytest.mark.asyncio
    async def test_works_without_weather_provider(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(
            activity_provider=provider, rag_service=rag, weather_provider=None,
        )
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert isinstance(result, ActivityResults)

    @pytest.mark.asyncio
    async def test_works_without_llm(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(
            activity_provider=provider, rag_service=rag, llm=None,
        )
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert isinstance(result, ActivityResults)

    @pytest.mark.asyncio
    async def test_data_source_reflects_mock(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        assert result.data_source == "mock"

    @pytest.mark.asyncio
    async def test_provider_called_for_each_destination(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai", "Paris", "Tokyo"])
        allocation = _make_allocation()

        await agent.plan(request, allocation, "cost_optimized")

        assert provider.search_activities.call_count == 3

    @pytest.mark.asyncio
    async def test_rag_called_for_each_destination(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai", "Paris"])
        allocation = _make_allocation()

        await agent.plan(request, allocation, "cost_optimized")

        assert rag.retrieve_context.call_count == 2

    @pytest.mark.asyncio
    async def test_cost_optimized_picks_cheaper_activities(self):
        provider = _make_mock_activity_provider()
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        cost_result = await agent.plan(request, allocation, "cost_optimized")
        exp_result = await agent.plan(request, allocation, "experience_optimized")

        assert cost_result.total_activity_cost <= exp_result.total_activity_cost

    @pytest.mark.asyncio
    async def test_provider_failure_returns_empty_activities(self):
        provider = AsyncMock()
        provider.search_activities.side_effect = Exception("API down")
        rag = _make_mock_rag()
        agent = ActivitiesAgent(activity_provider=provider, rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.plan(request, allocation, "cost_optimized")

        # Should still produce an itinerary with default activities
        assert isinstance(result, ActivityResults)
        assert len(result.itinerary) == 7
