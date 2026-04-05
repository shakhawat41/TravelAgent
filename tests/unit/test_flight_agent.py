"""Unit tests for FlightAgent — flight search and ranking with mocked provider."""

from datetime import date, datetime, timedelta, timezone
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from travel_planner.integrations.base_provider import BaseFlightProvider
from travel_planner.models.agent_models import FlightResults, RouteSegment
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelersInfo, TravelRequest
from travel_planner.travel_agents.flight_agent import (
    FlightAgent,
    _build_route_segments,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _make_request(
    destinations: list[str] | None = None,
    budget: float = 5000.0,
    adults: int = 2,
    children: int = 0,
    start_date: date | None = None,
    end_date: date | None = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Paris"],
        travelers=TravelersInfo(adults=adults, children=children),
        start_date=start_date or date(2025, 8, 1),
        end_date=end_date or date(2025, 8, 8),
    )


def _make_allocation(budget: float = 5000.0, flights: float = 1500.0) -> BudgetAllocation:
    remaining = budget - flights
    misc = budget * 0.05
    remaining_after_misc = remaining - misc
    return BudgetAllocation(
        total_budget=budget,
        feasible=True,
        flights=flights,
        accommodation=round(remaining_after_misc * 0.4, 2),
        transport=round(remaining_after_misc * 0.1, 2),
        activities=round(remaining_after_misc * 0.25, 2),
        food=round(remaining_after_misc * 0.25, 2),
        miscellaneous=round(
            budget
            - flights
            - round(remaining_after_misc * 0.4, 2)
            - round(remaining_after_misc * 0.1, 2)
            - round(remaining_after_misc * 0.25, 2)
            - round(remaining_after_misc * 0.25, 2),
            2,
        ),
    )


def _mock_flight_data(
    origin: str = "HOME",
    destination: str = "Paris",
    departure_date: date | None = None,
    num_passengers: int = 2,
    data_source: str = "mock",
) -> dict:
    """Return a realistic mock provider response dict."""
    dep = departure_date or date(2025, 8, 1)
    dep_dt = datetime.combine(dep, datetime.min.time()).replace(tzinfo=timezone.utc)
    return {
        "origin": origin,
        "destination": destination,
        "departure_date": dep.isoformat(),
        "data_source": data_source,
        "options": [
            {
                "airline": "BudgetAir",
                "departure_time": dep_dt.replace(hour=6).isoformat(),
                "arrival_time": (dep_dt.replace(hour=6) + timedelta(hours=8)).isoformat(),
                "price": 180.0 * num_passengers,
                "currency": "USD",
                "stops": 2,
                "duration_minutes": 480,
                "data_source": data_source,
            },
            {
                "airline": "SkyWay",
                "departure_time": dep_dt.replace(hour=10).isoformat(),
                "arrival_time": (dep_dt.replace(hour=10) + timedelta(hours=5)).isoformat(),
                "price": 320.0 * num_passengers,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 300,
                "data_source": data_source,
            },
            {
                "airline": "GlobalAir",
                "departure_time": dep_dt.replace(hour=14).isoformat(),
                "arrival_time": (dep_dt.replace(hour=14) + timedelta(hours=7)).isoformat(),
                "price": 245.0 * num_passengers,
                "currency": "USD",
                "stops": 1,
                "duration_minutes": 420,
                "data_source": data_source,
            },
            {
                "airline": "PremiumWings",
                "departure_time": dep_dt.replace(hour=18).isoformat(),
                "arrival_time": (dep_dt.replace(hour=18) + timedelta(hours=4)).isoformat(),
                "price": 450.0 * num_passengers,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 240,
                "data_source": data_source,
            },
        ],
    }


class MockFlightProviderForTest(BaseFlightProvider):
    """A mock flight provider that returns configurable data."""

    def __init__(self, data_source: str = "mock") -> None:
        self._data_source = data_source
        self.call_count = 0
        self.calls: list[dict] = []

    async def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: date,
        return_date: Optional[date],
        num_passengers: int,
    ) -> dict:
        self.call_count += 1
        self.calls.append(
            {
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date,
                "return_date": return_date,
                "num_passengers": num_passengers,
            }
        )
        return _mock_flight_data(
            origin=origin,
            destination=destination,
            departure_date=departure_date,
            num_passengers=num_passengers,
            data_source=self._data_source,
        )


# ── Route segment building tests ────────────────────────────────────


class TestBuildRouteSegments:
    """Tests for _build_route_segments."""

    def test_single_destination_round_trip(self):
        request = _make_request(destinations=["Paris"])
        segments = _build_route_segments(request)

        assert len(segments) == 2
        assert segments[0].origin == "HOME"
        assert segments[0].destination == "Paris"
        assert segments[0].departure_date == request.start_date
        assert segments[0].return_date == request.end_date
        assert segments[1].origin == "Paris"
        assert segments[1].destination == "HOME"
        assert segments[1].departure_date == request.end_date

    def test_multi_city_routing(self):
        request = _make_request(destinations=["Paris", "Rome", "Berlin"])
        segments = _build_route_segments(request)

        # Should have 4 segments: HOME→Paris, Paris→Rome, Rome→Berlin, Berlin→HOME
        assert len(segments) == 4
        assert segments[0].origin == "HOME"
        assert segments[0].destination == "Paris"
        assert segments[1].origin == "Paris"
        assert segments[1].destination == "Rome"
        assert segments[2].origin == "Rome"
        assert segments[2].destination == "Berlin"
        assert segments[3].origin == "Berlin"
        assert segments[3].destination == "HOME"

    def test_two_city_routing(self):
        request = _make_request(destinations=["Tokyo", "Osaka"])
        segments = _build_route_segments(request)

        assert len(segments) == 3
        assert segments[0].origin == "HOME"
        assert segments[0].destination == "Tokyo"
        assert segments[1].origin == "Tokyo"
        assert segments[1].destination == "Osaka"
        assert segments[2].origin == "Osaka"
        assert segments[2].destination == "HOME"
        assert segments[2].departure_date == request.end_date


# ── FlightAgent search tests ────────────────────────────────────────


class TestFlightAgentSearch:
    """Tests for FlightAgent.search()."""

    @pytest.mark.asyncio
    async def test_returns_at_least_3_cheapest_options(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.cheapest_options) >= 3

    @pytest.mark.asyncio
    async def test_returns_at_least_3_best_rated_options(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.best_rated_options) >= 3

    @pytest.mark.asyncio
    async def test_cheapest_sorted_by_price(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        prices = [o.price for o in result.cheapest_options]
        assert prices == sorted(prices)

    @pytest.mark.asyncio
    async def test_best_rated_sorted_by_stops_then_duration(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        keys = [(o.stops, o.duration_minutes) for o in result.best_rated_options]
        assert keys == sorted(keys)

    @pytest.mark.asyncio
    async def test_data_source_propagated_from_provider(self):
        provider = MockFlightProviderForTest(data_source="mock")
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert result.data_source == "mock"
        for opt in result.cheapest_options:
            assert opt.data_source == "mock"

    @pytest.mark.asyncio
    async def test_live_data_source_propagated(self):
        provider = MockFlightProviderForTest(data_source="live")
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert result.data_source == "live"

    @pytest.mark.asyncio
    async def test_round_trip_creates_correct_segments(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.routes) == 2
        assert result.routes[0].origin == "HOME"
        assert result.routes[0].destination == "Paris"
        assert result.routes[1].origin == "Paris"
        assert result.routes[1].destination == "HOME"

    @pytest.mark.asyncio
    async def test_multi_city_creates_correct_segments(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris", "Rome", "Berlin"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.routes) == 4
        assert result.routes[0].destination == "Paris"
        assert result.routes[1].origin == "Paris"
        assert result.routes[1].destination == "Rome"
        assert result.routes[2].origin == "Rome"
        assert result.routes[2].destination == "Berlin"
        assert result.routes[3].origin == "Berlin"
        assert result.routes[3].destination == "HOME"

    @pytest.mark.asyncio
    async def test_provider_called_for_each_segment(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris", "Rome"])
        allocation = _make_allocation()

        await agent.search(request, allocation)

        # 3 segments: HOME→Paris, Paris→Rome, Rome→HOME
        assert provider.call_count == 3

    @pytest.mark.asyncio
    async def test_works_without_llm(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider, llm=None)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert isinstance(result, FlightResults)
        assert len(result.cheapest_options) >= 3
        assert len(result.best_rated_options) >= 3

    @pytest.mark.asyncio
    async def test_result_is_valid_flight_results(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert isinstance(result, FlightResults)
        assert len(result.routes) >= 1
        for opt in result.cheapest_options:
            assert opt.airline
            assert opt.price >= 0
            assert opt.stops >= 0
            assert opt.duration_minutes >= 0

    @pytest.mark.asyncio
    async def test_num_passengers_passed_to_provider(self):
        provider = MockFlightProviderForTest()
        agent = FlightAgent(flight_provider=provider)
        request = _make_request(destinations=["Paris"], adults=3, children=1)
        allocation = _make_allocation()

        await agent.search(request, allocation)

        for call in provider.calls:
            assert call["num_passengers"] == 4
