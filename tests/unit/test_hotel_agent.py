"""Unit tests for HotelAgent — hotel search and ranking with mocked provider."""

from datetime import date, timedelta
from typing import Optional

import pytest

from travel_planner.integrations.base_provider import BaseHotelProvider
from travel_planner.models.agent_models import HotelResults
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelersInfo, TravelRequest
from travel_planner.travel_agents.hotel_agent import (
    HotelAgent,
    _build_destination_stays,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _make_request(
    destinations: list[str] | None = None,
    budget: float = 5000.0,
    adults: int = 2,
    children: int = 0,
    start_date: date | None = None,
    end_date: date | None = None,
    hotel_class: int | None = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Paris"],
        travelers=TravelersInfo(adults=adults, children=children),
        start_date=start_date or date(2025, 8, 1),
        end_date=end_date or date(2025, 8, 8),
        hotel_class=hotel_class,
    )


def _make_allocation(budget: float = 5000.0, accommodation: float = 1500.0) -> BudgetAllocation:
    remaining = budget - accommodation
    misc = budget * 0.05
    remaining_after_misc = remaining - misc
    return BudgetAllocation(
        total_budget=budget,
        feasible=True,
        flights=round(remaining_after_misc * 0.4, 2),
        accommodation=accommodation,
        transport=round(remaining_after_misc * 0.1, 2),
        activities=round(remaining_after_misc * 0.25, 2),
        food=round(remaining_after_misc * 0.25, 2),
        miscellaneous=round(
            budget
            - accommodation
            - round(remaining_after_misc * 0.4, 2)
            - round(remaining_after_misc * 0.1, 2)
            - round(remaining_after_misc * 0.25, 2)
            - round(remaining_after_misc * 0.25, 2),
            2,
        ),
    )


def _mock_hotel_data(
    city: str = "Paris",
    checkin_date: date | None = None,
    checkout_date: date | None = None,
    data_source: str = "mock",
) -> dict:
    """Return a realistic mock provider response dict."""
    checkin = checkin_date or date(2025, 8, 1)
    checkout = checkout_date or date(2025, 8, 8)
    nights = max((checkout - checkin).days, 1)
    return {
        "city": city,
        "checkin_date": checkin.isoformat(),
        "checkout_date": checkout.isoformat(),
        "data_source": data_source,
        "options": [
            {
                "name": "Budget Inn Express",
                "star_rating": 2,
                "price_per_night": 55.0,
                "total_cost": 55.0 * nights,
                "currency": "USD",
                "location": f"Downtown {city}",
                "amenities": ["wifi", "breakfast"],
                "data_source": data_source,
            },
            {
                "name": "City Comfort Hotel",
                "star_rating": 3,
                "price_per_night": 95.0,
                "total_cost": 95.0 * nights,
                "currency": "USD",
                "location": f"Central {city}",
                "amenities": ["wifi", "pool", "breakfast", "gym"],
                "data_source": data_source,
            },
            {
                "name": "Grand Plaza Resort",
                "star_rating": 4,
                "price_per_night": 175.0,
                "total_cost": 175.0 * nights,
                "currency": "USD",
                "location": f"Waterfront {city}",
                "amenities": ["wifi", "pool", "spa", "restaurant", "gym"],
                "data_source": data_source,
            },
            {
                "name": "The Royal Meridian",
                "star_rating": 5,
                "price_per_night": 320.0,
                "total_cost": 320.0 * nights,
                "currency": "USD",
                "location": f"Premium District {city}",
                "amenities": ["wifi", "pool", "spa", "restaurant", "gym", "concierge", "valet"],
                "data_source": data_source,
            },
        ],
    }


class MockHotelProviderForTest(BaseHotelProvider):
    """A mock hotel provider that returns configurable data."""

    def __init__(self, data_source: str = "mock") -> None:
        self._data_source = data_source
        self.call_count = 0
        self.calls: list[dict] = []

    async def search_hotels(
        self,
        city: str,
        checkin_date: date,
        checkout_date: date,
        max_price_per_night: Optional[float] = None,
        star_rating: Optional[int] = None,
    ) -> dict:
        self.call_count += 1
        self.calls.append(
            {
                "city": city,
                "checkin_date": checkin_date,
                "checkout_date": checkout_date,
                "max_price_per_night": max_price_per_night,
                "star_rating": star_rating,
            }
        )
        return _mock_hotel_data(
            city=city,
            checkin_date=checkin_date,
            checkout_date=checkout_date,
            data_source=self._data_source,
        )


# ── DestinationStay building tests ──────────────────────────────────


class TestBuildDestinationStays:
    """Tests for _build_destination_stays."""

    def test_single_destination(self):
        request = _make_request(destinations=["Paris"])
        stays = _build_destination_stays(request)

        assert len(stays) == 1
        assert stays[0].city == "Paris"
        assert stays[0].checkin_date == request.start_date
        assert stays[0].checkout_date == request.end_date
        assert stays[0].nights == 7

    def test_multi_destination_splits_days(self):
        request = _make_request(
            destinations=["Paris", "Rome"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 9),
        )
        stays = _build_destination_stays(request)

        assert len(stays) == 2
        assert stays[0].city == "Paris"
        assert stays[1].city == "Rome"
        # Last destination gets remaining days up to end_date
        assert stays[1].checkout_date == request.end_date

    def test_three_destinations(self):
        request = _make_request(
            destinations=["Paris", "Rome", "Berlin"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 10),
        )
        stays = _build_destination_stays(request)

        assert len(stays) == 3
        assert stays[0].city == "Paris"
        assert stays[1].city == "Rome"
        assert stays[2].city == "Berlin"
        assert stays[2].checkout_date == request.end_date


# ── HotelAgent search tests ─────────────────────────────────────────


class TestHotelAgentSearch:
    """Tests for HotelAgent.search()."""

    @pytest.mark.asyncio
    async def test_returns_at_least_2_cost_options(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.cost_options) >= 2

    @pytest.mark.asyncio
    async def test_returns_at_least_2_experience_options(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert len(result.experience_options) >= 2

    @pytest.mark.asyncio
    async def test_cost_options_sorted_by_price(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        prices = [o.price_per_night for o in result.cost_options]
        assert prices == sorted(prices)

    @pytest.mark.asyncio
    async def test_experience_options_sorted_by_quality(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        keys = [(-o.star_rating, -len(o.amenities)) for o in result.experience_options]
        assert keys == sorted(keys)

    @pytest.mark.asyncio
    async def test_data_source_propagated_from_provider(self):
        provider = MockHotelProviderForTest(data_source="mock")
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert result.data_source == "mock"
        for opt in result.cost_options:
            assert opt.data_source == "mock"

    @pytest.mark.asyncio
    async def test_live_data_source_propagated(self):
        provider = MockHotelProviderForTest(data_source="live")
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert result.data_source == "live"

    @pytest.mark.asyncio
    async def test_destinations_listed_in_results(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris", "Rome"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert "Paris" in result.destinations
        assert "Rome" in result.destinations

    @pytest.mark.asyncio
    async def test_provider_called_for_each_destination(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris", "Rome"])
        allocation = _make_allocation()

        await agent.search(request, allocation)

        assert provider.call_count == 2
        cities_called = [c["city"] for c in provider.calls]
        assert "Paris" in cities_called
        assert "Rome" in cities_called

    @pytest.mark.asyncio
    async def test_works_without_llm(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider, llm=None)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert isinstance(result, HotelResults)
        assert len(result.cost_options) >= 2
        assert len(result.experience_options) >= 2

    @pytest.mark.asyncio
    async def test_result_is_valid_hotel_results(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        assert isinstance(result, HotelResults)
        for opt in result.cost_options:
            assert opt.name
            assert opt.star_rating >= 1
            assert opt.price_per_night >= 0
            assert opt.total_cost >= 0

    @pytest.mark.asyncio
    async def test_hotel_class_filter_applied(self):
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        request = _make_request(destinations=["Paris"], hotel_class=4)
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        # All experience options should be >= 4 stars (filter applied)
        for opt in result.experience_options:
            assert opt.star_rating >= 4

    @pytest.mark.asyncio
    async def test_hotel_class_filter_fallback_when_too_restrictive(self):
        """If hotel_class filter removes all options, originals are returned."""
        provider = MockHotelProviderForTest()
        agent = HotelAgent(hotel_provider=provider)
        # hotel_class=5 should still return results (Royal Meridian is 5-star)
        request = _make_request(destinations=["Paris"], hotel_class=5)
        allocation = _make_allocation()

        result = await agent.search(request, allocation)

        # Should still have at least 2 options (padded if needed)
        assert len(result.cost_options) >= 2
        assert len(result.experience_options) >= 2
