"""Unit tests for agent output data models."""

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from travel_planner.models.agent_models import (
    RouteSegment,
    FlightOption,
    FlightResults,
    FlightSearchRequest,
    DestinationStay,
    HotelOption,
    HotelResults,
    HotelSearchRequest,
    TransportOption,
    TransportResults,
    TransportRequest,
    ActivityEntry,
    DaySchedule,
    ActivityResults,
    ActivityPlanRequest,
    DestinationDays,
)


# --- Helpers ---

def _flight_option(**overrides) -> dict:
    base = dict(
        airline="TestAir",
        departure_time="2025-08-01T08:00:00",
        arrival_time="2025-08-01T14:00:00",
        price=350.0,
        stops=1,
        duration_minutes=360,
    )
    base.update(overrides)
    return base


def _route_segment(**overrides) -> dict:
    base = dict(origin="Toronto", destination="Dubai", departure_date="2025-08-01")
    base.update(overrides)
    return base


def _hotel_option(**overrides) -> dict:
    base = dict(
        name="Grand Hotel",
        star_rating=4,
        price_per_night=120.0,
        total_cost=480.0,
        location="Downtown",
    )
    base.update(overrides)
    return base


def _activity_entry(**overrides) -> dict:
    base = dict(
        name="City Museum",
        estimated_cost=10.0,
        duration_hours=2.0,
        travel_time_minutes=15,
    )
    base.update(overrides)
    return base


# --- Flight model tests ---


class TestRouteSegment:
    def test_valid(self):
        seg = RouteSegment(**_route_segment())
        assert seg.origin == "Toronto"
        assert seg.destination == "Dubai"
        assert seg.return_date is None

    def test_with_return_date(self):
        seg = RouteSegment(**_route_segment(return_date="2025-08-10"))
        assert seg.return_date == date(2025, 8, 10)

    def test_short_origin_rejected(self):
        with pytest.raises(ValidationError):
            RouteSegment(**_route_segment(origin="T"))

    def test_short_destination_rejected(self):
        with pytest.raises(ValidationError):
            RouteSegment(**_route_segment(destination="D"))


class TestFlightOption:
    def test_valid(self):
        opt = FlightOption(**_flight_option())
        assert opt.airline == "TestAir"
        assert opt.currency == "USD"
        assert opt.data_source == "live"
        assert opt.booking_url is None

    def test_negative_price_rejected(self):
        with pytest.raises(ValidationError):
            FlightOption(**_flight_option(price=-10))

    def test_negative_stops_rejected(self):
        with pytest.raises(ValidationError):
            FlightOption(**_flight_option(stops=-1))

    def test_negative_duration_rejected(self):
        with pytest.raises(ValidationError):
            FlightOption(**_flight_option(duration_minutes=-1))

    def test_mock_data_source(self):
        opt = FlightOption(**_flight_option(data_source="mock"))
        assert opt.data_source == "mock"


class TestFlightResults:
    def _make_options(self, n=3):
        return [_flight_option() for _ in range(n)]

    def test_valid(self):
        result = FlightResults(
            routes=[_route_segment()],
            cheapest_options=self._make_options(3),
            best_rated_options=self._make_options(3),
        )
        assert len(result.cheapest_options) == 3
        assert len(result.best_rated_options) == 3
        assert result.data_source == "live"

    def test_too_few_cheapest_rejected(self):
        with pytest.raises(ValidationError):
            FlightResults(
                routes=[_route_segment()],
                cheapest_options=self._make_options(2),
                best_rated_options=self._make_options(3),
            )

    def test_too_few_best_rated_rejected(self):
        with pytest.raises(ValidationError):
            FlightResults(
                routes=[_route_segment()],
                cheapest_options=self._make_options(3),
                best_rated_options=self._make_options(2),
            )


class TestFlightSearchRequest:
    def test_valid(self):
        req = FlightSearchRequest(
            routes=[_route_segment()],
            budget_allocation=2000.0,
            num_passengers=2,
        )
        assert req.preferred_class == "economy"
        assert req.num_passengers == 2

    def test_zero_passengers_rejected(self):
        with pytest.raises(ValidationError):
            FlightSearchRequest(
                routes=[_route_segment()],
                budget_allocation=2000.0,
                num_passengers=0,
            )


# --- Hotel model tests ---


class TestDestinationStay:
    def test_valid(self):
        stay = DestinationStay(
            city="Dubai", checkin_date="2025-08-01", checkout_date="2025-08-05", nights=4
        )
        assert stay.nights == 4

    def test_zero_nights_rejected(self):
        with pytest.raises(ValidationError):
            DestinationStay(
                city="Dubai", checkin_date="2025-08-01", checkout_date="2025-08-05", nights=0
            )


class TestHotelOption:
    def test_valid(self):
        opt = HotelOption(**_hotel_option())
        assert opt.star_rating == 4
        assert opt.amenities == []
        assert opt.data_source == "live"

    def test_star_rating_below_range(self):
        with pytest.raises(ValidationError):
            HotelOption(**_hotel_option(star_rating=0))

    def test_star_rating_above_range(self):
        with pytest.raises(ValidationError):
            HotelOption(**_hotel_option(star_rating=6))

    def test_negative_price_rejected(self):
        with pytest.raises(ValidationError):
            HotelOption(**_hotel_option(price_per_night=-1))


class TestHotelResults:
    def _make_options(self, n=2):
        return [_hotel_option() for _ in range(n)]

    def test_valid(self):
        result = HotelResults(
            destinations=["Dubai"],
            cost_options=self._make_options(2),
            experience_options=self._make_options(2),
        )
        assert len(result.cost_options) == 2
        assert result.data_source == "live"

    def test_too_few_cost_options_rejected(self):
        with pytest.raises(ValidationError):
            HotelResults(
                destinations=["Dubai"],
                cost_options=self._make_options(1),
                experience_options=self._make_options(2),
            )

    def test_too_few_experience_options_rejected(self):
        with pytest.raises(ValidationError):
            HotelResults(
                destinations=["Dubai"],
                cost_options=self._make_options(2),
                experience_options=self._make_options(1),
            )


class TestHotelSearchRequest:
    def test_valid(self):
        req = HotelSearchRequest(
            destinations=[
                {"city": "Dubai", "checkin_date": "2025-08-01", "checkout_date": "2025-08-05", "nights": 4}
            ],
            budget_allocation=1500.0,
        )
        assert req.num_rooms == 1
        assert req.hotel_class is None

    def test_hotel_class_range(self):
        with pytest.raises(ValidationError):
            HotelSearchRequest(
                destinations=[
                    {"city": "Dubai", "checkin_date": "2025-08-01", "checkout_date": "2025-08-05", "nights": 4}
                ],
                budget_allocation=1500.0,
                hotel_class=6,
            )


# --- Transport model tests ---


class TestTransportOption:
    def test_valid(self):
        opt = TransportOption(
            city="Dubai",
            mode="taxi",
            estimated_daily_cost=50.0,
            total_cost=200.0,
            convenience_rating=4,
            airport_transfer_cost=30.0,
        )
        assert opt.currency == "USD"
        assert opt.notes == ""

    def test_convenience_rating_below_range(self):
        with pytest.raises(ValidationError):
            TransportOption(
                city="Dubai", mode="taxi", estimated_daily_cost=50.0,
                total_cost=200.0, convenience_rating=0, airport_transfer_cost=30.0,
            )

    def test_convenience_rating_above_range(self):
        with pytest.raises(ValidationError):
            TransportOption(
                city="Dubai", mode="taxi", estimated_daily_cost=50.0,
                total_cost=200.0, convenience_rating=6, airport_transfer_cost=30.0,
            )

    def test_negative_cost_rejected(self):
        with pytest.raises(ValidationError):
            TransportOption(
                city="Dubai", mode="taxi", estimated_daily_cost=-1,
                total_cost=200.0, convenience_rating=3, airport_transfer_cost=30.0,
            )


class TestTransportResults:
    def test_valid(self):
        result = TransportResults(
            destinations=["Dubai"],
            options=[],
            recommended_mode="public_transport",
            total_transport_cost=150.0,
        )
        assert result.data_source == "rag"

    def test_negative_total_rejected(self):
        with pytest.raises(ValidationError):
            TransportResults(
                destinations=["Dubai"],
                options=[],
                recommended_mode="taxi",
                total_transport_cost=-1,
            )


class TestTransportRequest:
    def test_valid(self):
        req = TransportRequest(
            destinations=["Dubai", "Toronto"],
            num_travelers=3,
            trip_duration_days=7,
            budget_allocation=500.0,
        )
        assert req.transport_preference is None

    def test_zero_travelers_rejected(self):
        with pytest.raises(ValidationError):
            TransportRequest(
                destinations=["Dubai"],
                num_travelers=0,
                trip_duration_days=7,
                budget_allocation=500.0,
            )

    def test_zero_days_rejected(self):
        with pytest.raises(ValidationError):
            TransportRequest(
                destinations=["Dubai"],
                num_travelers=2,
                trip_duration_days=0,
                budget_allocation=500.0,
            )


# --- Activity model tests ---


class TestActivityEntry:
    def test_valid(self):
        entry = ActivityEntry(**_activity_entry())
        assert entry.category is None
        assert entry.data_source == "live"

    def test_zero_duration_rejected(self):
        with pytest.raises(ValidationError):
            ActivityEntry(**_activity_entry(duration_hours=0))

    def test_negative_cost_rejected(self):
        with pytest.raises(ValidationError):
            ActivityEntry(**_activity_entry(estimated_cost=-5))

    def test_negative_travel_time_rejected(self):
        with pytest.raises(ValidationError):
            ActivityEntry(**_activity_entry(travel_time_minutes=-1))


class TestDaySchedule:
    def test_valid(self):
        day = DaySchedule(
            day=1,
            city="Dubai",
            date="2025-08-01",
            morning=_activity_entry(),
            afternoon=_activity_entry(name="Mall Visit"),
            evening=_activity_entry(name="Dinner Cruise"),
            food_cost=35.0,
        )
        assert day.morning.name == "City Museum"
        assert day.afternoon.name == "Mall Visit"

    def test_zero_day_rejected(self):
        with pytest.raises(ValidationError):
            DaySchedule(
                day=0,
                city="Dubai",
                date="2025-08-01",
                morning=_activity_entry(),
                afternoon=_activity_entry(),
                evening=_activity_entry(),
                food_cost=35.0,
            )

    def test_negative_food_cost_rejected(self):
        with pytest.raises(ValidationError):
            DaySchedule(
                day=1,
                city="Dubai",
                date="2025-08-01",
                morning=_activity_entry(),
                afternoon=_activity_entry(),
                evening=_activity_entry(),
                food_cost=-1,
            )


class TestActivityResults:
    def test_valid(self):
        day = dict(
            day=1,
            city="Dubai",
            date="2025-08-01",
            morning=_activity_entry(),
            afternoon=_activity_entry(),
            evening=_activity_entry(),
            food_cost=35.0,
        )
        result = ActivityResults(
            itinerary=[day],
            total_activity_cost=30.0,
            total_food_cost=35.0,
        )
        assert len(result.itinerary) == 1
        assert result.data_source == "live"

    def test_negative_total_activity_cost_rejected(self):
        with pytest.raises(ValidationError):
            ActivityResults(itinerary=[], total_activity_cost=-1, total_food_cost=0)

    def test_negative_total_food_cost_rejected(self):
        with pytest.raises(ValidationError):
            ActivityResults(itinerary=[], total_activity_cost=0, total_food_cost=-1)


class TestDestinationDays:
    def test_valid(self):
        dd = DestinationDays(city="Dubai", days=3, start_date="2025-08-01")
        assert dd.days == 3

    def test_zero_days_rejected(self):
        with pytest.raises(ValidationError):
            DestinationDays(city="Dubai", days=0, start_date="2025-08-01")


class TestActivityPlanRequest:
    def test_valid(self):
        req = ActivityPlanRequest(
            destinations=[{"city": "Dubai", "days": 3, "start_date": "2025-08-01"}],
            interests=["history", "nature"],
            budget_allocation=800.0,
            plan_type="cost_optimized",
        )
        assert req.food_preference is None
        assert len(req.interests) == 2

    def test_negative_budget_rejected(self):
        with pytest.raises(ValidationError):
            ActivityPlanRequest(
                destinations=[{"city": "Dubai", "days": 3, "start_date": "2025-08-01"}],
                budget_allocation=-100,
                plan_type="cost_optimized",
            )
