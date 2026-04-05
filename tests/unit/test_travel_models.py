"""Unit tests for core travel request/response models."""

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from travel_planner.models.travel_models import (
    FoodPreference,
    TransportPreference,
    TravelersInfo,
    TravelRequest,
    QueryRequest,
    QueryResponse,
    ScraperCityReport,
    ScraperReport,
    ScraperRequest,
)


# --- Enum tests ---

class TestFoodPreference:
    def test_values(self):
        assert FoodPreference.BUDGET == "budget"
        assert FoodPreference.MODERATE == "moderate"
        assert FoodPreference.PREMIUM == "premium"

    def test_from_string(self):
        assert FoodPreference("budget") is FoodPreference.BUDGET


class TestTransportPreference:
    def test_values(self):
        assert TransportPreference.OPTIMIZE_COST == "optimize_cost"
        assert TransportPreference.OPTIMIZE_COMFORT == "optimize_comfort"
        assert TransportPreference.BALANCED == "balanced"


# --- TravelersInfo tests ---

class TestTravelersInfo:
    def test_valid(self):
        info = TravelersInfo(adults=2, children=1)
        assert info.adults == 2
        assert info.children == 1
        assert info.total == 3

    def test_defaults(self):
        info = TravelersInfo(adults=1)
        assert info.children == 0
        assert info.total == 1

    def test_zero_adults_rejected(self):
        with pytest.raises(ValidationError):
            TravelersInfo(adults=0)

    def test_negative_children_rejected(self):
        with pytest.raises(ValidationError):
            TravelersInfo(adults=1, children=-1)


# --- TravelRequest tests ---

def _valid_request(**overrides) -> dict:
    base = dict(
        budget=5000.0,
        travelers={"adults": 2, "children": 0},
        destinations=["Toronto"],
        start_date="2025-08-01",
        end_date="2025-08-10",
    )
    base.update(overrides)
    return base


class TestTravelRequest:
    def test_valid_request(self):
        req = TravelRequest(**_valid_request())
        assert req.budget == 5000.0
        assert req.currency == "USD"
        assert req.travelers.adults == 2
        assert req.destinations == ["Toronto"]
        assert req.trip_duration_days == 9

    def test_validate_dates_rejects_same_dates(self):
        with pytest.raises(ValidationError, match="start_date must precede end_date"):
            TravelRequest(**_valid_request(start_date="2025-08-10", end_date="2025-08-10"))

    def test_validate_dates_rejects_end_before_start(self):
        with pytest.raises(ValidationError, match="start_date must precede end_date"):
            TravelRequest(**_valid_request(start_date="2025-08-10", end_date="2025-08-01"))

    def test_compute_total_budget_from_per_person(self):
        req = TravelRequest(**_valid_request(
            budget=1.0,  # will be overwritten
            per_person_budget=1000.0,
            travelers={"adults": 2, "children": 1},
        ))
        assert req.budget == 3000.0  # 1000 * (2 + 1)

    def test_per_person_budget_none_keeps_original(self):
        req = TravelRequest(**_valid_request(budget=5000.0))
        assert req.budget == 5000.0

    def test_trip_duration_days(self):
        req = TravelRequest(**_valid_request(start_date="2025-08-01", end_date="2025-08-05"))
        assert req.trip_duration_days == 4

    def test_zero_budget_rejected(self):
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(budget=0))

    def test_negative_budget_rejected(self):
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(budget=-100))

    def test_empty_destinations_rejected(self):
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(destinations=[]))

    def test_currency_length_validation(self):
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(currency="US"))
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(currency="USDX"))

    def test_hotel_class_range(self):
        req = TravelRequest(**_valid_request(hotel_class=5))
        assert req.hotel_class == 5
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(hotel_class=0))
        with pytest.raises(ValidationError):
            TravelRequest(**_valid_request(hotel_class=6))

    def test_optional_fields_default(self):
        req = TravelRequest(**_valid_request())
        assert req.hotel_class is None
        assert req.food_preference is None
        assert req.activity_interests == []
        assert req.transport_preference is None
        assert req.visa_constraints is None

    def test_food_preference_enum(self):
        req = TravelRequest(**_valid_request(food_preference="premium"))
        assert req.food_preference is FoodPreference.PREMIUM

    def test_transport_preference_enum(self):
        req = TravelRequest(**_valid_request(transport_preference="balanced"))
        assert req.transport_preference is TransportPreference.BALANCED

    def test_multi_destination(self):
        req = TravelRequest(**_valid_request(destinations=["Toronto", "Dubai", "Dhaka"]))
        assert len(req.destinations) == 3


# --- QueryRequest / QueryResponse tests ---

class TestQueryRequest:
    def test_valid(self):
        qr = QueryRequest(question="What is the cheapest flight to Dubai?")
        assert qr.session_id is None

    def test_empty_question_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest(question="")

    def test_long_question_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest(question="x" * 2001)


class TestQueryResponse:
    def test_defaults(self):
        resp = QueryResponse(answer="Some answer")
        assert resp.sources == []
        assert resp.confidence == 0.0

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            QueryResponse(answer="a", confidence=1.5)
        with pytest.raises(ValidationError):
            QueryResponse(answer="a", confidence=-0.1)


# --- Scraper model tests ---

class TestScraperRequest:
    def test_defaults(self):
        sr = ScraperRequest()
        assert sr.cities == ["Toronto", "Dubai", "Kuala Lumpur", "Dhaka"]
        assert sr.mode == "initial"
        assert len(sr.categories) == 8


class TestScraperCityReport:
    def test_defaults(self):
        report = ScraperCityReport(city="Toronto")
        assert report.documents_ingested == 0
        assert report.categories_completed == []
        assert report.failures == []

    def test_negative_documents_rejected(self):
        with pytest.raises(ValidationError):
            ScraperCityReport(city="Toronto", documents_ingested=-1)


class TestScraperReport:
    def test_valid(self):
        now = datetime.now()
        report = ScraperReport(
            total_documents=10,
            cities=[ScraperCityReport(city="Toronto", documents_ingested=10)],
            mode="initial",
            started_at=now,
            completed_at=now,
        )
        assert report.total_documents == 10
        assert len(report.cities) == 1
        assert report.overall_failures == []
