"""Unit tests for LangChain tool wrappers in travel_planner.travel_agents.tools."""

import json
from datetime import date
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from travel_planner.integrations.base_provider import (
    BaseActivityProvider,
    BaseFlightProvider,
    BaseHotelProvider,
    BaseWeatherProvider,
)
from travel_planner.services.cache_service import CacheService
from travel_planner.services.rag_service import RAGService
from travel_planner.travel_agents.tools import (
    create_activities_search_tool,
    create_cache_tool,
    create_flight_search_tool,
    create_hotel_search_tool,
    create_rag_tool,
    create_weather_tool,
)


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture()
def mock_flight_provider():
    provider = MagicMock(spec=BaseFlightProvider)
    provider.search_flights = AsyncMock(
        return_value={
            "origin": "JFK",
            "destination": "Dubai",
            "options": [{"airline": "TestAir", "price": 500.0}],
            "data_source": "mock",
        }
    )
    return provider


@pytest.fixture()
def mock_hotel_provider():
    provider = MagicMock(spec=BaseHotelProvider)
    provider.search_hotels = AsyncMock(
        return_value={
            "city": "Dubai",
            "options": [{"name": "Test Hotel", "price_per_night": 100.0}],
            "data_source": "mock",
        }
    )
    return provider


@pytest.fixture()
def mock_activity_provider():
    provider = MagicMock(spec=BaseActivityProvider)
    provider.search_activities = AsyncMock(
        return_value={
            "city": "Dubai",
            "activities": [{"name": "Desert Safari", "estimated_cost": 60.0}],
            "data_source": "mock",
        }
    )
    return provider


@pytest.fixture()
def mock_weather_provider():
    provider = MagicMock(spec=BaseWeatherProvider)
    provider.get_forecast = AsyncMock(
        return_value={
            "city": "Dubai",
            "forecasts": [{"date": "2025-08-01", "condition": "Sunny"}],
            "data_source": "mock",
        }
    )
    return provider


@pytest.fixture()
def mock_rag_service():
    service = MagicMock(spec=RAGService)
    service.retrieve_context = MagicMock(
        return_value=[
            {"id": "doc1", "content": "Dubai is hot in summer.", "metadata": {"city": "dubai"}, "distance": 0.1}
        ]
    )
    return service


@pytest.fixture()
def mock_cache_service():
    service = MagicMock(spec=CacheService)
    service.get = AsyncMock(return_value=None)
    return service


# ── Flight search tool ───────────────────────────────────────────────


class TestFlightSearchTool:
    def test_tool_creation(self, mock_flight_provider):
        tool = create_flight_search_tool(mock_flight_provider)
        assert tool.name == "flight_search"
        assert "flights" in tool.description.lower() or "flight" in tool.description.lower()

    def test_invoke_returns_json(self, mock_flight_provider):
        tool = create_flight_search_tool(mock_flight_provider)
        input_json = json.dumps({
            "origin": "JFK",
            "destination": "Dubai",
            "departure_date": "2025-08-01",
            "return_date": "2025-08-05",
            "num_passengers": 2,
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "options" in parsed
        assert parsed["origin"] == "JFK"
        mock_flight_provider.search_flights.assert_awaited_once_with(
            origin="JFK",
            destination="Dubai",
            departure_date=date(2025, 8, 1),
            return_date=date(2025, 8, 5),
            num_passengers=2,
        )

    def test_invoke_without_return_date(self, mock_flight_provider):
        tool = create_flight_search_tool(mock_flight_provider)
        input_json = json.dumps({
            "origin": "JFK",
            "destination": "Dubai",
            "departure_date": "2025-08-01",
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "options" in parsed
        mock_flight_provider.search_flights.assert_awaited_once_with(
            origin="JFK",
            destination="Dubai",
            departure_date=date(2025, 8, 1),
            return_date=None,
            num_passengers=1,
        )

    def test_invalid_json_returns_error(self, mock_flight_provider):
        tool = create_flight_search_tool(mock_flight_provider)
        result = tool.run("not valid json")
        parsed = json.loads(result)
        assert "error" in parsed

    def test_missing_field_returns_error(self, mock_flight_provider):
        tool = create_flight_search_tool(mock_flight_provider)
        result = tool.run(json.dumps({"origin": "JFK"}))
        parsed = json.loads(result)
        assert "error" in parsed


# ── Hotel search tool ────────────────────────────────────────────────


class TestHotelSearchTool:
    def test_tool_creation(self, mock_hotel_provider):
        tool = create_hotel_search_tool(mock_hotel_provider)
        assert tool.name == "hotel_search"
        assert "hotel" in tool.description.lower()

    def test_invoke_returns_json(self, mock_hotel_provider):
        tool = create_hotel_search_tool(mock_hotel_provider)
        input_json = json.dumps({
            "city": "Dubai",
            "checkin_date": "2025-08-01",
            "checkout_date": "2025-08-05",
            "max_price_per_night": 200.0,
            "star_rating": 4,
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "options" in parsed
        mock_hotel_provider.search_hotels.assert_awaited_once_with(
            city="Dubai",
            checkin_date=date(2025, 8, 1),
            checkout_date=date(2025, 8, 5),
            max_price_per_night=200.0,
            star_rating=4,
        )

    def test_invoke_without_optional_fields(self, mock_hotel_provider):
        tool = create_hotel_search_tool(mock_hotel_provider)
        input_json = json.dumps({
            "city": "Dubai",
            "checkin_date": "2025-08-01",
            "checkout_date": "2025-08-05",
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "options" in parsed
        mock_hotel_provider.search_hotels.assert_awaited_once_with(
            city="Dubai",
            checkin_date=date(2025, 8, 1),
            checkout_date=date(2025, 8, 5),
            max_price_per_night=None,
            star_rating=None,
        )

    def test_invalid_json_returns_error(self, mock_hotel_provider):
        tool = create_hotel_search_tool(mock_hotel_provider)
        result = tool.run("{bad json")
        parsed = json.loads(result)
        assert "error" in parsed


# ── Activities search tool ───────────────────────────────────────────


class TestActivitiesSearchTool:
    def test_tool_creation(self, mock_activity_provider):
        tool = create_activities_search_tool(mock_activity_provider)
        assert tool.name == "activities_search"
        assert "activities" in tool.description.lower() or "attraction" in tool.description.lower()

    def test_invoke_returns_json(self, mock_activity_provider):
        tool = create_activities_search_tool(mock_activity_provider)
        input_json = json.dumps({
            "city": "Dubai",
            "interests": ["history", "food"],
            "max_results": 10,
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "activities" in parsed
        mock_activity_provider.search_activities.assert_awaited_once_with(
            city="Dubai",
            interests=["history", "food"],
            max_results=10,
        )

    def test_invoke_defaults(self, mock_activity_provider):
        tool = create_activities_search_tool(mock_activity_provider)
        input_json = json.dumps({"city": "Dubai"})
        tool.run(input_json)
        mock_activity_provider.search_activities.assert_awaited_once_with(
            city="Dubai",
            interests=[],
            max_results=20,
        )

    def test_invalid_json_returns_error(self, mock_activity_provider):
        tool = create_activities_search_tool(mock_activity_provider)
        result = tool.run("not json")
        parsed = json.loads(result)
        assert "error" in parsed


# ── Weather forecast tool ────────────────────────────────────────────


class TestWeatherTool:
    def test_tool_creation(self, mock_weather_provider):
        tool = create_weather_tool(mock_weather_provider)
        assert tool.name == "weather_forecast"
        assert "weather" in tool.description.lower()

    def test_invoke_returns_json(self, mock_weather_provider):
        tool = create_weather_tool(mock_weather_provider)
        input_json = json.dumps({
            "city": "Dubai",
            "start_date": "2025-08-01",
            "end_date": "2025-08-05",
        })
        result = tool.run(input_json)
        parsed = json.loads(result)
        assert "forecasts" in parsed
        mock_weather_provider.get_forecast.assert_awaited_once_with(
            city="Dubai",
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 5),
        )

    def test_invalid_json_returns_error(self, mock_weather_provider):
        tool = create_weather_tool(mock_weather_provider)
        result = tool.run("bad")
        parsed = json.loads(result)
        assert "error" in parsed


# ── RAG retrieval tool ───────────────────────────────────────────────


class TestRagTool:
    def test_tool_creation(self, mock_rag_service):
        tool = create_rag_tool(mock_rag_service)
        assert tool.name == "rag_retrieve"
        assert "knowledge" in tool.description.lower() or "retrieve" in tool.description.lower()

    def test_invoke_with_plain_string(self, mock_rag_service):
        tool = create_rag_tool(mock_rag_service)
        result = tool.run("visa rules for Dubai")
        parsed = json.loads(result)
        assert isinstance(parsed, list)
        assert len(parsed) == 1
        mock_rag_service.retrieve_context.assert_called_once_with(
            query="visa rules for Dubai",
            collection_name="travel_knowledge",
            city_filter=None,
            k=5,
        )

    def test_invoke_with_json_params(self, mock_rag_service):
        tool = create_rag_tool(mock_rag_service)
        input_json = json.dumps({
            "query": "cost of living",
            "collection": "city_data",
            "city_filter": "dubai",
            "k": 3,
        })
        tool.run(input_json)
        mock_rag_service.retrieve_context.assert_called_once_with(
            query="cost of living",
            collection_name="city_data",
            city_filter="dubai",
            k=3,
        )

    def test_error_returns_error_json(self, mock_rag_service):
        mock_rag_service.retrieve_context.side_effect = RuntimeError("ChromaDB down")
        tool = create_rag_tool(mock_rag_service)
        result = tool.run("anything")
        parsed = json.loads(result)
        assert "error" in parsed
        assert "ChromaDB down" in parsed["error"]


# ── Cache lookup tool ────────────────────────────────────────────────


class TestCacheTool:
    def test_tool_creation(self, mock_cache_service):
        tool = create_cache_tool(mock_cache_service)
        assert tool.name == "cache_lookup"
        assert "cache" in tool.description.lower()

    def test_cache_miss(self, mock_cache_service):
        mock_cache_service.get = AsyncMock(return_value=None)
        tool = create_cache_tool(mock_cache_service)
        result = tool.run("some_key")
        parsed = json.loads(result)
        assert parsed["cache_hit"] is False
        assert parsed["result"] is None

    def test_cache_hit(self, mock_cache_service):
        mock_cache_service.get = AsyncMock(return_value='{"flights": []}')
        tool = create_cache_tool(mock_cache_service)
        result = tool.run("flight:JFK:DXB:2025-08-01")
        parsed = json.loads(result)
        assert parsed["cache_hit"] is True
        assert parsed["result"] == '{"flights": []}'

    def test_json_key_input(self, mock_cache_service):
        mock_cache_service.get = AsyncMock(return_value=None)
        tool = create_cache_tool(mock_cache_service)
        input_json = json.dumps({"key": "my_cache_key"})
        tool.run(input_json)
        mock_cache_service.get.assert_awaited_once_with("my_cache_key")

    def test_error_returns_error_json(self, mock_cache_service):
        mock_cache_service.get = AsyncMock(side_effect=RuntimeError("Redis down"))
        tool = create_cache_tool(mock_cache_service)
        result = tool.run("key")
        parsed = json.loads(result)
        assert "error" in parsed
        assert "Redis down" in parsed["error"]
