"""Unit tests for mock providers."""

import json
import os
from datetime import date

import pytest

from travel_planner.integrations.mock_provider import (
    MockActivityProvider,
    MockFlightProvider,
    MockHotelProvider,
    MockWeatherProvider,
    _normalize_city,
)


# ------------------------------------------------------------------
# City name normalization
# ------------------------------------------------------------------


class TestNormalizeCity:
    def test_simple_lowercase(self):
        assert _normalize_city("Dubai") == "dubai"

    def test_multi_word(self):
        assert _normalize_city("Kuala Lumpur") == "kuala-lumpur"

    def test_extra_whitespace(self):
        assert _normalize_city("  New   York  City  ") == "new-york-city"

    def test_already_normalized(self):
        assert _normalize_city("toronto") == "toronto"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

DEP_DATE = date(2025, 8, 1)
RET_DATE = date(2025, 8, 5)
CHECKIN = date(2025, 8, 1)
CHECKOUT = date(2025, 8, 4)


def _write_fallback_json(tmp_path, city_normalized: str, category: str, data: dict):
    """Write a fallback JSON file under tmp_path/{city}/{category}.json."""
    city_dir = tmp_path / city_normalized
    city_dir.mkdir(parents=True, exist_ok=True)
    path = city_dir / f"{category}.json"
    path.write_text(json.dumps(data), encoding="utf-8")


# ------------------------------------------------------------------
# MockFlightProvider
# ------------------------------------------------------------------


class TestMockFlightProvider:
    @pytest.mark.asyncio
    async def test_hardcoded_fallback(self):
        provider = MockFlightProvider(fallback_dir="/nonexistent")
        result = await provider.search_flights("JFK", "Dubai", DEP_DATE, RET_DATE, 2)
        assert result["data_source"] == "mock"
        assert len(result["options"]) >= 3

    @pytest.mark.asyncio
    async def test_loads_from_json(self, tmp_path):
        fallback_data = {"origin": "JFK", "destination": "Dubai", "options": [{"airline": "TestAir"}]}
        _write_fallback_json(tmp_path, "dubai", "flights", fallback_data)

        provider = MockFlightProvider(fallback_dir=str(tmp_path))
        result = await provider.search_flights("JFK", "Dubai", DEP_DATE, RET_DATE, 1)
        assert result["data_source"] == "mock"
        assert result["options"][0]["airline"] == "TestAir"

    @pytest.mark.asyncio
    async def test_data_source_always_mock(self, tmp_path):
        fallback_data = {"data_source": "live", "options": []}
        _write_fallback_json(tmp_path, "toronto", "flights", fallback_data)

        provider = MockFlightProvider(fallback_dir=str(tmp_path))
        result = await provider.search_flights("YYZ", "Toronto", DEP_DATE, None, 1)
        assert result["data_source"] == "mock"


# ------------------------------------------------------------------
# MockHotelProvider
# ------------------------------------------------------------------


class TestMockHotelProvider:
    @pytest.mark.asyncio
    async def test_hardcoded_fallback(self):
        provider = MockHotelProvider(fallback_dir="/nonexistent")
        result = await provider.search_hotels("Dubai", CHECKIN, CHECKOUT)
        assert result["data_source"] == "mock"
        assert len(result["options"]) >= 3

    @pytest.mark.asyncio
    async def test_loads_from_json(self, tmp_path):
        fallback_data = {"city": "Dubai", "options": [{"name": "Test Hotel"}]}
        _write_fallback_json(tmp_path, "dubai", "hotels", fallback_data)

        provider = MockHotelProvider(fallback_dir=str(tmp_path))
        result = await provider.search_hotels("Dubai", CHECKIN, CHECKOUT)
        assert result["data_source"] == "mock"
        assert result["options"][0]["name"] == "Test Hotel"

    @pytest.mark.asyncio
    async def test_data_source_always_mock(self, tmp_path):
        fallback_data = {"data_source": "live", "options": []}
        _write_fallback_json(tmp_path, "kuala-lumpur", "hotels", fallback_data)

        provider = MockHotelProvider(fallback_dir=str(tmp_path))
        result = await provider.search_hotels("Kuala Lumpur", CHECKIN, CHECKOUT)
        assert result["data_source"] == "mock"


# ------------------------------------------------------------------
# MockActivityProvider
# ------------------------------------------------------------------


class TestMockActivityProvider:
    @pytest.mark.asyncio
    async def test_hardcoded_fallback(self):
        provider = MockActivityProvider(fallback_dir="/nonexistent")
        result = await provider.search_activities("Dubai", ["history", "food"])
        assert result["data_source"] == "mock"
        assert len(result["activities"]) >= 5

    @pytest.mark.asyncio
    async def test_loads_from_json(self, tmp_path):
        fallback_data = {"city": "Dubai", "activities": [{"name": "Desert Safari"}]}
        _write_fallback_json(tmp_path, "dubai", "activities", fallback_data)

        provider = MockActivityProvider(fallback_dir=str(tmp_path))
        result = await provider.search_activities("Dubai", ["adventure"])
        assert result["data_source"] == "mock"
        assert result["activities"][0]["name"] == "Desert Safari"

    @pytest.mark.asyncio
    async def test_data_source_always_mock(self, tmp_path):
        fallback_data = {"data_source": "live", "activities": []}
        _write_fallback_json(tmp_path, "dhaka", "activities", fallback_data)

        provider = MockActivityProvider(fallback_dir=str(tmp_path))
        result = await provider.search_activities("Dhaka", [])
        assert result["data_source"] == "mock"


# ------------------------------------------------------------------
# MockWeatherProvider
# ------------------------------------------------------------------


class TestMockWeatherProvider:
    @pytest.mark.asyncio
    async def test_hardcoded_fallback(self):
        provider = MockWeatherProvider(fallback_dir="/nonexistent")
        result = await provider.get_forecast("Dubai", DEP_DATE, RET_DATE)
        assert result["data_source"] == "mock"
        assert len(result["forecasts"]) == 5  # 5 days inclusive

    @pytest.mark.asyncio
    async def test_loads_from_json(self, tmp_path):
        fallback_data = {"city": "Dubai", "forecasts": [{"condition": "Hot"}]}
        _write_fallback_json(tmp_path, "dubai", "weather", fallback_data)

        provider = MockWeatherProvider(fallback_dir=str(tmp_path))
        result = await provider.get_forecast("Dubai", DEP_DATE, RET_DATE)
        assert result["data_source"] == "mock"
        assert result["forecasts"][0]["condition"] == "Hot"

    @pytest.mark.asyncio
    async def test_data_source_always_mock(self, tmp_path):
        fallback_data = {"data_source": "live", "forecasts": []}
        _write_fallback_json(tmp_path, "toronto", "weather", fallback_data)

        provider = MockWeatherProvider(fallback_dir=str(tmp_path))
        result = await provider.get_forecast("Toronto", DEP_DATE, RET_DATE)
        assert result["data_source"] == "mock"

    @pytest.mark.asyncio
    async def test_city_normalization_for_file_lookup(self, tmp_path):
        fallback_data = {"city": "Kuala Lumpur", "forecasts": [{"condition": "Tropical"}]}
        _write_fallback_json(tmp_path, "kuala-lumpur", "weather", fallback_data)

        provider = MockWeatherProvider(fallback_dir=str(tmp_path))
        result = await provider.get_forecast("Kuala Lumpur", DEP_DATE, RET_DATE)
        assert result["data_source"] == "mock"
        assert result["forecasts"][0]["condition"] == "Tropical"
