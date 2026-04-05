"""Unit tests for OpenWeatherMapClient — all HTTP calls are mocked via respx."""

import json
from datetime import date
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from travel_planner.integrations.openweathermap_client import (
    OpenWeatherMapClient,
    _FORECAST_ENDPOINT,
)
from travel_planner.services.cache_service import CacheService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FORECAST_RESPONSE = {
    "cod": "200",
    "list": [
        {
            "dt": 1693526400,
            "dt_txt": "2025-09-01 12:00:00",
            "main": {"temp": 32.5, "humidity": 60},
            "weather": [{"main": "Clear", "description": "clear sky"}],
        },
        {
            "dt": 1693537200,
            "dt_txt": "2025-09-01 15:00:00",
            "main": {"temp": 34.0, "humidity": 55},
            "weather": [{"main": "Clear", "description": "clear sky"}],
        },
        {
            "dt": 1693612800,
            "dt_txt": "2025-09-02 12:00:00",
            "main": {"temp": 31.0, "humidity": 65},
            "weather": [{"main": "Clouds", "description": "scattered clouds"}],
        },
        {
            "dt": 1693699200,
            "dt_txt": "2025-09-03 12:00:00",
            "main": {"temp": 30.0, "humidity": 70},
            "weather": [{"main": "Rain", "description": "light rain"}],
        },
    ],
    "city": {"name": "Dubai", "country": "AE"},
}


def _make_client(cache: CacheService | None = None) -> OpenWeatherMapClient:
    return OpenWeatherMapClient(api_key="test-owm-key", cache=cache)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_success():
    """Successful forecast retrieval returns filtered entries."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FORECAST_RESPONSE)
    )

    client = _make_client()
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 2),
    )

    assert result["city"] == "Dubai"
    assert result["start_date"] == "2025-09-01"
    assert result["end_date"] == "2025-09-02"
    # Only entries for Sep 1 and Sep 2 should be included (3 entries)
    assert len(result["forecasts"]) == 3


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_filters_by_date_range():
    """Only forecast entries within the date range are returned."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FORECAST_RESPONSE)
    )

    client = _make_client()
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 2),
        end_date=date(2025, 9, 2),
    )

    # Only the Sep 2 entry
    assert len(result["forecasts"]) == 1
    assert result["forecasts"][0]["dt_txt"] == "2025-09-02 12:00:00"


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_cache_hit():
    """When the cache contains data, no HTTP call should be made."""
    cached_data = {
        "city": "Dubai",
        "start_date": "2025-09-01",
        "end_date": "2025-09-03",
        "forecasts": [{"temp": 32}],
    }
    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = json.dumps(cached_data)

    client = _make_client(cache=cache)
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    cache.get.assert_awaited_once()
    assert result == cached_data


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_caches_result():
    """After a successful API call the result is stored in cache."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FORECAST_RESPONSE)
    )

    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = None  # miss

    client = _make_client(cache=cache)
    await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    cache.set.assert_awaited_once()
    stored_key = cache.set.call_args[0][0]
    assert stored_key == "owm:Dubai:2025-09-01:2025-09-03"


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_api_unavailable_returns_empty():
    """When the API is unavailable, an empty dict is returned (Req 19.8)."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(401, json={"message": "Invalid API key"})
    )

    client = _make_client()
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    assert result == {}


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_timeout_returns_empty():
    """When the API times out, an empty dict is returned."""
    respx.get(_FORECAST_ENDPOINT).mock(side_effect=httpx.ConnectError("timeout"))

    client = _make_client()
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    assert result == {}


@pytest.mark.asyncio
async def test_is_available_with_env_var():
    """is_available returns True when OWM_API_KEY is set."""
    with patch.dict("os.environ", {"OWM_API_KEY": "some-key"}):
        assert OpenWeatherMapClient.is_available() is True


@pytest.mark.asyncio
async def test_is_available_without_env_var():
    """is_available returns False when OWM_API_KEY is absent."""
    with patch.dict("os.environ", {}, clear=True):
        assert OpenWeatherMapClient.is_available() is False


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_no_cache_no_store():
    """When no cache is provided, the client works without caching."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FORECAST_RESPONSE)
    )

    client = _make_client(cache=None)
    result = await client.get_forecast(
        city="Dubai",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    assert result["city"] == "Dubai"
    assert len(result["forecasts"]) == 4


@respx.mock
@pytest.mark.asyncio
async def test_get_forecast_empty_list():
    """When the API returns no forecast entries, an empty list is returned."""
    respx.get(_FORECAST_ENDPOINT).mock(
        return_value=httpx.Response(200, json={"list": [], "city": {"name": "Empty"}})
    )

    client = _make_client()
    result = await client.get_forecast(
        city="Empty",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 3),
    )

    assert result["forecasts"] == []
