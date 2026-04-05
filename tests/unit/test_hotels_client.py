"""Unit tests for HotelsClient — all HTTP calls are mocked via respx."""

import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from travel_planner.integrations.hotels_client import (
    HotelsClient,
    _LOCATION_SEARCH_ENDPOINT,
    _PROPERTIES_LIST_ENDPOINT,
)
from travel_planner.services.cache_service import CacheService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

LOCATION_RESPONSE = {
    "sr": [
        {
            "type": "CITY",
            "gaiaId": "2114",
            "regionNames": {"fullName": "Dubai, United Arab Emirates"},
        }
    ]
}

PROPERTIES_RESPONSE = {
    "data": {
        "propertySearch": {
            "properties": [
                {
                    "id": "h1",
                    "name": "Grand Hotel",
                    "star": 4,
                    "price": {
                        "lead": {"amount": 120.0, "currencyInfo": {"code": "USD"}},
                    },
                    "neighborhood": {"name": "Downtown"},
                },
                {
                    "id": "h2",
                    "name": "Budget Inn",
                    "star": 3,
                    "price": {
                        "lead": {"amount": 65.0, "currencyInfo": {"code": "USD"}},
                    },
                    "neighborhood": {"name": "Old Town"},
                },
            ]
        }
    }
}


def _make_client(cache: CacheService | None = None) -> HotelsClient:
    return HotelsClient(api_key="test-rapid-key", cache=cache)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_success():
    """Successful hotel search: location resolve + property list."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=LOCATION_RESPONSE)
    )
    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=PROPERTIES_RESPONSE)
    )

    client = _make_client()
    result = await client.search_hotels(
        city="Dubai",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
    )

    assert "data" in result
    properties = result["data"]["propertySearch"]["properties"]
    assert len(properties) == 2
    assert properties[0]["name"] == "Grand Hotel"


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_cache_hit():
    """When the cache contains data, no HTTP call should be made."""
    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = json.dumps(PROPERTIES_RESPONSE)

    client = _make_client(cache=cache)
    result = await client.search_hotels(
        city="Dubai",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
    )

    cache.get.assert_awaited_once()
    assert result == PROPERTIES_RESPONSE


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_caches_result():
    """After a successful API call the result is stored in cache."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=LOCATION_RESPONSE)
    )
    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=PROPERTIES_RESPONSE)
    )

    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = None  # miss

    client = _make_client(cache=cache)
    await client.search_hotels(
        city="Dubai",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
    )

    cache.set.assert_awaited_once()
    stored_key = cache.set.call_args[0][0]
    assert "hotels:Dubai" in stored_key


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_api_error_propagates():
    """Non-retryable HTTP errors propagate to the caller."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=LOCATION_RESPONSE)
    )
    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(
        return_value=httpx.Response(403, json={"error": "forbidden"})
    )

    client = _make_client()
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.search_hotels(
            city="Dubai",
            checkin_date=date(2025, 9, 1),
            checkout_date=date(2025, 9, 5),
        )
    assert exc_info.value.response.status_code == 403


@respx.mock
@pytest.mark.asyncio
async def test_rate_limiting_semaphore():
    """Semaphore limits concurrent in-flight requests to 5."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=LOCATION_RESPONSE)
    )

    call_count = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def _slow_response(request: httpx.Request) -> httpx.Response:
        nonlocal call_count, max_concurrent
        async with lock:
            call_count += 1
            current = call_count
        if current > max_concurrent:
            max_concurrent = current
        await asyncio.sleep(0.05)
        async with lock:
            call_count -= 1
        return httpx.Response(200, json=PROPERTIES_RESPONSE)

    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(side_effect=_slow_response)

    client = _make_client()
    tasks = [
        client.search_hotels("Dubai", date(2025, 9, 1), date(2025, 9, 5))
        for _ in range(8)
    ]
    await asyncio.gather(*tasks)

    assert max_concurrent <= 5


@pytest.mark.asyncio
async def test_is_available_with_env_var():
    """is_available returns True when HOTELS_API_KEY is set."""
    with patch.dict("os.environ", {"HOTELS_API_KEY": "some-key"}):
        assert HotelsClient.is_available() is True


@pytest.mark.asyncio
async def test_is_available_without_env_var():
    """is_available returns False when HOTELS_API_KEY is absent."""
    with patch.dict("os.environ", {}, clear=True):
        assert HotelsClient.is_available() is False


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_with_filters():
    """max_price and star_rating are included in the API payload."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=LOCATION_RESPONSE)
    )

    captured_payload: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(200, json=PROPERTIES_RESPONSE)

    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(side_effect=_capture)

    client = _make_client()
    await client.search_hotels(
        city="Dubai",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
        max_price_per_night=200.0,
        star_rating=4,
    )

    assert captured_payload["filters"]["price"]["max"] == 200
    assert "4" in captured_payload["filters"]["star"]


@respx.mock
@pytest.mark.asyncio
async def test_search_hotels_cache_key_includes_star_rating():
    """Cache key incorporates star_rating for proper cache segmentation."""
    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = json.dumps(PROPERTIES_RESPONSE)

    client = _make_client(cache=cache)
    await client.search_hotels(
        city="Dubai",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
        star_rating=4,
    )

    key = cache.get.call_args[0][0]
    assert key == "hotels:Dubai:2025-09-01:2025-09-05:4"


@respx.mock
@pytest.mark.asyncio
async def test_location_fallback_non_city_type():
    """When no CITY type is found, falls back to first result's gaiaId."""
    respx.get(_LOCATION_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json={
            "sr": [{"type": "HOTEL", "gaiaId": "9999"}]
        })
    )
    respx.post(_PROPERTIES_LIST_ENDPOINT).mock(
        return_value=httpx.Response(200, json=PROPERTIES_RESPONSE)
    )

    client = _make_client()
    result = await client.search_hotels(
        city="SomePlace",
        checkin_date=date(2025, 9, 1),
        checkout_date=date(2025, 9, 5),
    )

    assert "data" in result
