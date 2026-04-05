"""Unit tests for AmadeusClient — all HTTP calls are mocked via respx."""

import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from travel_planner.integrations.amadeus_client import (
    AmadeusClient,
    _FLIGHT_OFFERS_ENDPOINT,
    _TOKEN_ENDPOINT,
)
from travel_planner.services.cache_service import CacheService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TOKEN_RESPONSE = {
    "access_token": "test-token-abc",
    "token_type": "Bearer",
    "expires_in": 1799,
}

FLIGHT_OFFERS_RESPONSE = {
    "data": [
        {
            "id": "1",
            "source": "GDS",
            "itineraries": [
                {
                    "segments": [
                        {
                            "departure": {"iataCode": "JFK", "at": "2025-08-01T08:00:00"},
                            "arrival": {"iataCode": "LHR", "at": "2025-08-01T20:00:00"},
                            "carrierCode": "BA",
                            "number": "100",
                        }
                    ]
                }
            ],
            "price": {"total": "450.00", "currency": "USD"},
        }
    ]
}


def _make_client(cache: CacheService | None = None) -> AmadeusClient:
    return AmadeusClient(api_key="key", api_secret="secret", cache=cache)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_search_flights_success():
    """Successful flight search: token + flight-offers round-trip."""
    respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
    )
    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FLIGHT_OFFERS_RESPONSE)
    )

    client = _make_client()
    result = await client.search_flights(
        origin="JFK",
        destination="LHR",
        departure_date=date(2025, 8, 1),
        return_date=None,
        num_passengers=1,
    )

    assert "data" in result
    assert result["data"][0]["price"]["total"] == "450.00"


@respx.mock
@pytest.mark.asyncio
async def test_search_flights_cache_hit():
    """When the cache contains data, no HTTP call should be made."""
    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = json.dumps(FLIGHT_OFFERS_RESPONSE)

    client = _make_client(cache=cache)
    result = await client.search_flights(
        origin="JFK",
        destination="LHR",
        departure_date=date(2025, 8, 1),
        return_date=None,
        num_passengers=2,
    )

    cache.get.assert_awaited_once()
    assert result == FLIGHT_OFFERS_RESPONSE
    # No HTTP routes mocked — if the client tried to call them, respx would error.


@respx.mock
@pytest.mark.asyncio
async def test_search_flights_caches_result():
    """After a successful API call the result is stored in cache."""
    respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
    )
    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FLIGHT_OFFERS_RESPONSE)
    )

    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = None  # miss

    client = _make_client(cache=cache)
    await client.search_flights(
        origin="JFK",
        destination="LHR",
        departure_date=date(2025, 8, 1),
        return_date=None,
        num_passengers=1,
    )

    cache.set.assert_awaited_once()
    stored_key = cache.set.call_args[0][0]
    assert "amadeus:flights:JFK:LHR" in stored_key


@respx.mock
@pytest.mark.asyncio
async def test_search_flights_api_error_propagates():
    """Non-retryable HTTP errors propagate to the caller."""
    respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
    )
    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(
        return_value=httpx.Response(403, json={"error": "forbidden"})
    )

    client = _make_client()
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.search_flights(
            origin="JFK",
            destination="LHR",
            departure_date=date(2025, 8, 1),
            return_date=None,
            num_passengers=1,
        )
    assert exc_info.value.response.status_code == 403


@respx.mock
@pytest.mark.asyncio
async def test_rate_limiting_semaphore():
    """Semaphore limits concurrent in-flight requests to 5."""
    respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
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
        return httpx.Response(200, json=FLIGHT_OFFERS_RESPONSE)

    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(side_effect=_slow_response)

    client = _make_client()
    tasks = [
        client.search_flights("JFK", "LHR", date(2025, 8, 1), None, 1)
        for _ in range(8)
    ]
    await asyncio.gather(*tasks)

    # The semaphore is 5, so max_concurrent should never exceed 5.
    assert max_concurrent <= 5


@respx.mock
@pytest.mark.asyncio
async def test_token_refresh_on_expiry():
    """A second search reuses the cached token (no extra token call)."""
    token_route = respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
    )
    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(
        return_value=httpx.Response(200, json=FLIGHT_OFFERS_RESPONSE)
    )

    client = _make_client()

    await client.search_flights("JFK", "LHR", date(2025, 8, 1), None, 1)
    await client.search_flights("JFK", "CDG", date(2025, 8, 2), None, 1)

    # Token should only be fetched once since it hasn't expired.
    assert token_route.call_count == 1


@pytest.mark.asyncio
async def test_is_available_with_env_var():
    """is_available returns True when AMADEUS_API_KEY is set."""
    with patch.dict("os.environ", {"AMADEUS_API_KEY": "some-key"}):
        assert AmadeusClient.is_available() is True


@pytest.mark.asyncio
async def test_is_available_without_env_var():
    """is_available returns False when AMADEUS_API_KEY is absent."""
    with patch.dict("os.environ", {}, clear=True):
        assert AmadeusClient.is_available() is False


@respx.mock
@pytest.mark.asyncio
async def test_search_flights_with_return_date():
    """Return date is included in the API params when provided."""
    respx.post(_TOKEN_ENDPOINT).mock(
        return_value=httpx.Response(200, json=TOKEN_RESPONSE)
    )

    captured_params: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=FLIGHT_OFFERS_RESPONSE)

    respx.get(_FLIGHT_OFFERS_ENDPOINT).mock(side_effect=_capture)

    client = _make_client()
    await client.search_flights(
        origin="JFK",
        destination="LHR",
        departure_date=date(2025, 8, 1),
        return_date=date(2025, 8, 10),
        num_passengers=2,
    )

    assert captured_params.get("returnDate") == "2025-08-10"
    assert captured_params.get("adults") == "2"
