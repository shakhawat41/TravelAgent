"""Unit tests for GooglePlacesClient — all HTTP calls are mocked via respx."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from travel_planner.integrations.google_places_client import (
    GooglePlacesClient,
    _TEXT_SEARCH_ENDPOINT,
)
from travel_planner.services.cache_service import CacheService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PLACES_RESPONSE = {
    "results": [
        {
            "name": "Dubai Museum",
            "formatted_address": "Al Fahidi, Dubai",
            "rating": 4.3,
            "place_id": "ChIJ_abc123",
            "types": ["museum", "point_of_interest"],
        },
        {
            "name": "Dubai Aquarium",
            "formatted_address": "The Dubai Mall, Dubai",
            "rating": 4.5,
            "place_id": "ChIJ_def456",
            "types": ["aquarium", "point_of_interest"],
        },
    ],
    "status": "OK",
}


def _make_client(cache: CacheService | None = None) -> GooglePlacesClient:
    return GooglePlacesClient(api_key="test-gplaces-key", cache=cache)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_success():
    """Successful activity search returns places for each interest."""
    respx.get(_TEXT_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=PLACES_RESPONSE)
    )

    client = _make_client()
    result = await client.search_activities(
        city="Dubai",
        interests=["museums"],
        max_results=20,
    )

    assert result["city"] == "Dubai"
    assert result["interests"] == ["museums"]
    assert len(result["places"]) == 2
    assert result["places"][0]["name"] == "Dubai Museum"


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_multiple_interests():
    """Each interest triggers a separate API call."""
    call_count = 0

    def _track(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json=PLACES_RESPONSE)

    respx.get(_TEXT_SEARCH_ENDPOINT).mock(side_effect=_track)

    client = _make_client()
    result = await client.search_activities(
        city="Dubai",
        interests=["museums", "beaches"],
        max_results=20,
    )

    assert call_count == 2
    assert result["city"] == "Dubai"
    assert len(result["places"]) == 4  # 2 results per interest


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_cache_hit():
    """When the cache contains data, no HTTP call should be made."""
    expected = {"city": "Dubai", "interests": ["museums"], "places": []}
    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = json.dumps(expected)

    client = _make_client(cache=cache)
    result = await client.search_activities(
        city="Dubai",
        interests=["museums"],
    )

    cache.get.assert_awaited_once()
    assert result == expected


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_caches_result():
    """After a successful API call the result is stored in cache."""
    respx.get(_TEXT_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=PLACES_RESPONSE)
    )

    cache = AsyncMock(spec=CacheService)
    cache.get.return_value = None  # miss

    client = _make_client(cache=cache)
    await client.search_activities(
        city="Dubai",
        interests=["museums"],
    )

    cache.set.assert_awaited_once()
    stored_key = cache.set.call_args[0][0]
    assert stored_key.startswith("gplaces:Dubai:")


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_api_error_propagates():
    """Non-retryable HTTP errors propagate to the caller."""
    respx.get(_TEXT_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(403, json={"error": "forbidden"})
    )

    client = _make_client()
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.search_activities(
            city="Dubai",
            interests=["museums"],
        )
    assert exc_info.value.response.status_code == 403


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_max_results_trim():
    """Results are trimmed to max_results."""
    many_results = {
        "results": [
            {"name": f"Place {i}", "place_id": f"id_{i}"}
            for i in range(15)
        ],
        "status": "OK",
    }
    respx.get(_TEXT_SEARCH_ENDPOINT).mock(
        return_value=httpx.Response(200, json=many_results)
    )

    client = _make_client()
    result = await client.search_activities(
        city="Dubai",
        interests=["museums", "parks"],
        max_results=5,
    )

    assert len(result["places"]) <= 5


@respx.mock
@pytest.mark.asyncio
async def test_rate_limiting_semaphore():
    """Semaphore limits concurrent in-flight requests to 5."""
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
        return httpx.Response(200, json=PLACES_RESPONSE)

    respx.get(_TEXT_SEARCH_ENDPOINT).mock(side_effect=_slow_response)

    client = _make_client()
    tasks = [
        client.search_activities("Dubai", ["museums"])
        for _ in range(8)
    ]
    await asyncio.gather(*tasks)

    assert max_concurrent <= 5


@pytest.mark.asyncio
async def test_is_available_with_env_var():
    """is_available returns True when GOOGLE_PLACES_API_KEY is set."""
    with patch.dict("os.environ", {"GOOGLE_PLACES_API_KEY": "some-key"}):
        assert GooglePlacesClient.is_available() is True


@pytest.mark.asyncio
async def test_is_available_without_env_var():
    """is_available returns False when GOOGLE_PLACES_API_KEY is absent."""
    with patch.dict("os.environ", {}, clear=True):
        assert GooglePlacesClient.is_available() is False


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_query_format():
    """Each API call uses the query format '{interest} in {city}'."""
    captured_queries: list[str] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_queries.append(str(request.url.params.get("query", "")))
        return httpx.Response(200, json=PLACES_RESPONSE)

    respx.get(_TEXT_SEARCH_ENDPOINT).mock(side_effect=_capture)

    client = _make_client()
    await client.search_activities(
        city="Tokyo",
        interests=["temples", "sushi"],
    )

    assert "temples in Tokyo" in captured_queries
    assert "sushi in Tokyo" in captured_queries


@respx.mock
@pytest.mark.asyncio
async def test_search_activities_sends_api_key():
    """The API key is included in request params."""
    captured_keys: list[str] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_keys.append(str(request.url.params.get("key", "")))
        return httpx.Response(200, json=PLACES_RESPONSE)

    respx.get(_TEXT_SEARCH_ENDPOINT).mock(side_effect=_capture)

    client = _make_client()
    await client.search_activities(city="Dubai", interests=["museums"])

    assert captured_keys[0] == "test-gplaces-key"
