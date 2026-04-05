"""RapidAPI Hotels search client with caching, retry, and rate limiting."""

import asyncio
import json
import logging
import os
import time
from datetime import date
from typing import Optional

import httpx

from travel_planner.integrations.base_provider import BaseHotelProvider
from travel_planner.services.cache_service import CacheService
from travel_planner.services.observability import log_api_call
from travel_planner.services.retry import retry_with_backoff

logger = logging.getLogger(__name__)

_BASE_URL = "https://hotels4.p.rapidapi.com"
_LOCATION_SEARCH_ENDPOINT = f"{_BASE_URL}/locations/v3/search"
_PROPERTIES_LIST_ENDPOINT = f"{_BASE_URL}/properties/v2/list"


class HotelsClient(BaseHotelProvider):
    """RapidAPI Hotels search provider.

    Implements :class:`BaseHotelProvider` with Redis caching,
    retry-with-backoff, and concurrency throttling (≤5).
    """

    def __init__(
        self,
        api_key: str,
        cache: Optional[CacheService] = None,
    ) -> None:
        self._api_key = api_key
        self._cache = cache
        self._client = httpx.AsyncClient(timeout=30.0)
        self._semaphore = asyncio.Semaphore(5)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when the ``HOTELS_API_KEY`` env var is set."""
        return bool(os.environ.get("HOTELS_API_KEY"))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "X-RapidAPI-Key": self._api_key,
            "X-RapidAPI-Host": "hotels4.p.rapidapi.com",
        }

    async def _resolve_location(self, city: str) -> str:
        """Resolve a city name to a RapidAPI Hotels region ID."""
        start = time.monotonic()
        response = await retry_with_backoff(
            self._client.get,
            _LOCATION_SEARCH_ENDPOINT,
            params={"q": city, "locale": "en_US"},
            headers=self._headers(),
        )
        elapsed_ms = (time.monotonic() - start) * 1000
        response.raise_for_status()

        log_api_call(
            provider="hotels",
            endpoint=_LOCATION_SEARCH_ENDPOINT,
            params={"q": city},
            status_code=response.status_code,
            elapsed_ms=elapsed_ms,
        )

        data = response.json()
        # Extract the first region/city result
        for suggestion in data.get("sr", []):
            if suggestion.get("type") in ("CITY", "NEIGHBORHOOD", "REGION"):
                return suggestion.get("gaiaId", "")
        # Fallback: return first result's gaiaId if available
        suggestions = data.get("sr", [])
        if suggestions:
            return suggestions[0].get("gaiaId", "")
        return ""

    # ------------------------------------------------------------------
    # BaseHotelProvider implementation
    # ------------------------------------------------------------------

    async def search_hotels(
        self,
        city: str,
        checkin_date: date,
        checkout_date: date,
        max_price_per_night: Optional[float] = None,
        star_rating: Optional[int] = None,
    ) -> dict:
        """Search RapidAPI Hotels for accommodation options.

        Results are cached in Redis (when available) and the request is
        throttled through a semaphore (max 5 concurrent).
        """
        cache_key = (
            f"hotels:{city}:{checkin_date.isoformat()}"
            f":{checkout_date.isoformat()}:{star_rating}"
        )

        # --- cache lookup ---
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for %s", cache_key)
                return json.loads(cached)

        # --- rate-limited API call ---
        async with self._semaphore:
            region_id = await self._resolve_location(city)

            payload: dict = {
                "currency": "USD",
                "locale": "en_US",
                "destination": {"regionId": region_id},
                "checkInDate": {
                    "day": checkin_date.day,
                    "month": checkin_date.month,
                    "year": checkin_date.year,
                },
                "checkOutDate": {
                    "day": checkout_date.day,
                    "month": checkout_date.month,
                    "year": checkout_date.year,
                },
                "rooms": [{"adults": 2}],
                "resultsSize": 10,
                "sort": "PRICE_LOW_TO_HIGH",
            }

            if max_price_per_night is not None:
                payload["filters"] = {"price": {"max": int(max_price_per_night)}}

            if star_rating is not None:
                payload.setdefault("filters", {})["star"] = [str(star_rating)]

            start = time.monotonic()
            response = await retry_with_backoff(
                self._client.post,
                _PROPERTIES_LIST_ENDPOINT,
                json=payload,
                headers=self._headers(),
            )
            elapsed_ms = (time.monotonic() - start) * 1000
            response.raise_for_status()

            log_api_call(
                provider="hotels",
                endpoint=_PROPERTIES_LIST_ENDPOINT,
                params={"city": city, "star_rating": star_rating},
                status_code=response.status_code,
                elapsed_ms=elapsed_ms,
            )

            result: dict = response.json()

        # --- cache store ---
        if self._cache:
            await self._cache.set(cache_key, json.dumps(result), ttl=3600)

        return result
