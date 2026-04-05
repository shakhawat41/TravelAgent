"""Google Places activity search client with caching, retry, and rate limiting."""

import asyncio
import hashlib
import json
import logging
import os
import time
from typing import Optional

import httpx

from travel_planner.integrations.base_provider import BaseActivityProvider
from travel_planner.services.cache_service import CacheService
from travel_planner.services.observability import log_api_call
from travel_planner.services.retry import retry_with_backoff

logger = logging.getLogger(__name__)

_TEXT_SEARCH_ENDPOINT = "https://maps.googleapis.com/maps/api/place/textsearch/json"


class GooglePlacesClient(BaseActivityProvider):
    """Google Places activity search provider.

    Implements :class:`BaseActivityProvider` with Redis caching,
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
        """Return ``True`` when the ``GOOGLE_PLACES_API_KEY`` env var is set."""
        return bool(os.environ.get("GOOGLE_PLACES_API_KEY"))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _interests_hash(interests: list[str]) -> str:
        """Return a short hash of the sorted interests list for cache keys."""
        normalized = ",".join(sorted(i.lower().strip() for i in interests))
        return hashlib.md5(normalized.encode()).hexdigest()[:10]

    # ------------------------------------------------------------------
    # BaseActivityProvider implementation
    # ------------------------------------------------------------------

    async def search_activities(
        self,
        city: str,
        interests: list[str],
        max_results: int = 20,
    ) -> dict:
        """Search Google Places for activities matching *interests* in *city*.

        For each interest, a Text Search query ``"{interest} in {city}"`` is
        issued.  Results are cached in Redis (when available) and requests are
        throttled through a semaphore (max 5 concurrent).
        """
        cache_key = f"gplaces:{city}:{self._interests_hash(interests)}"

        # --- cache lookup ---
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for %s", cache_key)
                return json.loads(cached)

        # --- rate-limited API calls (one per interest) ---
        all_places: list[dict] = []

        async with self._semaphore:
            per_interest = max(1, max_results // len(interests)) if interests else max_results

            for interest in interests:
                query = f"{interest} in {city}"
                params = {
                    "query": query,
                    "key": self._api_key,
                }

                start = time.monotonic()
                response = await retry_with_backoff(
                    self._client.get,
                    _TEXT_SEARCH_ENDPOINT,
                    params=params,
                )
                elapsed_ms = (time.monotonic() - start) * 1000
                response.raise_for_status()

                log_api_call(
                    provider="google_places",
                    endpoint=_TEXT_SEARCH_ENDPOINT,
                    params={"query": query},
                    status_code=response.status_code,
                    elapsed_ms=elapsed_ms,
                )

                body = response.json()
                results = body.get("results", [])[:per_interest]
                all_places.extend(results)

        # Trim to max_results
        all_places = all_places[:max_results]

        result: dict = {
            "city": city,
            "interests": interests,
            "places": all_places,
        }

        # --- cache store ---
        if self._cache:
            await self._cache.set(cache_key, json.dumps(result), ttl=3600)

        return result
