"""Amadeus flight search client with caching, retry, and rate limiting."""

import asyncio
import json
import logging
import os
import time
from datetime import date, datetime, timezone
from typing import Optional

import httpx

from travel_planner.integrations.base_provider import BaseFlightProvider
from travel_planner.services.cache_service import CacheService
from travel_planner.services.observability import log_api_call
from travel_planner.services.retry import retry_with_backoff

logger = logging.getLogger(__name__)

_BASE_URL = "https://test.api.amadeus.com"
_TOKEN_ENDPOINT = f"{_BASE_URL}/v1/security/oauth2/token"
_FLIGHT_OFFERS_ENDPOINT = f"{_BASE_URL}/v2/shopping/flight-offers"


class AmadeusClient(BaseFlightProvider):
    """Amadeus flight search provider.

    Implements :class:`BaseFlightProvider` with OAuth2 token management,
    Redis caching, retry-with-backoff, and concurrency throttling (≤5).
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        cache: Optional[CacheService] = None,
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._cache = cache
        self._client = httpx.AsyncClient(timeout=30.0)
        self._semaphore = asyncio.Semaphore(5)
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when the ``AMADEUS_API_KEY`` env var is set."""
        return bool(os.environ.get("AMADEUS_API_KEY"))

    # ------------------------------------------------------------------
    # Token management
    # ------------------------------------------------------------------

    async def _ensure_token(self) -> str:
        """Return a valid access token, refreshing if expired."""
        now = time.monotonic()
        if self._access_token and now < self._token_expires_at:
            return self._access_token

        start = time.monotonic()
        response = await retry_with_backoff(
            self._client.post,
            _TOKEN_ENDPOINT,
            data={
                "grant_type": "client_credentials",
                "client_id": self._api_key,
                "client_secret": self._api_secret,
            },
        )
        elapsed_ms = (time.monotonic() - start) * 1000
        response.raise_for_status()

        body = response.json()
        self._access_token = body["access_token"]
        # Expire a bit early to avoid edge-case clock drift.
        self._token_expires_at = now + body.get("expires_in", 1799) - 30

        log_api_call(
            provider="amadeus",
            endpoint=_TOKEN_ENDPOINT,
            params={"grant_type": "client_credentials"},
            status_code=response.status_code,
            elapsed_ms=elapsed_ms,
        )
        return self._access_token  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # BaseFlightProvider implementation
    # ------------------------------------------------------------------

    async def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: date,
        return_date: Optional[date],
        num_passengers: int,
    ) -> dict:
        """Search Amadeus for flight offers.

        Results are cached in Redis (when available) and the request is
        throttled through a semaphore (max 5 concurrent).
        """
        cache_key = (
            f"amadeus:flights:{origin}:{destination}"
            f":{departure_date.isoformat()}:{num_passengers}"
        )

        # --- cache lookup ---
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for %s", cache_key)
                return json.loads(cached)

        # --- rate-limited API call ---
        async with self._semaphore:
            token = await self._ensure_token()
            params: dict = {
                "originLocationCode": origin,
                "destinationLocationCode": destination,
                "departureDate": departure_date.isoformat(),
                "adults": num_passengers,
                "max": 10,
            }
            if return_date:
                params["returnDate"] = return_date.isoformat()

            start = time.monotonic()
            response = await retry_with_backoff(
                self._client.get,
                _FLIGHT_OFFERS_ENDPOINT,
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
            elapsed_ms = (time.monotonic() - start) * 1000
            response.raise_for_status()

            log_api_call(
                provider="amadeus",
                endpoint=_FLIGHT_OFFERS_ENDPOINT,
                params=params,
                status_code=response.status_code,
                elapsed_ms=elapsed_ms,
            )

            result: dict = response.json()

        # --- cache store ---
        if self._cache:
            await self._cache.set(cache_key, json.dumps(result), ttl=3600)

        return result
