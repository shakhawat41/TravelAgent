"""OpenWeatherMap forecast client with caching, retry, and graceful degradation."""

import json
import logging
import os
import time
from datetime import date, datetime, timezone
from typing import Optional

import httpx

from travel_planner.integrations.base_provider import BaseWeatherProvider
from travel_planner.services.cache_service import CacheService
from travel_planner.services.observability import log_api_call
from travel_planner.services.retry import retry_with_backoff

logger = logging.getLogger(__name__)

_FORECAST_ENDPOINT = "https://api.openweathermap.org/data/2.5/forecast"


class OpenWeatherMapClient(BaseWeatherProvider):
    """OpenWeatherMap 5-day forecast provider.

    Implements :class:`BaseWeatherProvider` with Redis caching,
    retry-with-backoff, and graceful degradation when the API is
    unavailable.
    """

    def __init__(
        self,
        api_key: str,
        cache: Optional[CacheService] = None,
    ) -> None:
        self._api_key = api_key
        self._cache = cache
        self._client = httpx.AsyncClient(timeout=30.0)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when the ``OWM_API_KEY`` env var is set."""
        return bool(os.environ.get("OWM_API_KEY"))

    # ------------------------------------------------------------------
    # BaseWeatherProvider implementation
    # ------------------------------------------------------------------

    async def get_forecast(
        self,
        city: str,
        start_date: date,
        end_date: date,
    ) -> dict:
        """Get weather forecast for *city* between *start_date* and *end_date*.

        The OpenWeatherMap 5-day/3-hour forecast API is queried and the
        response is filtered to the requested date range.  Results are
        cached in Redis (when available).

        If the API call fails after retries the method returns an empty
        dict so that downstream agents can proceed without weather data
        (Requirement 19.8).
        """
        cache_key = (
            f"owm:{city}:{start_date.isoformat()}:{end_date.isoformat()}"
        )

        # --- cache lookup ---
        if self._cache:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for %s", cache_key)
                return json.loads(cached)

        # --- API call with retry ---
        try:
            params = {
                "q": city,
                "appid": self._api_key,
                "units": "metric",
            }

            start = time.monotonic()
            response = await retry_with_backoff(
                self._client.get,
                _FORECAST_ENDPOINT,
                params=params,
            )
            elapsed_ms = (time.monotonic() - start) * 1000
            response.raise_for_status()

            log_api_call(
                provider="openweathermap",
                endpoint=_FORECAST_ENDPOINT,
                params={"q": city},
                status_code=response.status_code,
                elapsed_ms=elapsed_ms,
            )

            body = response.json()

            # Filter forecast entries to the requested date range
            filtered = self._filter_forecasts(body, start_date, end_date)

            result: dict = {
                "city": city,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "forecasts": filtered,
            }

        except (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError) as exc:
            logger.warning(
                "OpenWeatherMap API unavailable for %s: %s — proceeding without weather data",
                city,
                exc,
            )
            return {}

        # --- cache store ---
        if self._cache:
            await self._cache.set(cache_key, json.dumps(result), ttl=3600)

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _filter_forecasts(
        body: dict,
        start_date: date,
        end_date: date,
    ) -> list[dict]:
        """Return only forecast entries whose date falls within the range."""
        entries: list[dict] = []
        for item in body.get("list", []):
            dt_txt = item.get("dt_txt", "")
            try:
                forecast_dt = datetime.strptime(dt_txt, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
                forecast_date = forecast_dt.date()
                if start_date <= forecast_date <= end_date:
                    entries.append(item)
            except (ValueError, TypeError):
                continue
        return entries
