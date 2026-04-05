"""Mock providers for travel data with fallback JSON file loading.

Each mock provider implements the corresponding ABC from base_provider.py,
loads data from ``data/fallback/{city}/{category}.json`` when available,
and falls back to hardcoded minimal sample data otherwise.  All returned
data is flagged with ``data_source="mock"``.
"""

import json
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from travel_planner.integrations.base_provider import (
    BaseActivityProvider,
    BaseFlightProvider,
    BaseHotelProvider,
    BaseWeatherProvider,
)

logger = logging.getLogger(__name__)


def _normalize_city(city: str) -> str:
    """Normalize a city name to lowercase-hyphenated form.

    Examples:
        "Kuala Lumpur" → "kuala-lumpur"
        "New York City" → "new-york-city"
        "Dubai" → "dubai"
    """
    return re.sub(r"\s+", "-", city.strip()).lower()


def _load_fallback_json(
    fallback_dir: str,
    city: str,
    category: str,
) -> Optional[dict]:
    """Try to load ``{fallback_dir}/{city_normalized}/{category}.json``.

    Returns the parsed dict on success, or ``None`` if the file is
    missing or cannot be parsed.
    """
    city_normalized = _normalize_city(city)
    path = Path(fallback_dir) / city_normalized / f"{category}.json"
    if not path.is_file():
        logger.debug("Fallback file not found: %s", path)
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info("Loaded fallback data from %s", path)
        return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read fallback file %s: %s", path, exc)
        return None


def _stamp_mock(data: dict) -> dict:
    """Ensure ``data_source`` is set to ``"mock"`` at the top level."""
    data["data_source"] = "mock"
    return data


# ======================================================================
# MockFlightProvider
# ======================================================================


class MockFlightProvider(BaseFlightProvider):
    """Mock flight provider that loads from fallback JSON or hardcoded data."""

    def __init__(self, fallback_dir: str = "data/fallback") -> None:
        self._fallback_dir = fallback_dir

    async def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: date,
        return_date: Optional[date],
        num_passengers: int,
    ) -> dict:
        loaded = _load_fallback_json(self._fallback_dir, destination, "flights")
        if loaded is not None:
            return _stamp_mock(loaded)

        dep = datetime.combine(departure_date, datetime.min.time()).replace(
            tzinfo=timezone.utc
        )
        options = [
            {
                "airline": "SkyWay Airlines",
                "departure_time": dep.replace(hour=6).isoformat(),
                "arrival_time": (dep.replace(hour=6) + timedelta(hours=5)).isoformat(),
                "price": 320.0 * num_passengers,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 300,
                "data_source": "mock",
            },
            {
                "airline": "Global Air",
                "departure_time": dep.replace(hour=10).isoformat(),
                "arrival_time": (dep.replace(hour=10) + timedelta(hours=7)).isoformat(),
                "price": 245.0 * num_passengers,
                "currency": "USD",
                "stops": 1,
                "duration_minutes": 420,
                "data_source": "mock",
            },
            {
                "airline": "Pacific Wings",
                "departure_time": dep.replace(hour=14).isoformat(),
                "arrival_time": (dep.replace(hour=14) + timedelta(hours=4, minutes=30)).isoformat(),
                "price": 410.0 * num_passengers,
                "currency": "USD",
                "stops": 0,
                "duration_minutes": 270,
                "data_source": "mock",
            },
            {
                "airline": "EconoFly",
                "departure_time": dep.replace(hour=22).isoformat(),
                "arrival_time": (dep.replace(hour=22) + timedelta(hours=8)).isoformat(),
                "price": 189.0 * num_passengers,
                "currency": "USD",
                "stops": 2,
                "duration_minutes": 480,
                "data_source": "mock",
            },
        ]
        return _stamp_mock(
            {
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date.isoformat(),
                "return_date": return_date.isoformat() if return_date else None,
                "options": options,
            }
        )


# ======================================================================
# MockHotelProvider
# ======================================================================


class MockHotelProvider(BaseHotelProvider):
    """Mock hotel provider that loads from fallback JSON or hardcoded data."""

    def __init__(self, fallback_dir: str = "data/fallback") -> None:
        self._fallback_dir = fallback_dir

    async def search_hotels(
        self,
        city: str,
        checkin_date: date,
        checkout_date: date,
        max_price_per_night: Optional[float] = None,
        star_rating: Optional[int] = None,
    ) -> dict:
        loaded = _load_fallback_json(self._fallback_dir, city, "hotels")
        if loaded is not None:
            return _stamp_mock(loaded)

        nights = max((checkout_date - checkin_date).days, 1)
        options = [
            {
                "name": "Budget Inn Express",
                "star_rating": 2,
                "price_per_night": 55.0,
                "total_cost": 55.0 * nights,
                "currency": "USD",
                "location": f"Downtown {city}",
                "amenities": ["wifi", "breakfast"],
                "data_source": "mock",
            },
            {
                "name": "City Comfort Hotel",
                "star_rating": 3,
                "price_per_night": 95.0,
                "total_cost": 95.0 * nights,
                "currency": "USD",
                "location": f"Central {city}",
                "amenities": ["wifi", "pool", "breakfast", "gym"],
                "data_source": "mock",
            },
            {
                "name": "Grand Plaza Resort",
                "star_rating": 4,
                "price_per_night": 175.0,
                "total_cost": 175.0 * nights,
                "currency": "USD",
                "location": f"Waterfront {city}",
                "amenities": ["wifi", "pool", "spa", "restaurant", "gym"],
                "data_source": "mock",
            },
            {
                "name": "The Royal Meridian",
                "star_rating": 5,
                "price_per_night": 320.0,
                "total_cost": 320.0 * nights,
                "currency": "USD",
                "location": f"Premium District {city}",
                "amenities": ["wifi", "pool", "spa", "restaurant", "gym", "concierge", "valet"],
                "data_source": "mock",
            },
        ]
        return _stamp_mock(
            {
                "city": city,
                "checkin_date": checkin_date.isoformat(),
                "checkout_date": checkout_date.isoformat(),
                "options": options,
            }
        )


# ======================================================================
# MockActivityProvider
# ======================================================================


class MockActivityProvider(BaseActivityProvider):
    """Mock activity provider that loads from fallback JSON or hardcoded data."""

    def __init__(self, fallback_dir: str = "data/fallback") -> None:
        self._fallback_dir = fallback_dir

    async def search_activities(
        self,
        city: str,
        interests: list[str],
        max_results: int = 20,
    ) -> dict:
        loaded = _load_fallback_json(self._fallback_dir, city, "activities")
        if loaded is not None:
            return _stamp_mock(loaded)

        activities = [
            {
                "name": f"Historical Walking Tour of {city}",
                "estimated_cost": 25.0,
                "duration_hours": 3.0,
                "category": "history",
                "data_source": "mock",
            },
            {
                "name": f"{city} National Museum",
                "estimated_cost": 15.0,
                "duration_hours": 2.0,
                "category": "culture",
                "data_source": "mock",
            },
            {
                "name": f"{city} Street Food Tour",
                "estimated_cost": 35.0,
                "duration_hours": 2.5,
                "category": "food",
                "data_source": "mock",
            },
            {
                "name": f"Sunset Cruise in {city}",
                "estimated_cost": 60.0,
                "duration_hours": 2.0,
                "category": "adventure",
                "data_source": "mock",
            },
            {
                "name": f"{city} Botanical Gardens",
                "estimated_cost": 0.0,
                "duration_hours": 1.5,
                "category": "nature",
                "data_source": "mock",
            },
            {
                "name": f"Local Market Shopping in {city}",
                "estimated_cost": 10.0,
                "duration_hours": 2.0,
                "category": "shopping",
                "data_source": "mock",
            },
        ]
        return _stamp_mock(
            {
                "city": city,
                "interests": interests,
                "activities": activities[:max_results],
            }
        )


# ======================================================================
# MockWeatherProvider
# ======================================================================


class MockWeatherProvider(BaseWeatherProvider):
    """Mock weather provider that loads from fallback JSON or hardcoded data."""

    def __init__(self, fallback_dir: str = "data/fallback") -> None:
        self._fallback_dir = fallback_dir

    async def get_forecast(
        self,
        city: str,
        start_date: date,
        end_date: date,
    ) -> dict:
        loaded = _load_fallback_json(self._fallback_dir, city, "weather")
        if loaded is not None:
            return _stamp_mock(loaded)

        forecasts: list[dict] = []
        current = start_date
        conditions_cycle = ["Sunny", "Partly Cloudy", "Cloudy", "Light Rain", "Sunny"]
        idx = 0
        while current <= end_date:
            forecasts.append(
                {
                    "date": current.isoformat(),
                    "temperature_high_c": 28 + (idx % 5),
                    "temperature_low_c": 18 + (idx % 3),
                    "condition": conditions_cycle[idx % len(conditions_cycle)],
                    "humidity_pct": 55 + (idx * 3) % 30,
                    "data_source": "mock",
                }
            )
            current += timedelta(days=1)
            idx += 1

        return _stamp_mock(
            {
                "city": city,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "forecasts": forecasts,
            }
        )
