"""Abstract base classes for travel data providers.

Each ABC defines the interface that both real API clients and mock providers
implement, ensuring downstream agents can process mock and real data identically.
"""

from abc import ABC, abstractmethod
from datetime import date
from typing import Optional


class BaseFlightProvider(ABC):
    """Interface for flight search providers (Amadeus, mock, etc.)."""

    @abstractmethod
    async def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: date,
        return_date: Optional[date],
        num_passengers: int,
    ) -> dict:
        """Search for flights.

        Returns raw data dict to be parsed into FlightResults.
        """
        ...


class BaseHotelProvider(ABC):
    """Interface for hotel search providers (RapidAPI Hotels, mock, etc.)."""

    @abstractmethod
    async def search_hotels(
        self,
        city: str,
        checkin_date: date,
        checkout_date: date,
        max_price_per_night: Optional[float],
        star_rating: Optional[int],
    ) -> dict:
        """Search for hotels.

        Returns raw data dict to be parsed into HotelResults.
        """
        ...


class BaseActivityProvider(ABC):
    """Interface for activity search providers (Google Places, mock, etc.)."""

    @abstractmethod
    async def search_activities(
        self,
        city: str,
        interests: list[str],
        max_results: int = 20,
    ) -> dict:
        """Search for activities.

        Returns raw data dict to be parsed into activity data.
        """
        ...


class BaseWeatherProvider(ABC):
    """Interface for weather forecast providers (OpenWeatherMap, mock, etc.)."""

    @abstractmethod
    async def get_forecast(
        self,
        city: str,
        start_date: date,
        end_date: date,
    ) -> dict:
        """Get weather forecast.

        Returns raw data dict.
        """
        ...
