"""LangChain Tool wrappers for travel planner integrations.

Each factory function accepts a provider (or service) instance and returns a
LangChain ``Tool`` that:
  1. Accepts a JSON string input from the LLM agent.
  2. Parses the JSON, calls the underlying async provider method.
  3. Returns a JSON string result (or an error message string on failure).

This design supports dependency injection — the actual provider (real or mock)
is passed in at runtime.
"""

import asyncio
import json
from datetime import date
from typing import Optional

from langchain_core.tools import Tool

from travel_planner.integrations.base_provider import (
    BaseActivityProvider,
    BaseFlightProvider,
    BaseHotelProvider,
    BaseWeatherProvider,
)
from travel_planner.services.cache_service import CacheService
from travel_planner.services.rag_service import RAGService


def _run_async(coro):
    """Run an async coroutine from a sync context.

    If an event loop is already running (e.g. inside FastAPI), schedule the
    coroutine on that loop.  Otherwise create a new loop.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor() as pool:
        return pool.submit(asyncio.run, coro).result()


# ── Flight search ────────────────────────────────────────────────────


def create_flight_search_tool(provider: BaseFlightProvider) -> Tool:
    """Wrap a flight provider as a LangChain Tool."""

    def _search(input_str: str) -> str:
        try:
            params = json.loads(input_str)
            result = _run_async(
                provider.search_flights(
                    origin=params["origin"],
                    destination=params["destination"],
                    departure_date=date.fromisoformat(params["departure_date"]),
                    return_date=(
                        date.fromisoformat(params["return_date"])
                        if params.get("return_date")
                        else None
                    ),
                    num_passengers=params.get("num_passengers", 1),
                )
            )
            return json.dumps(result, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="flight_search",
        description=(
            "Search for flights between two cities on given dates. "
            "Input: JSON with origin, destination, departure_date, "
            "return_date, num_passengers."
        ),
        func=_search,
    )


# ── Hotel search ─────────────────────────────────────────────────────


def create_hotel_search_tool(provider: BaseHotelProvider) -> Tool:
    """Wrap a hotel provider as a LangChain Tool."""

    def _search(input_str: str) -> str:
        try:
            params = json.loads(input_str)
            result = _run_async(
                provider.search_hotels(
                    city=params["city"],
                    checkin_date=date.fromisoformat(params["checkin_date"]),
                    checkout_date=date.fromisoformat(params["checkout_date"]),
                    max_price_per_night=params.get("max_price_per_night"),
                    star_rating=params.get("star_rating"),
                )
            )
            return json.dumps(result, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="hotel_search",
        description=(
            "Search for hotels in a city within a budget range. "
            "Input: JSON with city, checkin_date, checkout_date, "
            "max_price_per_night, star_rating."
        ),
        func=_search,
    )


# ── Activities search ────────────────────────────────────────────────


def create_activities_search_tool(provider: BaseActivityProvider) -> Tool:
    """Wrap an activity provider as a LangChain Tool."""

    def _search(input_str: str) -> str:
        try:
            params = json.loads(input_str)
            result = _run_async(
                provider.search_activities(
                    city=params["city"],
                    interests=params.get("interests", []),
                    max_results=params.get("max_results", 20),
                )
            )
            return json.dumps(result, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="activities_search",
        description=(
            "Search for activities and attractions in a city. "
            "Input: JSON with city, interests (list), max_results."
        ),
        func=_search,
    )


# ── Weather forecast ─────────────────────────────────────────────────


def create_weather_tool(provider: BaseWeatherProvider) -> Tool:
    """Wrap a weather provider as a LangChain Tool."""

    def _forecast(input_str: str) -> str:
        try:
            params = json.loads(input_str)
            result = _run_async(
                provider.get_forecast(
                    city=params["city"],
                    start_date=date.fromisoformat(params["start_date"]),
                    end_date=date.fromisoformat(params["end_date"]),
                )
            )
            return json.dumps(result, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="weather_forecast",
        description=(
            "Get weather forecast for a city on given dates. "
            "Input: JSON with city, start_date, end_date."
        ),
        func=_forecast,
    )


# ── RAG retrieval ────────────────────────────────────────────────────


def create_rag_tool(rag_service: RAGService) -> Tool:
    """Wrap the RAG service as a LangChain Tool."""

    def _retrieve(input_str: str) -> str:
        try:
            # Accept either a plain query string or JSON with optional params
            try:
                params = json.loads(input_str)
                query = params.get("query", input_str)
                collection = params.get("collection", "travel_knowledge")
                city_filter = params.get("city_filter")
                k = params.get("k", 5)
            except (json.JSONDecodeError, AttributeError):
                query = input_str
                collection = "travel_knowledge"
                city_filter = None
                k = 5

            results = rag_service.retrieve_context(
                query=query,
                collection_name=collection,
                city_filter=city_filter,
                k=k,
            )
            return json.dumps(results, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="rag_retrieve",
        description=(
            "Retrieve contextual travel information (visa rules, tips, "
            "cost-of-living) from the knowledge base. "
            "Input: natural language query string, or JSON with query, "
            "collection, city_filter, k."
        ),
        func=_retrieve,
    )


# ── Cache lookup ─────────────────────────────────────────────────────


def create_cache_tool(cache_service: CacheService) -> Tool:
    """Wrap the cache service as a LangChain Tool."""

    def _lookup(input_str: str) -> str:
        try:
            # Accept either a plain key string or JSON with a "key" field
            try:
                params = json.loads(input_str)
                key = params.get("key", input_str)
            except (json.JSONDecodeError, AttributeError):
                key = input_str

            result = _run_async(cache_service.get(key))
            if result is None:
                return json.dumps({"result": None, "cache_hit": False})
            return json.dumps({"result": result, "cache_hit": True})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return Tool(
        name="cache_lookup",
        description=(
            "Check Redis cache for previously fetched API results. "
            "Input: cache key string."
        ),
        func=_lookup,
    )
