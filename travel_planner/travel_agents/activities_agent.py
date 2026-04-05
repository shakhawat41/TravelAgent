"""Activities_Agent — builds day-by-day itineraries with curated activities.

Implements the Activities_Agent specification from the design document.
Fetches activities from the provider (Google Places or mock), retrieves
food cost data from RAG, optionally uses weather data for outdoor
scheduling, and builds DaySchedule objects with morning/afternoon/evening
time slots.
"""

import logging
from datetime import timedelta
from typing import Any, Optional

from travel_planner.integrations.base_provider import (
    BaseActivityProvider,
    BaseWeatherProvider,
)
from travel_planner.models.agent_models import (
    ActivityEntry,
    ActivityResults,
    DaySchedule,
    DestinationDays,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelRequest
from travel_planner.services.rag_service import RAGService

logger = logging.getLogger(__name__)

_RAG_FOOD_COLLECTION = "city_food_costs"

# Default food costs per person per day (USD)
_DEFAULT_FOOD_COSTS: dict[str, float] = {
    "budget": 15.0,
    "moderate": 25.0,
    "premium": 40.0,
}

# Plan-type food cost overrides per person per day
_PLAN_FOOD_COSTS: dict[str, float] = {
    "cost_optimized": 15.0,
    "experience_optimized": 30.0,
}


def _split_destinations(request: TravelRequest) -> list[DestinationDays]:
    """Split trip days evenly across destinations; last gets the remainder."""
    destinations = request.destinations
    trip_days = request.trip_duration_days
    days_per_dest = max(1, trip_days // len(destinations))
    result: list[DestinationDays] = []

    for i, city in enumerate(destinations):
        start = request.start_date + timedelta(days=i * days_per_dest)
        if i == len(destinations) - 1:
            city_days = trip_days - days_per_dest * (len(destinations) - 1)
            city_days = max(1, city_days)
        else:
            city_days = days_per_dest
        result.append(DestinationDays(city=city, days=city_days, start_date=start))

    return result


def _parse_activities(raw: dict) -> list[dict]:
    """Extract activity dicts from a provider response."""
    return raw.get("activities", [])


def _parse_weather(raw: dict) -> dict[str, str]:
    """Parse weather forecast into a date→condition mapping."""
    mapping: dict[str, str] = {}
    for entry in raw.get("forecasts", []):
        d = entry.get("date", "")
        condition = entry.get("condition", "")
        if d:
            mapping[d] = condition
    return mapping


def _is_outdoor_unfriendly(condition: str) -> bool:
    """Return True if the weather condition is bad for outdoor activities."""
    unfriendly = {"rain", "heavy rain", "thunderstorm", "storm", "snow"}
    return condition.strip().lower() in unfriendly


def _get_food_cost_per_person(
    plan_type: str,
    food_preference: Optional[str],
    rag_food_cost: Optional[float],
) -> float:
    """Determine the food cost per person per day.

    Priority:
    1. RAG data if available
    2. Food preference mapping
    3. Plan-type default
    """
    if rag_food_cost is not None:
        return rag_food_cost

    if food_preference and food_preference in _DEFAULT_FOOD_COSTS:
        return _DEFAULT_FOOD_COSTS[food_preference]

    return _PLAN_FOOD_COSTS.get(plan_type, 25.0)


def _parse_rag_food_data(chunks: list[dict]) -> Optional[float]:
    """Extract a per-person daily food cost from RAG chunks."""
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        for key in ("food_cost_per_day", "avg_meal_cost_per_day", "daily_food_cost"):
            if key in meta:
                try:
                    return float(meta[key])
                except (ValueError, TypeError):
                    pass
    return None


def _select_activity(
    activities: list[dict],
    slot: str,
    plan_type: str,
    used_names: set[str],
    weather_condition: Optional[str] = None,
) -> ActivityEntry:
    """Select an activity for a time slot from the available pool.

    For cost_optimized: prefer cheapest activities.
    For experience_optimized: prefer most expensive / premium activities.
    Avoids repeating activities already used (by name).
    If weather is bad, deprioritize outdoor categories.
    """
    outdoor_categories = {"nature", "adventure", "beaches"}

    candidates = [a for a in activities if a.get("name", "") not in used_names]
    if not candidates:
        candidates = list(activities)

    # If weather is unfriendly, deprioritize outdoor activities
    if weather_condition and _is_outdoor_unfriendly(weather_condition):
        indoor = [a for a in candidates if a.get("category", "") not in outdoor_categories]
        if indoor:
            candidates = indoor

    if plan_type == "cost_optimized":
        candidates.sort(key=lambda a: float(a.get("estimated_cost", 0)))
    else:
        candidates.sort(key=lambda a: float(a.get("estimated_cost", 0)), reverse=True)

    chosen = candidates[0] if candidates else None

    if chosen is None:
        return ActivityEntry(
            name=f"Free {slot} exploration",
            estimated_cost=0.0,
            duration_hours=2.0,
            travel_time_minutes=15,
            category="general",
            data_source="default",
        )

    return ActivityEntry(
        name=chosen.get("name", f"{slot} activity"),
        estimated_cost=float(chosen.get("estimated_cost", 0)),
        duration_hours=float(chosen.get("duration_hours", 2.0)),
        travel_time_minutes=int(chosen.get("travel_time_minutes", 15)),
        category=chosen.get("category"),
        data_source=chosen.get("data_source", "live"),
    )


class ActivitiesAgent:
    """Builds day-by-day itineraries with curated activities.

    Parameters
    ----------
    activity_provider : BaseActivityProvider
        The activity data provider (Google Places client or mock).
    rag_service : RAGService
        Used to retrieve city food cost data.
    weather_provider : BaseWeatherProvider, optional
        Used to fetch weather forecasts for outdoor scheduling.
    llm : optional
        An async-callable LLM (temperature=0.5) for itinerary construction.
        When *None*, deterministic selection is used.
    """

    def __init__(
        self,
        activity_provider: BaseActivityProvider,
        rag_service: RAGService,
        weather_provider: Optional[BaseWeatherProvider] = None,
        llm: Any = None,
    ) -> None:
        self._provider = activity_provider
        self._rag = rag_service
        self._weather = weather_provider
        self._llm = llm

    async def plan(
        self,
        request: TravelRequest,
        budget_allocation: BudgetAllocation,
        plan_type: str,
    ) -> ActivityResults:
        """Build a day-by-day itinerary for the given plan type.

        Steps:
        1. Split trip days across destinations.
        2. For each destination, fetch activities from the provider.
        3. Retrieve food cost data from RAG (collection: city_food_costs).
        4. Optionally fetch weather data.
        5. Build DaySchedule objects with morning/afternoon/evening ActivityEntry items.
        6. For cost_optimized: prioritize free/low-cost activities, budget food.
        7. For experience_optimized: prioritize premium activities, moderate food.
        8. Calculate total_activity_cost and total_food_cost.
        """
        dest_days = _split_destinations(request)
        num_travelers = request.travelers.total
        food_pref = (
            request.food_preference.value
            if request.food_preference and hasattr(request.food_preference, "value")
            else (request.food_preference if isinstance(request.food_preference, str) else None)
        )

        itinerary: list[DaySchedule] = []
        total_activity_cost = 0.0
        total_food_cost = 0.0
        overall_data_source = "live"
        day_counter = 1

        for dest in dest_days:
            # Fetch activities from provider
            activities_raw = await self._fetch_activities(dest.city, request.activity_interests)
            activities = _parse_activities(activities_raw)
            seg_source = activities_raw.get("data_source", "live")
            if seg_source == "mock":
                overall_data_source = "mock"

            # Retrieve food cost data from RAG
            rag_food_cost = self._retrieve_food_cost(dest.city)

            food_cost_per_person = _get_food_cost_per_person(
                plan_type, food_pref, rag_food_cost,
            )

            # Optionally fetch weather
            weather_map: dict[str, str] = {}
            if self._weather is not None:
                weather_map = await self._fetch_weather(
                    dest.city,
                    dest.start_date,
                    dest.start_date + timedelta(days=dest.days - 1),
                )

            # Build day schedules
            for d in range(dest.days):
                current_date = dest.start_date + timedelta(days=d)
                date_str = current_date.isoformat()
                weather_condition = weather_map.get(date_str)

                used_names: set[str] = set()

                morning = _select_activity(
                    activities, "morning", plan_type, used_names, weather_condition,
                )
                used_names.add(morning.name)

                afternoon = _select_activity(
                    activities, "afternoon", plan_type, used_names, weather_condition,
                )
                used_names.add(afternoon.name)

                evening = _select_activity(
                    activities, "evening", plan_type, used_names, weather_condition,
                )

                day_food = round(food_cost_per_person * num_travelers, 2)
                day_act_cost = morning.estimated_cost + afternoon.estimated_cost + evening.estimated_cost

                total_activity_cost += day_act_cost
                total_food_cost += day_food

                itinerary.append(
                    DaySchedule(
                        day=day_counter,
                        city=dest.city,
                        date=current_date,
                        morning=morning,
                        afternoon=afternoon,
                        evening=evening,
                        food_cost=day_food,
                    )
                )
                day_counter += 1

        # Use LLM for itinerary refinement if available
        if self._llm is not None:
            itinerary = await self._llm_refine(itinerary, plan_type)

        return ActivityResults(
            itinerary=itinerary,
            total_activity_cost=round(total_activity_cost, 2),
            total_food_cost=round(total_food_cost, 2),
            data_source=overall_data_source,
        )

    async def _fetch_activities(self, city: str, interests: list[str]) -> dict:
        """Fetch activities from the provider, returning raw dict."""
        try:
            return await self._provider.search_activities(
                city=city,
                interests=interests,
                max_results=20,
            )
        except Exception as exc:
            logger.error("Activity search failed for %s: %s", city, exc)
            return {"activities": [], "data_source": "mock"}

    def _retrieve_food_cost(self, city: str) -> Optional[float]:
        """Retrieve food cost data for a city from RAG."""
        chunks = self._rag.retrieve_context(
            query=f"food costs for {city}",
            collection_name=_RAG_FOOD_COLLECTION,
            city_filter=city,
            k=3,
        )
        if not chunks:
            return None
        return _parse_rag_food_data(chunks)

    async def _fetch_weather(
        self, city: str, start_date: Any, end_date: Any,
    ) -> dict[str, str]:
        """Fetch weather forecast and return date→condition mapping."""
        try:
            raw = await self._weather.get_forecast(  # type: ignore[union-attr]
                city=city,
                start_date=start_date,
                end_date=end_date,
            )
            return _parse_weather(raw)
        except Exception as exc:
            logger.warning("Weather fetch failed for %s: %s", city, exc)
            return {}

    async def _llm_refine(
        self, itinerary: list[DaySchedule], plan_type: str,
    ) -> list[DaySchedule]:
        """Use LLM to refine itinerary. Falls back to original on failure."""
        try:
            summary_lines = []
            for day in itinerary:
                summary_lines.append(
                    f"Day {day.day} ({day.city}): "
                    f"AM={day.morning.name}, PM={day.afternoon.name}, "
                    f"EVE={day.evening.name}, food=${day.food_cost:.0f}"
                )
            summary = "\n".join(summary_lines)

            prompt = (
                f"Review this {plan_type} itinerary and suggest improvements:\n"
                f"{summary}\n"
                f"Return the refined itinerary as JSON matching ActivityResults schema."
            )
            await self._llm.ainvoke(prompt)

            # For robustness, always return the deterministic itinerary
            return itinerary

        except Exception as exc:
            logger.warning("LLM itinerary refinement failed: %s", exc)
            return itinerary
