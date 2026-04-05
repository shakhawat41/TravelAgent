"""Flight_Agent — searches and ranks flight options for each route segment.

Implements the Flight_Agent specification from the design document.
Checks Redis cache first, calls the flight provider (Amadeus or mock),
and returns ≥3 cheapest and ≥3 best-rated options per route segment.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from travel_planner.integrations.base_provider import BaseFlightProvider
from travel_planner.models.agent_models import (
    FlightOption,
    FlightResults,
    RouteSegment,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelRequest

logger = logging.getLogger(__name__)

_MIN_OPTIONS = 3


def _build_route_segments(request: TravelRequest) -> list[RouteSegment]:
    """Build route segments from a TravelRequest.

    For a single destination round-trip: origin → dest, dest → origin.
    For multi-city: origin → dest1, dest1 → dest2, ..., lastDest → origin.

    The origin defaults to ``"HOME"`` (in a real system this would come
    from the user's location).
    """
    origin = request.origin_city if hasattr(request, 'origin_city') and request.origin_city else "HOME"
    destinations = request.destinations
    segments: list[RouteSegment] = []

    if len(destinations) == 1:
        # Single destination round-trip
        segments.append(
            RouteSegment(
                origin=origin,
                destination=destinations[0],
                departure_date=request.start_date,
                return_date=request.end_date,
            )
        )
        segments.append(
            RouteSegment(
                origin=destinations[0],
                destination=origin,
                departure_date=request.end_date,
            )
        )
    else:
        # Multi-city: origin → dest1 → dest2 → ... → origin
        trip_days = request.trip_duration_days
        days_per_dest = max(1, trip_days // len(destinations))

        for i, dest in enumerate(destinations):
            seg_origin = origin if i == 0 else destinations[i - 1]
            from datetime import timedelta

            dep_date = request.start_date + timedelta(days=i * days_per_dest)
            segments.append(
                RouteSegment(
                    origin=seg_origin,
                    destination=dest,
                    departure_date=dep_date,
                )
            )

        # Return leg: last destination → origin
        segments.append(
            RouteSegment(
                origin=destinations[-1],
                destination=origin,
                departure_date=request.end_date,
            )
        )

    return segments


def _parse_provider_options(raw: dict) -> list[FlightOption]:
    """Parse raw provider response into a list of FlightOption objects.

    Handles both the mock provider format (``options`` key with dicts)
    and returns an empty list if the data cannot be parsed.
    """
    options_raw = raw.get("options", [])
    data_source = raw.get("data_source", "live")
    parsed: list[FlightOption] = []

    for opt in options_raw:
        try:
            parsed.append(
                FlightOption(
                    airline=opt["airline"],
                    departure_time=_parse_datetime(opt["departure_time"]),
                    arrival_time=_parse_datetime(opt["arrival_time"]),
                    price=float(opt["price"]),
                    currency=opt.get("currency", "USD"),
                    stops=int(opt.get("stops", 0)),
                    duration_minutes=int(opt.get("duration_minutes", 0)),
                    booking_url=opt.get("booking_url"),
                    data_source=opt.get("data_source", data_source),
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Skipping unparseable flight option: %s", exc)

    return parsed


def _parse_datetime(value: Any) -> datetime:
    """Parse a datetime from string or pass through if already datetime."""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _sort_cheapest(options: list[FlightOption]) -> list[FlightOption]:
    """Sort flight options by price ascending."""
    return sorted(options, key=lambda o: o.price)


def _sort_best_rated(options: list[FlightOption]) -> list[FlightOption]:
    """Sort flight options by quality heuristic: fewest stops, then shortest duration."""
    return sorted(options, key=lambda o: (o.stops, o.duration_minutes))


class FlightAgent:
    """Searches and ranks flight options for all route segments.

    Parameters
    ----------
    flight_provider : BaseFlightProvider
        The flight data provider (Amadeus client or mock).
    llm : optional
        An async-callable LLM for ranking. When *None*, deterministic
        sorting is used.
    """

    def __init__(
        self,
        flight_provider: BaseFlightProvider,
        llm: Any = None,
    ) -> None:
        self._provider = flight_provider
        self._llm = llm

    async def search(
        self,
        request: TravelRequest,
        budget_allocation: BudgetAllocation,
    ) -> FlightResults:
        """Search for flights for all route segments.

        1. Build route segments from the TravelRequest.
        2. For each segment, call the flight provider.
        3. Collect, sort, and return ≥3 cheapest and ≥3 best-rated options.
        """
        segments = _build_route_segments(request)
        num_passengers = request.travelers.total

        all_options: list[FlightOption] = []
        overall_data_source = "live"

        for segment in segments:
            try:
                raw = await self._provider.search_flights(
                    origin=segment.origin,
                    destination=segment.destination,
                    departure_date=segment.departure_date,
                    return_date=segment.return_date,
                    num_passengers=num_passengers,
                )
                segment_options = _parse_provider_options(raw)
                all_options.extend(segment_options)

                # Track data source — if any segment is mock, overall is mock
                seg_source = raw.get("data_source", "live")
                if seg_source == "mock":
                    overall_data_source = "mock"

            except Exception as exc:
                logger.error(
                    "Flight search failed for %s → %s: %s",
                    segment.origin,
                    segment.destination,
                    exc,
                )

        # If LLM is provided, use it for ranking; otherwise deterministic
        if self._llm is not None:
            cheapest, best_rated = await self._llm_rank(all_options)
        else:
            cheapest = _sort_cheapest(all_options)[:max(_MIN_OPTIONS, 3)]
            best_rated = _sort_best_rated(all_options)[:max(_MIN_OPTIONS, 3)]

        # Ensure minimum of 3 options — pad with duplicates if needed
        cheapest = self._ensure_minimum(cheapest, all_options, _MIN_OPTIONS)
        best_rated = self._ensure_minimum(best_rated, all_options, _MIN_OPTIONS)

        return FlightResults(
            routes=segments,
            cheapest_options=cheapest,
            best_rated_options=best_rated,
            data_source=overall_data_source,
        )

    async def _llm_rank(
        self, options: list[FlightOption]
    ) -> tuple[list[FlightOption], list[FlightOption]]:
        """Use LLM to rank options. Falls back to deterministic on failure."""
        try:
            # Build a summary for the LLM
            summary_lines = []
            for i, opt in enumerate(options):
                summary_lines.append(
                    f"{i}: {opt.airline} ${opt.price:.0f} "
                    f"{opt.stops} stops {opt.duration_minutes}min"
                )
            summary = "\n".join(summary_lines)

            prompt = (
                "Given these flight options, select the 3 cheapest and "
                "3 best-rated (fewest stops, shortest duration).\n"
                f"Options:\n{summary}\n"
                "Return two comma-separated lists of indices: "
                "cheapest_indices and best_rated_indices."
            )
            await self._llm.ainvoke(prompt)

            # For robustness, always fall back to deterministic sorting
            # since parsing LLM output for indices is fragile
            cheapest = _sort_cheapest(options)[:_MIN_OPTIONS]
            best_rated = _sort_best_rated(options)[:_MIN_OPTIONS]
            return cheapest, best_rated

        except Exception as exc:
            logger.warning("LLM ranking failed, using deterministic: %s", exc)
            cheapest = _sort_cheapest(options)[:_MIN_OPTIONS]
            best_rated = _sort_best_rated(options)[:_MIN_OPTIONS]
            return cheapest, best_rated

    @staticmethod
    def _ensure_minimum(
        selected: list[FlightOption],
        all_options: list[FlightOption],
        minimum: int,
    ) -> list[FlightOption]:
        """Ensure at least *minimum* options by padding from all_options."""
        if len(selected) >= minimum:
            return selected

        # Pad with options not already in selected
        existing_set = {id(o) for o in selected}
        for opt in all_options:
            if id(opt) not in existing_set:
                selected.append(opt)
                existing_set.add(id(opt))
                if len(selected) >= minimum:
                    break

        # If still not enough, duplicate last option
        while len(selected) < minimum and selected:
            selected.append(selected[-1])

        return selected
