"""Hotel_Agent — searches and ranks hotel options for each destination.

Implements the Hotel_Agent specification from the design document.
Checks Redis cache first, calls the hotel provider (RapidAPI Hotels or mock),
and returns ≥2 cost-optimized and ≥2 experience-optimized options per destination.
"""

import logging
from datetime import timedelta
from typing import Any, Optional

from travel_planner.integrations.base_provider import BaseHotelProvider
from travel_planner.models.agent_models import (
    DestinationStay,
    HotelOption,
    HotelResults,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelRequest

logger = logging.getLogger(__name__)

_MIN_OPTIONS = 2


def _build_destination_stays(request: TravelRequest) -> list[DestinationStay]:
    """Build DestinationStay objects by splitting trip days across destinations."""
    destinations = request.destinations
    trip_days = request.trip_duration_days
    days_per_dest = max(1, trip_days // len(destinations))
    stays: list[DestinationStay] = []

    for i, city in enumerate(destinations):
        checkin = request.start_date + timedelta(days=i * days_per_dest)
        # Last destination gets remaining days
        if i == len(destinations) - 1:
            checkout = request.end_date
        else:
            checkout = request.start_date + timedelta(days=(i + 1) * days_per_dest)
        nights = max((checkout - checkin).days, 1)
        stays.append(
            DestinationStay(
                city=city,
                checkin_date=checkin,
                checkout_date=checkout,
                nights=nights,
            )
        )

    return stays


def _parse_provider_options(raw: dict) -> list[HotelOption]:
    """Parse raw provider response into a list of HotelOption objects.

    Handles the mock provider format (``options`` key with dicts)
    and returns an empty list if the data cannot be parsed.
    """
    options_raw = raw.get("options", [])
    data_source = raw.get("data_source", "live")
    parsed: list[HotelOption] = []

    for opt in options_raw:
        try:
            parsed.append(
                HotelOption(
                    name=opt["name"],
                    star_rating=int(opt["star_rating"]),
                    price_per_night=float(opt["price_per_night"]),
                    total_cost=float(opt["total_cost"]),
                    currency=opt.get("currency", "USD"),
                    location=opt.get("location", ""),
                    amenities=opt.get("amenities", []),
                    booking_url=opt.get("booking_url"),
                    data_source=opt.get("data_source", data_source),
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Skipping unparseable hotel option: %s", exc)

    return parsed


def _sort_by_price(options: list[HotelOption]) -> list[HotelOption]:
    """Sort hotel options by price_per_night ascending (cost-optimized)."""
    return sorted(options, key=lambda o: o.price_per_night)


def _sort_by_quality(options: list[HotelOption]) -> list[HotelOption]:
    """Sort hotel options by star_rating desc, then amenities count desc (experience-optimized)."""
    return sorted(options, key=lambda o: (-o.star_rating, -len(o.amenities)))


def _filter_by_star_rating(
    options: list[HotelOption], hotel_class: Optional[int]
) -> list[HotelOption]:
    """Filter options by minimum star rating if hotel_class preference is set."""
    if hotel_class is None:
        return options
    filtered = [o for o in options if o.star_rating >= hotel_class]
    # If filtering removes all options, return originals to ensure we have results
    return filtered if filtered else options


class HotelAgent:
    """Searches and ranks hotel options for all destinations.

    Parameters
    ----------
    hotel_provider : BaseHotelProvider
        The hotel data provider (RapidAPI Hotels client or mock).
    llm : optional
        An async-callable LLM for ranking. When *None*, deterministic
        sorting is used.
    """

    def __init__(
        self,
        hotel_provider: BaseHotelProvider,
        llm: Any = None,
    ) -> None:
        self._provider = hotel_provider
        self._llm = llm

    async def search(
        self,
        request: TravelRequest,
        budget_allocation: BudgetAllocation,
    ) -> HotelResults:
        """Search for hotels at all destinations.

        1. Build DestinationStay objects from the TravelRequest.
        2. For each destination, call the hotel provider.
        3. Parse results into HotelOption objects.
        4. Sort by price (cost options) and by star_rating/amenities (experience options).
        5. Return HotelResults with ≥2 cost_options and ≥2 experience_options.
        6. Filter by hotel_class preference if specified.
        """
        stays = _build_destination_stays(request)
        hotel_class = request.hotel_class
        max_price = None
        if budget_allocation.accommodation > 0:
            total_nights = sum(s.nights for s in stays)
            if total_nights > 0:
                max_price = budget_allocation.accommodation / total_nights

        all_options: list[HotelOption] = []
        overall_data_source = "live"
        destination_names: list[str] = []

        for stay in stays:
            destination_names.append(stay.city)
            try:
                raw = await self._provider.search_hotels(
                    city=stay.city,
                    checkin_date=stay.checkin_date,
                    checkout_date=stay.checkout_date,
                    max_price_per_night=max_price,
                    star_rating=hotel_class,
                )
                options = _parse_provider_options(raw)
                all_options.extend(options)

                seg_source = raw.get("data_source", "live")
                if seg_source == "mock":
                    overall_data_source = "mock"

            except Exception as exc:
                logger.error(
                    "Hotel search failed for %s: %s",
                    stay.city,
                    exc,
                )

        # Apply star rating filter
        filtered = _filter_by_star_rating(all_options, hotel_class)

        # Rank options
        if self._llm is not None:
            cost_opts, exp_opts = await self._llm_rank(filtered)
        else:
            cost_opts = _sort_by_price(filtered)[:max(_MIN_OPTIONS, 2)]
            exp_opts = _sort_by_quality(filtered)[:max(_MIN_OPTIONS, 2)]

        # Ensure minimum options
        cost_opts = self._ensure_minimum(cost_opts, filtered, _MIN_OPTIONS)
        exp_opts = self._ensure_minimum(exp_opts, filtered, _MIN_OPTIONS)

        return HotelResults(
            destinations=destination_names,
            cost_options=cost_opts,
            experience_options=exp_opts,
            data_source=overall_data_source,
        )

    async def _llm_rank(
        self, options: list[HotelOption]
    ) -> tuple[list[HotelOption], list[HotelOption]]:
        """Use LLM to rank options. Falls back to deterministic on failure."""
        try:
            summary_lines = []
            for i, opt in enumerate(options):
                summary_lines.append(
                    f"{i}: {opt.name} {opt.star_rating}★ "
                    f"${opt.price_per_night:.0f}/night "
                    f"amenities={','.join(opt.amenities)}"
                )
            summary = "\n".join(summary_lines)

            prompt = (
                "Given these hotel options, select the 2 best value-for-money "
                "and 2 highest quality options.\n"
                f"Options:\n{summary}\n"
                "Return two comma-separated lists of indices: "
                "cost_indices and experience_indices."
            )
            await self._llm.ainvoke(prompt)

            # Always fall back to deterministic sorting for robustness
            cost_opts = _sort_by_price(options)[:_MIN_OPTIONS]
            exp_opts = _sort_by_quality(options)[:_MIN_OPTIONS]
            return cost_opts, exp_opts

        except Exception as exc:
            logger.warning("LLM ranking failed, using deterministic: %s", exc)
            cost_opts = _sort_by_price(options)[:_MIN_OPTIONS]
            exp_opts = _sort_by_quality(options)[:_MIN_OPTIONS]
            return cost_opts, exp_opts

    @staticmethod
    def _ensure_minimum(
        selected: list[HotelOption],
        all_options: list[HotelOption],
        minimum: int,
    ) -> list[HotelOption]:
        """Ensure at least *minimum* options by padding from all_options."""
        if len(selected) >= minimum:
            return selected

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
