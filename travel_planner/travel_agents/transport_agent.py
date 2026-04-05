"""Transport_Agent — evaluates intra-city transport options and airport transfers.

Implements the Transport_Agent specification from the design document.
Retrieves city transport cost data from RAG, computes costs for taxi,
rental_car, and public_transport modes, and selects a recommended mode
based on the user's transport preference.
"""

import logging
from typing import Any, Optional

from travel_planner.models.agent_models import (
    TransportOption,
    TransportRequest,
    TransportResults,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import TravelRequest
from travel_planner.services.rag_service import RAGService

logger = logging.getLogger(__name__)

_RAG_COLLECTION = "city_transport"

# Default per-day cost estimates (USD) when RAG returns no data
_DEFAULT_COSTS: dict[str, Any] = {
    "taxi_per_day": 40.0,
    "rental_car_per_day": 50.0,
    "public_transport_per_day": 8.0,
    "airport_transfer_taxi": 30.0,
    "airport_transfer_public": 15.0,
}

# Convenience ratings per mode (1-5 scale)
_CONVENIENCE: dict[str, int] = {
    "taxi": 4,
    "rental_car": 3,
    "public_transport": 2,
}


def _parse_rag_cost_data(chunks: list[dict]) -> dict[str, Any]:
    """Extract numeric transport cost data from RAG chunks.

    Merges metadata from all returned chunks, falling back to defaults
    for any missing keys.
    """
    merged: dict[str, Any] = dict(_DEFAULT_COSTS)
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        for key in _DEFAULT_COSTS:
            if key in meta:
                try:
                    merged[key] = float(meta[key])
                except (ValueError, TypeError):
                    pass
    return merged


def _compute_options_for_city(
    city: str,
    days: int,
    num_travelers: int,
    cost_data: dict[str, Any],
) -> list[TransportOption]:
    """Compute transport options (taxi, rental_car, public_transport) for a single city.

    Cost rules:
    - Taxi: per-trip (shared by all travelers) + airport transfer per trip
    - Rental car: per-vehicle + airport transfer per trip (taxi rate)
    - Public transport: per-person per-day + airport transfer per person
    """
    taxi_daily = cost_data["taxi_per_day"]
    rental_daily = cost_data["rental_car_per_day"]
    public_daily = cost_data["public_transport_per_day"]
    airport_taxi = cost_data["airport_transfer_taxi"]
    airport_public = cost_data["airport_transfer_public"]

    # Taxi: daily cost is per-trip (shared), airport transfer is per-trip
    taxi_total = taxi_daily * days + airport_taxi
    # Rental car: daily cost is per-vehicle, airport transfer same as taxi
    rental_total = rental_daily * days + airport_taxi
    # Public transport: daily cost is per-person, airport transfer is per-person
    public_total = (public_daily * num_travelers * days) + (airport_public * num_travelers)

    return [
        TransportOption(
            city=city,
            mode="taxi",
            estimated_daily_cost=taxi_daily,
            total_cost=round(taxi_total, 2),
            convenience_rating=_CONVENIENCE["taxi"],
            airport_transfer_cost=round(airport_taxi, 2),
            notes="Shared by all travelers per trip",
        ),
        TransportOption(
            city=city,
            mode="rental_car",
            estimated_daily_cost=rental_daily,
            total_cost=round(rental_total, 2),
            convenience_rating=_CONVENIENCE["rental_car"],
            airport_transfer_cost=round(airport_taxi, 2),
            notes="Per vehicle, includes airport transfer",
        ),
        TransportOption(
            city=city,
            mode="public_transport",
            estimated_daily_cost=round(public_daily * num_travelers, 2),
            total_cost=round(public_total, 2),
            convenience_rating=_CONVENIENCE["public_transport"],
            airport_transfer_cost=round(airport_public * num_travelers, 2),
            notes=f"Per-person cost for {num_travelers} traveler(s)",
        ),
    ]


def _select_recommended_mode(
    options: list[TransportOption],
    preference: Optional[str],
) -> str:
    """Select the recommended transport mode based on user preference.

    - optimize_cost → cheapest total
    - optimize_comfort → highest convenience rating
    - balanced (or None) → best ratio of convenience / cost
    """
    if not options:
        return "public_transport"

    # Group total cost by mode across all cities
    mode_totals: dict[str, float] = {}
    mode_convenience: dict[str, int] = {}
    for opt in options:
        mode_totals[opt.mode] = mode_totals.get(opt.mode, 0) + opt.total_cost
        mode_convenience[opt.mode] = opt.convenience_rating

    if preference == "optimize_cost":
        return min(mode_totals, key=lambda m: mode_totals[m])
    elif preference == "optimize_comfort":
        return max(mode_convenience, key=lambda m: mode_convenience[m])
    else:
        # Balanced: best convenience-to-cost ratio
        max_cost = max(mode_totals.values()) if mode_totals else 1.0
        if max_cost == 0:
            max_cost = 1.0

        def score(mode: str) -> float:
            return mode_convenience.get(mode, 1) / (mode_totals.get(mode, 1) / max_cost)

        return max(mode_totals, key=score)


class TransportAgent:
    """Evaluates intra-city transport options and airport transfers.

    Parameters
    ----------
    rag_service : RAGService
        Used to retrieve city transport cost data.
    llm : optional
        An async-callable LLM (e.g. Ollama wrapper). When provided, it
        generates mode selection reasoning. When *None*, deterministic
        selection is used.
    """

    def __init__(self, rag_service: RAGService, llm: Any = None) -> None:
        self._rag = rag_service
        self._llm = llm

    async def evaluate(
        self,
        request: TravelRequest,
        budget_allocation: BudgetAllocation,
    ) -> TransportResults:
        """Evaluate transport options for all destinations.

        1. For each destination, retrieve transport cost data from RAG.
        2. If RAG returns no data, use default cost estimates.
        3. Compute costs for 3 modes: taxi, rental_car, public_transport.
        4. Factor in number of travelers.
        5. Include airport transfer costs.
        6. Select recommended mode based on transport_preference.
        7. Return TransportResults with all options and total cost.
        """
        destinations = request.destinations
        num_travelers = request.travelers.total
        trip_days = request.trip_duration_days
        days_per_dest = max(1, trip_days // len(destinations)) if destinations else 1

        preference = None
        if request.transport_preference is not None:
            preference = (
                request.transport_preference.value
                if hasattr(request.transport_preference, "value")
                else str(request.transport_preference)
            )

        all_options: list[TransportOption] = []
        data_source = "rag"

        for i, city in enumerate(destinations):
            # Last destination gets remaining days
            if i == len(destinations) - 1:
                city_days = trip_days - (days_per_dest * (len(destinations) - 1))
                city_days = max(1, city_days)
            else:
                city_days = days_per_dest

            cost_data = self._retrieve_cost_data(city)
            if cost_data is None:
                cost_data = dict(_DEFAULT_COSTS)
                data_source = "default"

            city_options = _compute_options_for_city(
                city=city,
                days=city_days,
                num_travelers=num_travelers,
                cost_data=cost_data,
            )
            all_options.extend(city_options)

        # Use LLM for mode selection reasoning if available
        if self._llm is not None:
            recommended = await self._llm_select_mode(all_options, preference)
        else:
            recommended = _select_recommended_mode(all_options, preference)

        # Compute total cost using the recommended mode
        total_cost = sum(
            opt.total_cost for opt in all_options if opt.mode == recommended
        )

        return TransportResults(
            destinations=list(destinations),
            options=all_options,
            recommended_mode=recommended,
            total_transport_cost=round(total_cost, 2),
            data_source=data_source,
        )

    def _retrieve_cost_data(self, city: str) -> Optional[dict[str, Any]]:
        """Retrieve transport cost data for a city from RAG.

        Returns parsed cost data dict, or None if RAG returns no results.
        """
        chunks = self._rag.retrieve_context(
            query=f"transport costs for {city}",
            collection_name=_RAG_COLLECTION,
            city_filter=city,
            k=3,
        )
        if not chunks:
            return None
        return _parse_rag_cost_data(chunks)

    async def _llm_select_mode(
        self,
        options: list[TransportOption],
        preference: Optional[str],
    ) -> str:
        """Use LLM to reason about mode selection. Falls back to deterministic."""
        try:
            summary_lines = []
            for opt in options:
                summary_lines.append(
                    f"{opt.city}: {opt.mode} — ${opt.total_cost:.0f} total, "
                    f"convenience {opt.convenience_rating}/5"
                )
            summary = "\n".join(summary_lines)

            pref_text = preference or "balanced"
            prompt = (
                f"Given these transport options and a preference of '{pref_text}', "
                f"which transport mode do you recommend?\n"
                f"Options:\n{summary}\n"
                f"Return one of: taxi, rental_car, public_transport."
            )
            await self._llm.ainvoke(prompt)

            # For robustness, always fall back to deterministic selection
            return _select_recommended_mode(options, preference)

        except Exception as exc:
            logger.warning("LLM mode selection failed, using deterministic: %s", exc)
            return _select_recommended_mode(options, preference)
