"""Budget_Agent — deterministic budget allocation with optional LLM rationale.

Implements the allocation and rebalancing algorithms from the design document.
The RAG service provides cost-of-living data; the LLM (if provided) generates
a human-readable rationale string.
"""

import logging
from copy import deepcopy
from typing import Any, Optional

from travel_planner.models.budget_models import (
    BudgetAllocation,
    BudgetInfeasibilityReport,
    MinimumCostBreakdown,
)
from travel_planner.models.travel_models import TravelRequest
from travel_planner.services.rag_service import RAGService

logger = logging.getLogger(__name__)

# ── Default per-day cost estimates (USD) used when RAG returns no data ───
_DEFAULT_COST_DATA: dict[str, Any] = {
    "col_index": 1.0,
    "cheapest_flight_per_person": 300.0,
    "cheapest_hotel_per_night": 50.0,
    "min_transport_per_day": 10.0,
    "min_food_per_person_per_day": 15.0,
}

_RAG_COLLECTION = "city_cost_of_living"


class BudgetAgent:
    """Allocates and rebalances a travel budget across spending categories.

    Parameters
    ----------
    rag_service : RAGService
        Used to retrieve cost-of-living data for each destination.
    llm : optional
        An async-callable LLM (e.g. Ollama wrapper). When provided, it
        generates the ``rationale`` field.  When *None*, the agent uses
        the deterministic algorithm only — making it fully testable
        without an LLM backend.
    """

    def __init__(self, rag_service: RAGService, llm: Any = None) -> None:
        self._rag = rag_service
        self._llm = llm

    # ── Public API ────────────────────────────────────────────────────

    async def allocate_budget(self, request: TravelRequest) -> BudgetAllocation:
        """Allocate budget across categories.

        Returns an infeasible allocation when the budget cannot cover the
        minimum viable trip cost.
        """
        cost_data = self._retrieve_cost_data(request.destinations)
        total = request.budget
        days = request.trip_duration_days
        num_travelers = request.travelers.total

        # Step 0: Budget feasibility check
        min_flights = self._estimate_cheapest_flights(request.destinations, num_travelers, cost_data)
        min_hotels = self._estimate_cheapest_hotels(request.destinations, days, cost_data)
        min_transport = self._estimate_minimal_transport(request.destinations, days, cost_data)
        min_food = self._estimate_minimal_food(request.destinations, days, num_travelers, cost_data)
        minimum_viable_cost = min_flights + min_hotels + min_transport + min_food

        if total < minimum_viable_cost:
            return BudgetAllocation(
                total_budget=total,
                currency=request.currency,
                feasible=False,
                infeasibility_report=BudgetInfeasibilityReport(
                    minimum_viable_cost=minimum_viable_cost,
                    currency=request.currency,
                    minimum_breakdown=MinimumCostBreakdown(
                        flights=min_flights,
                        accommodation=min_hotels,
                        transport=min_transport,
                        food=min_food,
                    ),
                    suggestions=[
                        f"Increase budget to at least {minimum_viable_cost:.0f} {request.currency}",
                        f"Reduce trip duration from {days} days",
                        "Consider alternative destinations with lower cost-of-living",
                        "Reduce number of travelers",
                    ],
                ),
            )

        # Step 1: Reserve miscellaneous buffer (≥5%)
        misc_rate = 0.05
        misc = total * misc_rate
        remaining = total - misc

        # Step 2: Compute base proportions from cost-of-living index
        avg_col = self._average_col_index(request.destinations, cost_data)

        if avg_col > 1.3:
            flight_pct, hotel_pct, transport_pct, activity_pct, food_pct = 0.30, 0.28, 0.08, 0.15, 0.19
        elif avg_col > 0.8:
            flight_pct, hotel_pct, transport_pct, activity_pct, food_pct = 0.32, 0.25, 0.08, 0.17, 0.18
        else:
            flight_pct, hotel_pct, transport_pct, activity_pct, food_pct = 0.40, 0.20, 0.07, 0.15, 0.18

        # Step 3: Apply preference adjustments
        tp = request.transport_preference
        if tp is not None:
            tp_val = tp.value if hasattr(tp, "value") else str(tp)
        else:
            tp_val = None

        if tp_val == "optimize_cost":
            transport_pct -= 0.02
            activity_pct += 0.02
        elif tp_val == "optimize_comfort":
            transport_pct += 0.03
            activity_pct -= 0.03

        fp = request.food_preference
        if fp is not None:
            fp_val = fp.value if hasattr(fp, "value") else str(fp)
        else:
            fp_val = None

        if fp_val == "premium":
            food_pct += 0.05
            activity_pct -= 0.05
        elif fp_val == "budget":
            food_pct -= 0.05
            activity_pct += 0.05

        # Step 4: Compute absolute amounts
        flights = remaining * flight_pct
        accommodation = remaining * hotel_pct
        transport = remaining * transport_pct
        activities = remaining * activity_pct
        food = remaining * food_pct

        # Step 5: Normalize to ensure sum == remaining
        raw_sum = flights + accommodation + transport + activities + food
        if raw_sum > 0:
            scale = remaining / raw_sum
            flights *= scale
            accommodation *= scale
            transport *= scale
            activities *= scale
            food *= scale

        # Generate rationale via LLM if available
        rationale = await self._generate_rationale(request, cost_data, avg_col)

        return BudgetAllocation(
            total_budget=total,
            currency=request.currency,
            feasible=True,
            flights=round(flights, 2),
            accommodation=round(accommodation, 2),
            transport=round(transport, 2),
            activities=round(activities, 2),
            food=round(food, 2),
            miscellaneous=round(misc, 2),
            rationale=rationale,
        )

    async def rebalance(
        self, allocation: BudgetAllocation, actual_costs: dict[str, float]
    ) -> BudgetAllocation:
        """Rebalance allocation when actual costs exceed budget by >10%.

        Follows the design's rebalancing algorithm:
        1. Reduce flexible categories (activities, food, transport) proportionally
        2. If still over, reduce fixed categories (flights, accommodation) by up to 15%
        3. Ensure miscellaneous buffer ≥ 5%
        4. Normalize to ensure sum == total_budget
        """
        budget = allocation.total_budget
        overrun = sum(actual_costs.values()) - budget

        if overrun <= budget * 0.10:
            return allocation  # Within tolerance

        new_alloc = deepcopy(allocation)
        remaining_overrun = overrun

        # Step 1: Reduce flexible categories proportionally
        flexible_categories = ["activities", "food", "transport"]
        for category in flexible_categories:
            current = getattr(new_alloc, category)
            max_reduction = current * 0.30
            reduction = min(max_reduction, remaining_overrun * 0.4)
            setattr(new_alloc, category, current - reduction)
            remaining_overrun -= reduction
            if remaining_overrun <= 0:
                break

        # Step 2: If still over, reduce fixed categories by up to 15%
        if remaining_overrun > 0:
            fixed_categories = ["flights", "accommodation"]
            for category in fixed_categories:
                current = getattr(new_alloc, category)
                max_reduction = current * 0.15
                reduction = min(max_reduction, remaining_overrun)
                setattr(new_alloc, category, current - reduction)
                remaining_overrun -= reduction
                if remaining_overrun <= 0:
                    break

        # Step 3: Ensure miscellaneous buffer ≥ 5%
        min_misc = budget * 0.05
        if new_alloc.miscellaneous < min_misc:
            deficit = min_misc - new_alloc.miscellaneous
            new_alloc.activities = max(0, new_alloc.activities - deficit)
            new_alloc.miscellaneous = min_misc

        # Step 4: Normalize to ensure sum == total_budget
        self._normalize(new_alloc)

        return new_alloc

    # ── Private helpers ──────────────────────────────────────────────

    def _retrieve_cost_data(self, destinations: list[str]) -> dict[str, dict[str, Any]]:
        """Retrieve cost-of-living data for each destination from RAG.

        Returns a dict mapping city name → cost data dict.
        Falls back to defaults when RAG returns no data.
        """
        result: dict[str, dict[str, Any]] = {}
        for city in destinations:
            chunks = self._rag.retrieve_context(
                query=f"cost of living data for {city}",
                collection_name=_RAG_COLLECTION,
                city_filter=city,
                k=3,
            )
            if chunks:
                result[city] = self._parse_cost_chunks(chunks, city)
            else:
                result[city] = dict(_DEFAULT_COST_DATA)
        return result

    @staticmethod
    def _parse_cost_chunks(chunks: list[dict], city: str) -> dict[str, Any]:
        """Extract numeric cost data from RAG chunks.

        Looks for known keys in chunk metadata; falls back to defaults
        for any missing values.
        """
        merged: dict[str, Any] = dict(_DEFAULT_COST_DATA)
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            for key in _DEFAULT_COST_DATA:
                if key in meta:
                    try:
                        merged[key] = float(meta[key])
                    except (ValueError, TypeError):
                        pass
        return merged

    @staticmethod
    def _average_col_index(destinations: list[str], cost_data: dict[str, dict]) -> float:
        """Compute the average cost-of-living index across destinations."""
        indices = [cost_data[city]["col_index"] for city in destinations if city in cost_data]
        return sum(indices) / len(indices) if indices else 1.0

    @staticmethod
    def _estimate_cheapest_flights(
        destinations: list[str], num_travelers: int, cost_data: dict[str, dict]
    ) -> float:
        total = 0.0
        for city in destinations:
            per_person = cost_data.get(city, _DEFAULT_COST_DATA)["cheapest_flight_per_person"]
            total += per_person * num_travelers
        return total

    @staticmethod
    def _estimate_cheapest_hotels(
        destinations: list[str], days: int, cost_data: dict[str, dict]
    ) -> float:
        if not destinations:
            return 0.0
        days_per_dest = max(1, days // len(destinations))
        total = 0.0
        for city in destinations:
            per_night = cost_data.get(city, _DEFAULT_COST_DATA)["cheapest_hotel_per_night"]
            total += per_night * days_per_dest
        return total

    @staticmethod
    def _estimate_minimal_transport(
        destinations: list[str], days: int, cost_data: dict[str, dict]
    ) -> float:
        if not destinations:
            return 0.0
        days_per_dest = max(1, days // len(destinations))
        total = 0.0
        for city in destinations:
            per_day = cost_data.get(city, _DEFAULT_COST_DATA)["min_transport_per_day"]
            total += per_day * days_per_dest
        return total

    @staticmethod
    def _estimate_minimal_food(
        destinations: list[str], days: int, num_travelers: int, cost_data: dict[str, dict]
    ) -> float:
        if not destinations:
            return 0.0
        days_per_dest = max(1, days // len(destinations))
        total = 0.0
        for city in destinations:
            per_person_day = cost_data.get(city, _DEFAULT_COST_DATA)["min_food_per_person_per_day"]
            total += per_person_day * num_travelers * days_per_dest
        return total

    async def _generate_rationale(
        self, request: TravelRequest, cost_data: dict, avg_col: float
    ) -> str:
        """Generate a human-readable rationale via LLM, or return a default."""
        if self._llm is None:
            return (
                f"Deterministic allocation based on cost-of-living index "
                f"({avg_col:.2f}) for {', '.join(request.destinations)}."
            )
        try:
            prompt = (
                f"Explain the budget allocation rationale for a "
                f"{request.budget} {request.currency} trip to "
                f"{', '.join(request.destinations)} for "
                f"{request.travelers.total} travelers over "
                f"{request.trip_duration_days} days. "
                f"Average cost-of-living index: {avg_col:.2f}."
            )
            response = await self._llm.ainvoke(prompt)
            return str(response) if response else ""
        except Exception as exc:
            logger.warning("LLM rationale generation failed: %s", exc)
            return (
                f"Deterministic allocation based on cost-of-living index "
                f"({avg_col:.2f}) for {', '.join(request.destinations)}."
            )

    @staticmethod
    def _normalize(alloc: BudgetAllocation) -> None:
        """Adjust category amounts so they sum exactly to total_budget."""
        categories = ["flights", "accommodation", "transport", "activities", "food", "miscellaneous"]
        current_sum = sum(getattr(alloc, c) for c in categories)
        if current_sum <= 0:
            return
        scale = alloc.total_budget / current_sum
        for cat in categories:
            setattr(alloc, cat, round(getattr(alloc, cat) * scale, 2))

        # Fix any rounding residual by adjusting miscellaneous
        final_sum = sum(getattr(alloc, c) for c in categories)
        diff = alloc.total_budget - final_sum
        alloc.miscellaneous = round(alloc.miscellaneous + diff, 2)
