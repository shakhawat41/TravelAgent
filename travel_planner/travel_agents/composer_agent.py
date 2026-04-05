"""Composer_Agent — merges all agent outputs into two complete travel plans.

Implements the Composer_Agent specification from the design document.
Selects cheapest components for the cost-optimized plan and best-rated
components for the experience-optimized plan.  Builds CostBreakdown for
each plan, computes confidence scores, validates budget adherence, and
triggers rebalancing when the total cost deviates more than 10% from
the user budget.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from travel_planner.models.agent_models import (
    ActivityResults,
    FlightOption,
    FlightResults,
    HotelOption,
    HotelResults,
    TransportResults,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.plan_models import (
    ComposerInput,
    CostBreakdown,
    DualPlanResponse,
    TravelPlan,
)

logger = logging.getLogger(__name__)

_MAX_REBALANCE_ITERATIONS = 3
_BUDGET_TOLERANCE = 0.10  # ±10%


def _select_cheapest_flight(options: list[FlightOption]) -> list[FlightOption]:
    """Return the single cheapest flight option (as a list)."""
    if not options:
        return []
    return [min(options, key=lambda o: o.price)]


def _select_best_rated_flight(options: list[FlightOption]) -> list[FlightOption]:
    """Return the best-rated flight option (fewest stops, shortest duration)."""
    if not options:
        return []
    return [min(options, key=lambda o: (o.stops, o.duration_minutes))]


def _select_cheapest_hotel(options: list[HotelOption]) -> list[HotelOption]:
    """Return the single cheapest hotel option (as a list)."""
    if not options:
        return []
    return [min(options, key=lambda o: o.total_cost)]


def _select_best_rated_hotel(options: list[HotelOption]) -> list[HotelOption]:
    """Return the best-rated hotel option (highest star rating, then amenities count)."""
    if not options:
        return []
    return [max(options, key=lambda o: (o.star_rating, len(o.amenities)))]


def _collect_data_sources(composer_input: ComposerInput) -> list[str]:
    """Collect all data_source values from agent results."""
    sources: list[str] = []
    sources.append(f"flights:{composer_input.flight_results.data_source}")
    sources.append(f"hotels:{composer_input.hotel_results.data_source}")
    sources.append(f"transport:{composer_input.transport_results.data_source}")
    sources.append(f"activities_cost:{composer_input.activity_results_cost.data_source}")
    sources.append(f"activities_experience:{composer_input.activity_results_experience.data_source}")
    return sources


def _count_mock_sources(data_sources: list[str]) -> int:
    """Count how many data sources used mock/fallback data."""
    return sum(1 for s in data_sources if "mock" in s)


def _compute_confidence(data_sources: list[str], total_cost: float, budget: float) -> float:
    """Compute confidence score.

    Start at 1.0, reduce by 0.1 per mock data source,
    reduce by deviation * 0.5 if deviation > 5%.
    Clamp to [0.0, 1.0].
    """
    score = 1.0

    # Reduce by 0.1 per mock source
    mock_count = _count_mock_sources(data_sources)
    score -= mock_count * 0.1

    # Reduce by deviation if > 5%
    if budget > 0:
        deviation = abs(total_cost - budget) / budget
        if deviation > 0.05:
            score -= deviation * 0.5

    return max(0.0, min(1.0, score))


def _build_cost_breakdown(
    flights: list[FlightOption],
    hotels: list[HotelOption],
    transport_cost: float,
    activity_results: ActivityResults,
    miscellaneous: float,
) -> CostBreakdown:
    """Build a CostBreakdown from selected components."""
    flight_cost = sum(f.price for f in flights)
    accommodation_cost = sum(h.total_cost for h in hotels)
    activity_cost = activity_results.total_activity_cost
    food_cost = activity_results.total_food_cost

    return CostBreakdown(
        flights=flight_cost,
        accommodation=accommodation_cost,
        transport=transport_cost,
        activities=activity_cost,
        food=food_cost,
        miscellaneous=miscellaneous,
    )


def _check_budget_adherence(total_cost: float, budget: float) -> bool:
    """Return True if total_cost is within ±10% of budget."""
    if budget <= 0:
        return False
    deviation = abs(total_cost - budget) / budget
    return deviation <= _BUDGET_TOLERANCE


class ComposerAgent:
    """Merges all agent outputs into two complete travel plans.

    Parameters
    ----------
    llm : optional
        An async-callable LLM for plan narratives and confidence scoring.
        When *None*, deterministic logic is used.
    budget_agent : optional
        A BudgetAgent instance for rebalancing when budget is exceeded.
    """

    def __init__(self, llm: Any = None, budget_agent: Any = None) -> None:
        self._llm = llm
        self._budget_agent = budget_agent

    async def compose(self, composer_input: ComposerInput) -> DualPlanResponse:
        """Merge all agent outputs into two complete travel plans.

        1. Select cheapest components for cost plan, best-rated for experience plan.
        2. Build CostBreakdown for each plan.
        3. Compute confidence scores.
        4. Validate budget adherence; trigger rebalancing if exceeded (max 3 iterations).
        5. Return DualPlanResponse with status="success" or "partial".
        """
        budget = composer_input.travel_request.budget
        allocation = composer_input.budget_allocation
        data_sources = _collect_data_sources(composer_input)

        # Build cost-optimized plan
        cost_plan = self._build_cost_plan(composer_input, data_sources)

        # Build experience-optimized plan
        exp_plan = self._build_experience_plan(composer_input, data_sources)

        # Rebalancing loop
        warnings: list[str] = []
        cost_ok = _check_budget_adherence(cost_plan.total_cost, budget)
        exp_ok = _check_budget_adherence(exp_plan.total_cost, budget)

        if not cost_ok or not exp_ok:
            cost_plan, exp_plan, warnings = await self._rebalance_loop(
                composer_input, cost_plan, exp_plan, allocation, budget, data_sources
            )

        # Determine final status
        cost_ok = _check_budget_adherence(cost_plan.total_cost, budget)
        exp_ok = _check_budget_adherence(exp_plan.total_cost, budget)

        if cost_ok and exp_ok:
            status = "success"
        else:
            status = "partial"
            if not cost_ok:
                deviation_pct = abs(cost_plan.total_cost - budget) / budget * 100
                warnings.append(
                    f"Cost-optimized plan exceeds budget by {deviation_pct:.1f}%"
                )
            if not exp_ok:
                deviation_pct = abs(exp_plan.total_cost - budget) / budget * 100
                warnings.append(
                    f"Experience-optimized plan exceeds budget by {deviation_pct:.1f}%"
                )

        # Use LLM for narratives if available
        if self._llm is not None:
            await self._generate_narratives(cost_plan, exp_plan)

        return DualPlanResponse(
            status=status,
            cost_optimized=cost_plan,
            experience_optimized=exp_plan,
            warnings=warnings,
            request_id=str(uuid.uuid4()),
            generated_at=datetime.now(timezone.utc),
        )

    def _build_cost_plan(
        self, composer_input: ComposerInput, data_sources: list[str]
    ) -> TravelPlan:
        """Build the cost-optimized plan by selecting cheapest components."""
        flights = _select_cheapest_flight(
            composer_input.flight_results.cheapest_options
        )
        hotels = _select_cheapest_hotel(composer_input.hotel_results.cost_options)
        transport = composer_input.transport_results
        activities = composer_input.activity_results_cost

        # Use cheapest transport option
        cost_transport = min(
            transport.options, key=lambda o: o.total_cost, default=None
        )
        transport_cost = cost_transport.total_cost if cost_transport else 0.0
        transport_mode = cost_transport.mode if cost_transport else "public_transport"

        misc = composer_input.budget_allocation.miscellaneous
        breakdown = _build_cost_breakdown(flights, hotels, transport_cost, activities, misc)

        total_cost = breakdown.total
        confidence = _compute_confidence(
            data_sources, total_cost, composer_input.travel_request.budget
        )

        return TravelPlan(
            plan_type="cost_optimized",
            total_cost=round(total_cost, 2),
            currency=composer_input.travel_request.currency,
            cost_breakdown=CostBreakdown(
                flights=breakdown.flights,
                accommodation=breakdown.accommodation,
                transport=breakdown.transport,
                activities=breakdown.activities,
                food=breakdown.food,
                miscellaneous=round(
                    total_cost
                    - breakdown.flights
                    - breakdown.accommodation
                    - breakdown.transport
                    - breakdown.activities
                    - breakdown.food,
                    2,
                ),
            ),
            flight_details=flights,
            hotel_details=hotels,
            transport_mode=transport_mode,
            transport_cost=transport_cost,
            itinerary=activities.itinerary,
            confidence_score=round(confidence, 2),
            data_sources=data_sources,
        )

    def _build_experience_plan(
        self, composer_input: ComposerInput, data_sources: list[str]
    ) -> TravelPlan:
        """Build the experience-optimized plan by selecting best-rated components."""
        flights = _select_best_rated_flight(
            composer_input.flight_results.best_rated_options
        )
        hotels = _select_best_rated_hotel(
            composer_input.hotel_results.experience_options
        )
        transport = composer_input.transport_results
        activities = composer_input.activity_results_experience

        # Use most convenient transport option
        exp_transport = max(
            transport.options, key=lambda o: o.convenience_rating, default=None
        )
        transport_cost = exp_transport.total_cost if exp_transport else 0.0
        transport_mode = exp_transport.mode if exp_transport else "taxi"

        misc = composer_input.budget_allocation.miscellaneous
        breakdown = _build_cost_breakdown(flights, hotels, transport_cost, activities, misc)

        total_cost = breakdown.total
        confidence = _compute_confidence(
            data_sources, total_cost, composer_input.travel_request.budget
        )

        return TravelPlan(
            plan_type="experience_optimized",
            total_cost=round(total_cost, 2),
            currency=composer_input.travel_request.currency,
            cost_breakdown=CostBreakdown(
                flights=breakdown.flights,
                accommodation=breakdown.accommodation,
                transport=breakdown.transport,
                activities=breakdown.activities,
                food=breakdown.food,
                miscellaneous=round(
                    total_cost
                    - breakdown.flights
                    - breakdown.accommodation
                    - breakdown.transport
                    - breakdown.activities
                    - breakdown.food,
                    2,
                ),
            ),
            flight_details=flights,
            hotel_details=hotels,
            transport_mode=transport_mode,
            transport_cost=transport_cost,
            itinerary=activities.itinerary,
            confidence_score=round(confidence, 2),
            data_sources=data_sources,
        )

    async def _rebalance_loop(
        self,
        composer_input: ComposerInput,
        cost_plan: TravelPlan,
        exp_plan: TravelPlan,
        allocation: BudgetAllocation,
        budget: float,
        data_sources: list[str],
    ) -> tuple[TravelPlan, TravelPlan, list[str]]:
        """Attempt rebalancing up to _MAX_REBALANCE_ITERATIONS times."""
        warnings: list[str] = []
        current_allocation = allocation

        for iteration in range(_MAX_REBALANCE_ITERATIONS):
            logger.info("Rebalancing iteration %d/%d", iteration + 1, _MAX_REBALANCE_ITERATIONS)

            # Build actual costs from the worse-performing plan
            actual_costs = {
                "flights": max(
                    cost_plan.cost_breakdown.flights,
                    exp_plan.cost_breakdown.flights,
                ),
                "accommodation": max(
                    cost_plan.cost_breakdown.accommodation,
                    exp_plan.cost_breakdown.accommodation,
                ),
                "transport": max(
                    cost_plan.cost_breakdown.transport,
                    exp_plan.cost_breakdown.transport,
                ),
                "activities": max(
                    cost_plan.cost_breakdown.activities,
                    exp_plan.cost_breakdown.activities,
                ),
                "food": max(
                    cost_plan.cost_breakdown.food,
                    exp_plan.cost_breakdown.food,
                ),
                "miscellaneous": max(
                    cost_plan.cost_breakdown.miscellaneous,
                    exp_plan.cost_breakdown.miscellaneous,
                ),
            }

            if self._budget_agent is not None:
                current_allocation = await self._budget_agent.rebalance(
                    current_allocation, actual_costs
                )

            # Rebuild plans with rebalanced allocation
            updated_input = ComposerInput(
                travel_request=composer_input.travel_request,
                budget_allocation=current_allocation,
                flight_results=composer_input.flight_results,
                hotel_results=composer_input.hotel_results,
                transport_results=composer_input.transport_results,
                activity_results_cost=composer_input.activity_results_cost,
                activity_results_experience=composer_input.activity_results_experience,
            )

            cost_plan = self._build_cost_plan(updated_input, data_sources)
            exp_plan = self._build_experience_plan(updated_input, data_sources)

            cost_ok = _check_budget_adherence(cost_plan.total_cost, budget)
            exp_ok = _check_budget_adherence(exp_plan.total_cost, budget)

            if cost_ok and exp_ok:
                logger.info("Rebalancing succeeded on iteration %d", iteration + 1)
                return cost_plan, exp_plan, warnings

        warnings.append(
            f"Budget rebalancing exhausted after {_MAX_REBALANCE_ITERATIONS} iterations"
        )
        return cost_plan, exp_plan, warnings

    async def _generate_narratives(
        self, cost_plan: TravelPlan, exp_plan: TravelPlan
    ) -> None:
        """Use LLM to generate plan narratives (best-effort)."""
        try:
            prompt = (
                "Generate a brief narrative summary for two travel plans.\n"
                f"Cost-optimized total: ${cost_plan.total_cost:.2f}\n"
                f"Experience-optimized total: ${exp_plan.total_cost:.2f}\n"
                "Return a short paragraph for each plan."
            )
            await self._llm.ainvoke(prompt)
        except Exception as exc:
            logger.warning("LLM narrative generation failed: %s", exc)
