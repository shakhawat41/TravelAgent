"""Planner_Agent — top-level orchestrator for travel plan generation.

Validates the incoming TravelRequest, calls the Budget_Agent, short-circuits
on infeasible budgets, dispatches Flight/Hotel/Transport/Activities agents
concurrently, and finally calls the Composer_Agent to produce a
DualPlanResponse.
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from travel_planner.models.agent_models import (
    ActivityResults,
    FlightResults,
    HotelResults,
    TransportResults,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.plan_models import (
    AgentTraceEntry,
    ComposerInput,
    DualPlanResponse,
    PlannerResult,
)
from travel_planner.models.travel_models import TravelRequest
from travel_planner.services.observability import create_trace_logger

logger = logging.getLogger(__name__)


class PlannerAgent:
    """Central orchestrator that coordinates all travel-planning agents.

    Parameters
    ----------
    budget_agent : BudgetAgent
    flight_agent : FlightAgent
    hotel_agent : HotelAgent
    transport_agent : TransportAgent
    activities_agent : ActivitiesAgent
    composer_agent : ComposerAgent
    """

    def __init__(
        self,
        budget_agent: Any,
        flight_agent: Any,
        hotel_agent: Any,
        transport_agent: Any,
        activities_agent: Any,
        composer_agent: Any,
    ) -> None:
        self._budget = budget_agent
        self._flight = flight_agent
        self._hotel = hotel_agent
        self._transport = transport_agent
        self._activities = activities_agent
        self._composer = composer_agent

    async def generate_plan(self, request: TravelRequest) -> DualPlanResponse:
        """Top-level entry point for plan generation.

        1. Validate the TravelRequest (Pydantic validation).
        2. Call BudgetAgent.allocate_budget().
        3. If budget is infeasible, return immediately with status="budget_infeasible".
        4. Dispatch Flight, Hotel, Transport, Activities agents concurrently.
        5. Activities agent is called twice (cost_optimized + experience_optimized).
        6. Call ComposerAgent.compose() with all results.
        7. Return the DualPlanResponse.
        """
        request_id = str(uuid.uuid4())
        trace = create_trace_logger(request_id)
        start_time = time.monotonic()

        # Step 1: Validate input (Pydantic re-validation)
        try:
            TravelRequest.model_validate(request.model_dump())
        except ValidationError as exc:
            raise exc

        # Step 2: Call Budget_Agent
        budget_start = time.monotonic()
        allocation = await self._budget.allocate_budget(request)
        budget_elapsed = time.monotonic() - budget_start
        trace.log_step(
            agent_name="BudgetAgent",
            input_summary=f"budget={request.budget} {request.currency}, destinations={request.destinations}",
            output_summary=f"feasible={allocation.feasible}",
            elapsed_seconds=round(budget_elapsed, 3),
        )

        # Step 3: Short-circuit if infeasible
        if not allocation.feasible:
            elapsed = time.monotonic() - start_time
            return DualPlanResponse(
                status="budget_infeasible",
                infeasibility_report=allocation.infeasibility_report,
                request_id=request_id,
                generated_at=datetime.now(timezone.utc),
            )

        # Step 4 & 5: Dispatch parallel agents
        flight_results, hotel_results, transport_results, activity_cost, activity_exp = (
            await self._dispatch_parallel(request, allocation, trace)
        )

        # Step 6: Call Composer_Agent
        composer_start = time.monotonic()
        composer_input = ComposerInput(
            travel_request=request,
            budget_allocation=allocation,
            flight_results=flight_results,
            hotel_results=hotel_results,
            transport_results=transport_results,
            activity_results_cost=activity_cost,
            activity_results_experience=activity_exp,
        )
        dual_plan = await self._composer.compose(composer_input)
        composer_elapsed = time.monotonic() - composer_start
        trace.log_step(
            agent_name="ComposerAgent",
            input_summary="all agent results",
            output_summary=f"status={dual_plan.status}",
            elapsed_seconds=round(composer_elapsed, 3),
        )

        total_elapsed = time.monotonic() - start_time
        logger.info(
            "Plan generation completed in %.2fs (request_id=%s)",
            total_elapsed,
            request_id,
        )

        return dual_plan

    async def _dispatch_parallel(
        self,
        request: TravelRequest,
        allocation: BudgetAllocation,
        trace: Any,
    ) -> tuple[FlightResults, HotelResults, TransportResults, ActivityResults, ActivityResults]:
        """Dispatch Flight, Hotel, Transport, Activities agents concurrently.

        Activities agent is called twice — once for cost_optimized and once
        for experience_optimized.  Agent failures are caught, logged, and
        replaced with minimal fallback data so the composer can still run.
        """

        async def _run_flight() -> FlightResults:
            t0 = time.monotonic()
            try:
                result = await self._flight.search(request, allocation)
                trace.log_step(
                    agent_name="FlightAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"options={len(result.cheapest_options)} cheapest",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return result
            except Exception as exc:
                logger.error("FlightAgent failed: %s", exc)
                trace.log_step(
                    agent_name="FlightAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"ERROR: {exc}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return _fallback_flight_results()

        async def _run_hotel() -> HotelResults:
            t0 = time.monotonic()
            try:
                result = await self._hotel.search(request, allocation)
                trace.log_step(
                    agent_name="HotelAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"options={len(result.cost_options)} cost",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return result
            except Exception as exc:
                logger.error("HotelAgent failed: %s", exc)
                trace.log_step(
                    agent_name="HotelAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"ERROR: {exc}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return _fallback_hotel_results(request.destinations)

        async def _run_transport() -> TransportResults:
            t0 = time.monotonic()
            try:
                result = await self._transport.evaluate(request, allocation)
                trace.log_step(
                    agent_name="TransportAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"recommended={result.recommended_mode}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return result
            except Exception as exc:
                logger.error("TransportAgent failed: %s", exc)
                trace.log_step(
                    agent_name="TransportAgent",
                    input_summary=f"destinations={request.destinations}",
                    output_summary=f"ERROR: {exc}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return _fallback_transport_results(request.destinations)

        async def _run_activities(plan_type: str) -> ActivityResults:
            t0 = time.monotonic()
            try:
                result = await self._activities.plan(request, allocation, plan_type)
                trace.log_step(
                    agent_name=f"ActivitiesAgent({plan_type})",
                    input_summary=f"destinations={request.destinations}, type={plan_type}",
                    output_summary=f"days={len(result.itinerary)}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return result
            except Exception as exc:
                logger.error("ActivitiesAgent(%s) failed: %s", plan_type, exc)
                trace.log_step(
                    agent_name=f"ActivitiesAgent({plan_type})",
                    input_summary=f"destinations={request.destinations}, type={plan_type}",
                    output_summary=f"ERROR: {exc}",
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )
                return _fallback_activity_results()

        results = await asyncio.gather(
            _run_flight(),
            _run_hotel(),
            _run_transport(),
            _run_activities("cost_optimized"),
            _run_activities("experience_optimized"),
        )

        return results[0], results[1], results[2], results[3], results[4]


# ── Fallback data factories ──────────────────────────────────────────

def _fallback_flight_results() -> FlightResults:
    """Return minimal FlightResults when the FlightAgent fails."""
    from datetime import timedelta
    from travel_planner.models.agent_models import FlightOption, RouteSegment

    now = datetime.now(timezone.utc)
    stub = FlightOption(
        airline="Fallback Airlines",
        departure_time=now,
        arrival_time=now + timedelta(hours=3),
        price=0.0,
        stops=0,
        duration_minutes=180,
        data_source="fallback",
    )
    segment = RouteSegment(
        origin="HOME",
        destination="UNKNOWN",
        departure_date=now.date(),
    )
    return FlightResults(
        routes=[segment],
        cheapest_options=[stub, stub, stub],
        best_rated_options=[stub, stub, stub],
        data_source="fallback",
    )


def _fallback_hotel_results(destinations: list[str]) -> HotelResults:
    """Return minimal HotelResults when the HotelAgent fails."""
    from travel_planner.models.agent_models import HotelOption

    stub = HotelOption(
        name="Fallback Hotel",
        star_rating=3,
        price_per_night=0.0,
        total_cost=0.0,
        location="Unknown",
        data_source="fallback",
    )
    return HotelResults(
        destinations=destinations or ["Unknown"],
        cost_options=[stub, stub],
        experience_options=[stub, stub],
        data_source="fallback",
    )


def _fallback_transport_results(destinations: list[str]) -> TransportResults:
    """Return minimal TransportResults when the TransportAgent fails."""
    from travel_planner.models.agent_models import TransportOption

    options = []
    for city in (destinations or ["Unknown"]):
        options.append(
            TransportOption(
                city=city,
                mode="public_transport",
                estimated_daily_cost=0.0,
                total_cost=0.0,
                convenience_rating=2,
                airport_transfer_cost=0.0,
            )
        )
    return TransportResults(
        destinations=destinations or ["Unknown"],
        options=options,
        recommended_mode="public_transport",
        total_transport_cost=0.0,
        data_source="fallback",
    )


def _fallback_activity_results() -> ActivityResults:
    """Return minimal ActivityResults when the ActivitiesAgent fails."""
    from travel_planner.models.agent_models import ActivityEntry, DaySchedule
    from datetime import date as date_type

    stub_activity = ActivityEntry(
        name="Free exploration",
        estimated_cost=0.0,
        duration_hours=2.0,
        travel_time_minutes=0,
        data_source="fallback",
    )
    day = DaySchedule(
        day=1,
        city="Unknown",
        date=date_type.today(),
        morning=stub_activity,
        afternoon=stub_activity,
        evening=stub_activity,
        food_cost=0.0,
    )
    return ActivityResults(
        itinerary=[day],
        total_activity_cost=0.0,
        total_food_cost=0.0,
        data_source="fallback",
    )
