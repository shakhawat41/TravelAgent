"""LangGraph state machine for the AI Travel Planner orchestration."""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, StateGraph

from travel_planner.models.agent_models import ActivityResults, FlightResults, HotelResults, TransportResults
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.plan_models import AgentTraceEntry, DualPlanResponse
from travel_planner.models.travel_models import TravelRequest


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------


class PlannerState(TypedDict):
    """Typed state for the LangGraph orchestration graph."""

    # Input
    travel_request: TravelRequest
    request_id: str

    # Budget phase
    budget_allocation: Optional[BudgetAllocation]

    # Parallel agent results
    flight_results: Optional[FlightResults]
    hotel_results: Optional[HotelResults]
    transport_results: Optional[TransportResults]
    activity_results_cost: Optional[ActivityResults]
    activity_results_experience: Optional[ActivityResults]

    # Composition phase
    dual_plan: Optional[DualPlanResponse]
    needs_rebalance: bool
    rebalance_count: int

    # Budget infeasibility
    budget_infeasible_response: Optional[dict]

    # Metadata
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[AgentTraceEntry], operator.add]


# ---------------------------------------------------------------------------
# Node functions (stubs — real logic added in task 8)
# ---------------------------------------------------------------------------


async def validate_node(state: PlannerState) -> dict:
    """Validate the incoming TravelRequest.

    Stub: passes through without modification.  Real implementation will
    call ``TravelRequest.model_validate`` and populate ``errors`` on failure.
    """
    return {}


async def budget_node(state: PlannerState) -> dict:
    """Run Budget_Agent to allocate budget across categories.

    Stub: returns *None* allocation so downstream conditional edges can still
    be exercised in tests once a real allocation is injected.
    """
    return {"budget_allocation": state.get("budget_allocation")}


async def budget_infeasible_node(state: PlannerState) -> dict:
    """Format the infeasibility report and generate a cheapest-possible 3-day alternative plan.

    Stub: wraps the existing infeasibility report into the response dict.
    """
    allocation = state.get("budget_allocation")
    report_data = None
    if allocation is not None and hasattr(allocation, "infeasibility_report") and allocation.infeasibility_report is not None:
        report_data = allocation.infeasibility_report.model_dump()

    return {
        "budget_infeasible_response": {
            "status": "budget_infeasible",
            "request_id": state.get("request_id", ""),
            "infeasibility_report": report_data,
        },
    }


async def flight_node(state: PlannerState) -> dict:
    """Run Flight_Agent to search for flights.

    Stub: passes through existing flight_results.
    """
    return {"flight_results": state.get("flight_results")}


async def hotel_node(state: PlannerState) -> dict:
    """Run Hotel_Agent to search for hotels.

    Stub: passes through existing hotel_results.
    """
    return {"hotel_results": state.get("hotel_results")}


async def transport_node(state: PlannerState) -> dict:
    """Run Transport_Agent to evaluate transport options.

    Stub: passes through existing transport_results.
    """
    return {"transport_results": state.get("transport_results")}


async def activities_node(state: PlannerState) -> dict:
    """Run Activities_Agent for both plan types.

    Stub: passes through existing activity results.
    """
    return {
        "activity_results_cost": state.get("activity_results_cost"),
        "activity_results_experience": state.get("activity_results_experience"),
    }


async def compose_node(state: PlannerState) -> dict:
    """Run Composer_Agent to merge all results into two plans.

    Stub: passes through existing dual_plan and sets needs_rebalance=False.
    """
    return {
        "dual_plan": state.get("dual_plan"),
        "needs_rebalance": False,
    }


async def rebalance_node(state: PlannerState) -> dict:
    """Re-run Budget_Agent with overrun data, then re-compose.

    Stub: increments rebalance_count and passes through allocation.
    """
    return {
        "budget_allocation": state.get("budget_allocation"),
        "rebalance_count": state.get("rebalance_count", 0) + 1,
    }


# ---------------------------------------------------------------------------
# Conditional edge functions
# ---------------------------------------------------------------------------


def has_validation_errors(state: PlannerState) -> str:
    """Conditional edge: check for validation errors."""
    if state.get("errors"):
        return "error"
    return "budget"


def is_budget_feasible(state: PlannerState) -> str:
    """Conditional edge: check if budget is feasible after Budget_Agent."""
    allocation = state.get("budget_allocation")
    if allocation is not None and not allocation.feasible:
        return "infeasible"
    return "feasible"


def should_rebalance(state: PlannerState) -> str:
    """Conditional edge: rebalance if overrun > 10% and rebalance_count < 3."""
    if state.get("needs_rebalance") and state.get("rebalance_count", 0) < 3:
        return "rebalance"
    return "finish"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

graph = StateGraph(PlannerState)

# Add nodes
graph.add_node("validate", validate_node)
graph.add_node("budget", budget_node)
graph.add_node("budget_infeasible", budget_infeasible_node)
graph.add_node("flights", flight_node)
graph.add_node("hotels", hotel_node)
graph.add_node("transport", transport_node)
graph.add_node("activities", activities_node)
graph.add_node("compose", compose_node)
graph.add_node("rebalance", rebalance_node)

# Entry point
graph.set_entry_point("validate")

# Conditional edge after validation
graph.add_conditional_edges("validate", has_validation_errors, {
    "error": END,
    "budget": "budget",
})

# Conditional edge after budget: check feasibility
graph.add_conditional_edges("budget", is_budget_feasible, {
    "infeasible": "budget_infeasible",
    "feasible": "flights",  # triggers parallel fan-out
})

# Budget infeasible -> END (early exit, skip all other agents)
graph.add_edge("budget_infeasible", END)

# Budget (feasible) -> parallel agents
graph.add_edge("budget", "hotels")
graph.add_edge("budget", "transport")
graph.add_edge("budget", "activities")

# Parallel agents -> compose (all must complete)
graph.add_edge("flights", "compose")
graph.add_edge("hotels", "compose")
graph.add_edge("transport", "compose")
graph.add_edge("activities", "compose")

# Conditional edge after composition
graph.add_conditional_edges("compose", should_rebalance, {
    "rebalance": "rebalance",
    "finish": END,
})

# Rebalance -> compose (retry loop)
graph.add_edge("rebalance", "compose")

# Compile
planner_graph = graph.compile()
