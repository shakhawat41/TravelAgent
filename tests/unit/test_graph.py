"""Unit tests for the LangGraph state machine (graph structure and conditional edges)."""

from __future__ import annotations

import pytest
from langgraph.graph import END

from travel_planner.models.budget_models import (
    BudgetAllocation,
    BudgetInfeasibilityReport,
    MinimumCostBreakdown,
)
from travel_planner.travel_agents.graph import (
    PlannerState,
    graph,
    has_validation_errors,
    is_budget_feasible,
    planner_graph,
    should_rebalance,
)


# ---------------------------------------------------------------------------
# Graph structure tests
# ---------------------------------------------------------------------------

EXPECTED_NODES = {
    "validate",
    "budget",
    "budget_infeasible",
    "flights",
    "hotels",
    "transport",
    "activities",
    "compose",
    "rebalance",
}


class TestGraphStructure:
    """Verify that the compiled graph has the expected nodes and edges."""

    def test_all_nodes_present(self) -> None:
        node_names = set(graph.nodes.keys())
        assert EXPECTED_NODES.issubset(node_names), (
            f"Missing nodes: {EXPECTED_NODES - node_names}"
        )

    def test_entry_point_is_validate(self) -> None:
        # The compiled graph should start at "validate"
        # LangGraph stores the entry point as __start__ -> first node edge
        compiled_nodes = set(planner_graph.get_graph().nodes)
        assert "validate" in compiled_nodes

    def test_budget_infeasible_leads_to_end(self) -> None:
        edges = planner_graph.get_graph().edges
        # budget_infeasible should have an edge to __end__
        targets = [e.target for e in edges if e.source == "budget_infeasible"]
        assert "__end__" in targets

    def test_parallel_agents_converge_on_compose(self) -> None:
        edges = planner_graph.get_graph().edges
        for agent in ("flights", "hotels", "transport", "activities"):
            targets = [e.target for e in edges if e.source == agent]
            assert "compose" in targets, f"{agent} should lead to compose"

    def test_rebalance_leads_to_compose(self) -> None:
        edges = planner_graph.get_graph().edges
        targets = [e.target for e in edges if e.source == "rebalance"]
        assert "compose" in targets

    def test_planner_graph_is_compiled(self) -> None:
        assert planner_graph is not None


# ---------------------------------------------------------------------------
# Conditional edge function tests
# ---------------------------------------------------------------------------


class TestHasValidationErrors:
    def test_returns_error_when_errors_present(self) -> None:
        state: PlannerState = {"errors": ["some error"]}  # type: ignore[typeddict-item]
        assert has_validation_errors(state) == "error"

    def test_returns_budget_when_no_errors(self) -> None:
        state: PlannerState = {"errors": []}  # type: ignore[typeddict-item]
        assert has_validation_errors(state) == "budget"

    def test_returns_budget_when_errors_key_missing(self) -> None:
        state: PlannerState = {}  # type: ignore[typeddict-item]
        assert has_validation_errors(state) == "budget"


class TestIsBudgetFeasible:
    def _make_feasible_allocation(self) -> BudgetAllocation:
        return BudgetAllocation(
            total_budget=1000.0,
            feasible=True,
            flights=300.0,
            accommodation=250.0,
            transport=100.0,
            activities=100.0,
            food=150.0,
            miscellaneous=100.0,
        )

    def _make_infeasible_allocation(self) -> BudgetAllocation:
        return BudgetAllocation(
            total_budget=100.0,
            feasible=False,
            infeasibility_report=BudgetInfeasibilityReport(
                minimum_viable_cost=500.0,
                minimum_breakdown=MinimumCostBreakdown(
                    flights=200.0,
                    accommodation=150.0,
                    transport=50.0,
                    food=100.0,
                ),
                suggestions=["Increase budget"],
            ),
        )

    def test_returns_feasible_when_budget_ok(self) -> None:
        state: PlannerState = {"budget_allocation": self._make_feasible_allocation()}  # type: ignore[typeddict-item]
        assert is_budget_feasible(state) == "feasible"

    def test_returns_infeasible_when_budget_too_low(self) -> None:
        state: PlannerState = {"budget_allocation": self._make_infeasible_allocation()}  # type: ignore[typeddict-item]
        assert is_budget_feasible(state) == "infeasible"

    def test_returns_feasible_when_allocation_is_none(self) -> None:
        state: PlannerState = {"budget_allocation": None}  # type: ignore[typeddict-item]
        assert is_budget_feasible(state) == "feasible"


class TestShouldRebalance:
    def test_returns_rebalance_when_needed_and_under_limit(self) -> None:
        state: PlannerState = {"needs_rebalance": True, "rebalance_count": 0}  # type: ignore[typeddict-item]
        assert should_rebalance(state) == "rebalance"

    def test_returns_finish_when_not_needed(self) -> None:
        state: PlannerState = {"needs_rebalance": False, "rebalance_count": 0}  # type: ignore[typeddict-item]
        assert should_rebalance(state) == "finish"

    def test_returns_finish_when_at_limit(self) -> None:
        state: PlannerState = {"needs_rebalance": True, "rebalance_count": 3}  # type: ignore[typeddict-item]
        assert should_rebalance(state) == "finish"

    def test_returns_rebalance_at_count_2(self) -> None:
        state: PlannerState = {"needs_rebalance": True, "rebalance_count": 2}  # type: ignore[typeddict-item]
        assert should_rebalance(state) == "rebalance"
