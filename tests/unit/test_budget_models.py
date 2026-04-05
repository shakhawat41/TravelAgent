"""Unit tests for budget data models."""

import pytest
from pydantic import ValidationError

from travel_planner.models.budget_models import (
    BudgetAllocation,
    BudgetInfeasibilityReport,
    BudgetRequest,
    MinimumCostBreakdown,
)


# --- MinimumCostBreakdown tests ---

class TestMinimumCostBreakdown:
    def test_valid(self):
        breakdown = MinimumCostBreakdown(flights=200, accommodation=300, transport=50, food=100)
        assert breakdown.flights == 200
        assert breakdown.accommodation == 300
        assert breakdown.transport == 50
        assert breakdown.food == 100

    def test_zero_values_allowed(self):
        breakdown = MinimumCostBreakdown(flights=0, accommodation=0, transport=0, food=0)
        assert breakdown.flights == 0

    def test_negative_flights_rejected(self):
        with pytest.raises(ValidationError):
            MinimumCostBreakdown(flights=-1, accommodation=0, transport=0, food=0)

    def test_negative_accommodation_rejected(self):
        with pytest.raises(ValidationError):
            MinimumCostBreakdown(flights=0, accommodation=-1, transport=0, food=0)


# --- BudgetInfeasibilityReport tests ---

class TestBudgetInfeasibilityReport:
    def _breakdown(self):
        return MinimumCostBreakdown(flights=200, accommodation=300, transport=50, food=100)

    def test_valid(self):
        report = BudgetInfeasibilityReport(
            minimum_viable_cost=650,
            minimum_breakdown=self._breakdown(),
            suggestions=["Increase budget to $650"],
        )
        assert report.minimum_viable_cost == 650
        assert report.currency == "USD"
        assert report.alternative_plan is None

    def test_zero_minimum_viable_cost_rejected(self):
        with pytest.raises(ValidationError):
            BudgetInfeasibilityReport(
                minimum_viable_cost=0,
                minimum_breakdown=self._breakdown(),
                suggestions=["Increase budget"],
            )

    def test_empty_suggestions_rejected(self):
        with pytest.raises(ValidationError):
            BudgetInfeasibilityReport(
                minimum_viable_cost=650,
                minimum_breakdown=self._breakdown(),
                suggestions=[],
            )

    def test_alternative_plan_as_dict(self):
        report = BudgetInfeasibilityReport(
            minimum_viable_cost=650,
            minimum_breakdown=self._breakdown(),
            suggestions=["Increase budget"],
            alternative_plan={"plan_type": "cost_optimized", "total_cost": 500},
        )
        assert report.alternative_plan == {"plan_type": "cost_optimized", "total_cost": 500}


# --- BudgetAllocation tests ---

def _feasible_allocation(**overrides) -> dict:
    """Helper to build a valid feasible BudgetAllocation dict."""
    base = dict(
        total_budget=1000.0,
        flights=300.0,
        accommodation=250.0,
        transport=100.0,
        activities=100.0,
        food=150.0,
        miscellaneous=100.0,  # 10% > 5% minimum
    )
    base.update(overrides)
    return base


class TestBudgetAllocation:
    def test_valid_feasible(self):
        alloc = BudgetAllocation(**_feasible_allocation())
        assert alloc.total_budget == 1000.0
        assert alloc.feasible is True
        assert alloc.currency == "USD"

    def test_validate_sum_passes_when_equal(self):
        alloc = BudgetAllocation(**_feasible_allocation())
        total = alloc.flights + alloc.accommodation + alloc.transport + alloc.activities + alloc.food + alloc.miscellaneous
        assert abs(total - alloc.total_budget) <= 0.01

    def test_validate_sum_fails_when_mismatch(self):
        with pytest.raises(ValidationError, match="Category sum"):
            BudgetAllocation(**_feasible_allocation(flights=500.0))  # sum = 1200 != 1000

    def test_validate_misc_buffer_passes_at_5_percent(self):
        # miscellaneous = 50.0 is exactly 5% of 1000
        alloc = BudgetAllocation(**_feasible_allocation(
            flights=300.0,
            accommodation=250.0,
            transport=100.0,
            activities=150.0,
            food=150.0,
            miscellaneous=50.0,
        ))
        assert alloc.miscellaneous == 50.0

    def test_validate_misc_buffer_fails_below_5_percent(self):
        with pytest.raises(ValidationError, match="Miscellaneous buffer must be >= 5%"):
            BudgetAllocation(**_feasible_allocation(
                flights=300.0,
                accommodation=250.0,
                transport=100.0,
                activities=150.0,
                food=160.0,
                miscellaneous=40.0,  # 4% < 5%
            ))

    def test_infeasible_requires_report(self):
        with pytest.raises(ValidationError, match="infeasibility_report is required"):
            BudgetAllocation(total_budget=500.0, feasible=False)

    def test_infeasible_with_report(self):
        report = BudgetInfeasibilityReport(
            minimum_viable_cost=800,
            minimum_breakdown=MinimumCostBreakdown(flights=300, accommodation=250, transport=100, food=150),
            suggestions=["Increase budget to $800"],
        )
        alloc = BudgetAllocation(
            total_budget=500.0,
            feasible=False,
            infeasibility_report=report,
        )
        assert alloc.feasible is False
        assert alloc.infeasibility_report is not None
        assert alloc.infeasibility_report.minimum_viable_cost == 800

    def test_infeasible_skips_sum_and_misc_validation(self):
        """When feasible=False, sum and misc validators should not raise."""
        report = BudgetInfeasibilityReport(
            minimum_viable_cost=800,
            minimum_breakdown=MinimumCostBreakdown(flights=300, accommodation=250, transport=100, food=150),
            suggestions=["Increase budget"],
        )
        alloc = BudgetAllocation(
            total_budget=500.0,
            feasible=False,
            flights=0,
            accommodation=0,
            transport=0,
            activities=0,
            food=0,
            miscellaneous=0,
            infeasibility_report=report,
        )
        assert alloc.feasible is False

    def test_zero_budget_rejected(self):
        with pytest.raises(ValidationError):
            BudgetAllocation(total_budget=0)

    def test_negative_budget_rejected(self):
        with pytest.raises(ValidationError):
            BudgetAllocation(total_budget=-100)

    def test_default_rationale(self):
        alloc = BudgetAllocation(**_feasible_allocation())
        assert alloc.rationale == ""


# --- BudgetRequest tests ---

class TestBudgetRequest:
    def test_valid(self):
        req = BudgetRequest(
            total_budget=5000.0,
            destinations=["Toronto", "Dubai"],
            num_travelers=3,
            trip_duration_days=7,
        )
        assert req.total_budget == 5000.0
        assert req.currency == "USD"
        assert req.destinations == ["Toronto", "Dubai"]
        assert req.num_travelers == 3
        assert req.trip_duration_days == 7
        assert req.preferences is None
        assert req.cost_of_living_context is None

    def test_with_preferences(self):
        req = BudgetRequest(
            total_budget=3000.0,
            destinations=["Dhaka"],
            num_travelers=1,
            trip_duration_days=5,
            preferences="optimize_cost",
            cost_of_living_context="Dhaka is a low-cost city",
        )
        assert req.preferences == "optimize_cost"
        assert req.cost_of_living_context == "Dhaka is a low-cost city"

    def test_zero_budget_rejected(self):
        with pytest.raises(ValidationError):
            BudgetRequest(total_budget=0, destinations=["Toronto"], num_travelers=1, trip_duration_days=1)

    def test_zero_travelers_rejected(self):
        with pytest.raises(ValidationError):
            BudgetRequest(total_budget=1000, destinations=["Toronto"], num_travelers=0, trip_duration_days=1)

    def test_zero_duration_rejected(self):
        with pytest.raises(ValidationError):
            BudgetRequest(total_budget=1000, destinations=["Toronto"], num_travelers=1, trip_duration_days=0)
