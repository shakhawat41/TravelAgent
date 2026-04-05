"""Unit tests for BudgetAgent — deterministic allocation logic with mocked RAG."""

from datetime import date
from unittest.mock import MagicMock

import pytest

from travel_planner.models.travel_models import (
    FoodPreference,
    TransportPreference,
    TravelersInfo,
    TravelRequest,
)
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.travel_agents.budget_agent import BudgetAgent


# ── Helpers ──────────────────────────────────────────────────────────

def _mock_rag(cost_overrides: dict | None = None) -> MagicMock:
    """Return a RAGService mock that returns cost-of-living chunks.

    *cost_overrides* is a dict of city → metadata overrides.
    """
    rag = MagicMock()
    overrides = cost_overrides or {}

    def _retrieve(query, collection_name, city_filter=None, k=5):
        meta = {
            "col_index": "1.0",
            "cheapest_flight_per_person": "300",
            "cheapest_hotel_per_night": "50",
            "min_transport_per_day": "10",
            "min_food_per_person_per_day": "15",
        }
        if city_filter and city_filter in overrides:
            meta.update(overrides[city_filter])
        return [{"content": "cost data", "metadata": meta}]

    rag.retrieve_context = MagicMock(side_effect=_retrieve)
    return rag


def _mock_rag_empty() -> MagicMock:
    """Return a RAGService mock that returns no data (triggers defaults)."""
    rag = MagicMock()
    rag.retrieve_context = MagicMock(return_value=[])
    return rag


def _request(
    budget: float = 5000.0,
    destinations: list[str] | None = None,
    adults: int = 2,
    children: int = 0,
    days: int = 7,
    transport_preference: TransportPreference | None = None,
    food_preference: FoodPreference | None = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Toronto"],
        travelers=TravelersInfo(adults=adults, children=children),
        start_date=date(2025, 8, 1),
        end_date=date(2025, 8, 1 + days),
        transport_preference=transport_preference,
        food_preference=food_preference,
    )


# ── Feasible allocation tests ────────────────────────────────────────

class TestAllocateBudgetFeasible:
    """Tests for feasible budget allocations."""

    @pytest.mark.asyncio
    async def test_allocation_sums_to_total_budget(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        assert alloc.feasible is True
        total = alloc.flights + alloc.accommodation + alloc.transport + alloc.activities + alloc.food + alloc.miscellaneous
        assert abs(total - alloc.total_budget) <= 0.01

    @pytest.mark.asyncio
    async def test_miscellaneous_buffer_at_least_5_percent(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        assert alloc.miscellaneous >= alloc.total_budget * 0.05 - 0.01

    @pytest.mark.asyncio
    async def test_all_categories_non_negative(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        assert alloc.flights >= 0
        assert alloc.accommodation >= 0
        assert alloc.transport >= 0
        assert alloc.activities >= 0
        assert alloc.food >= 0
        assert alloc.miscellaneous >= 0

    @pytest.mark.asyncio
    async def test_currency_propagated(self):
        req = _request(budget=5000.0)
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(req)

        assert alloc.currency == req.currency

    @pytest.mark.asyncio
    async def test_rationale_generated_without_llm(self):
        agent = BudgetAgent(rag_service=_mock_rag(), llm=None)
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        assert "Deterministic allocation" in alloc.rationale

    @pytest.mark.asyncio
    async def test_rag_empty_uses_defaults(self):
        agent = BudgetAgent(rag_service=_mock_rag_empty())
        alloc = await agent.allocate_budget(_request(budget=10000.0))

        assert alloc.feasible is True
        total = alloc.flights + alloc.accommodation + alloc.transport + alloc.activities + alloc.food + alloc.miscellaneous
        assert abs(total - alloc.total_budget) <= 0.01


# ── Infeasible budget tests ─────────────────────────────────────────

class TestAllocateBudgetInfeasible:
    """Tests for infeasible budget detection."""

    @pytest.mark.asyncio
    async def test_infeasible_returns_false(self):
        """A very low budget should be detected as infeasible."""
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=100.0))

        assert alloc.feasible is False

    @pytest.mark.asyncio
    async def test_infeasible_has_report(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=100.0))

        assert alloc.infeasibility_report is not None
        assert alloc.infeasibility_report.minimum_viable_cost > 100.0

    @pytest.mark.asyncio
    async def test_infeasible_report_has_suggestions(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=100.0))

        assert len(alloc.infeasibility_report.suggestions) >= 1

    @pytest.mark.asyncio
    async def test_infeasible_report_has_breakdown(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=100.0))

        breakdown = alloc.infeasibility_report.minimum_breakdown
        assert breakdown.flights >= 0
        assert breakdown.accommodation >= 0
        assert breakdown.transport >= 0
        assert breakdown.food >= 0


# ── Preference adjustment tests ──────────────────────────────────────

class TestPreferenceAdjustments:
    """Tests that preference settings shift allocations correctly."""

    @pytest.mark.asyncio
    async def test_optimize_cost_reduces_transport(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        base = await agent.allocate_budget(_request(budget=5000.0))
        cost_opt = await agent.allocate_budget(
            _request(budget=5000.0, transport_preference=TransportPreference.OPTIMIZE_COST)
        )

        assert cost_opt.transport < base.transport

    @pytest.mark.asyncio
    async def test_optimize_comfort_increases_transport(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        base = await agent.allocate_budget(_request(budget=5000.0))
        comfort = await agent.allocate_budget(
            _request(budget=5000.0, transport_preference=TransportPreference.OPTIMIZE_COMFORT)
        )

        assert comfort.transport > base.transport

    @pytest.mark.asyncio
    async def test_premium_food_increases_food(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        base = await agent.allocate_budget(_request(budget=5000.0))
        premium = await agent.allocate_budget(
            _request(budget=5000.0, food_preference=FoodPreference.PREMIUM)
        )

        assert premium.food > base.food

    @pytest.mark.asyncio
    async def test_budget_food_decreases_food(self):
        agent = BudgetAgent(rag_service=_mock_rag())
        base = await agent.allocate_budget(_request(budget=5000.0))
        budget_food = await agent.allocate_budget(
            _request(budget=5000.0, food_preference=FoodPreference.BUDGET)
        )

        assert budget_food.food < base.food


# ── Rebalancing tests ────────────────────────────────────────────────

class TestRebalance:
    """Tests for the rebalancing algorithm."""

    @pytest.mark.asyncio
    async def test_no_rebalance_within_tolerance(self):
        """When overrun ≤ 10%, allocation is returned unchanged."""
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        # Actual costs within 10% of budget
        actual = {
            "flights": alloc.flights,
            "accommodation": alloc.accommodation,
            "transport": alloc.transport,
            "activities": alloc.activities,
            "food": alloc.food,
            "miscellaneous": alloc.miscellaneous,
        }
        result = await agent.rebalance(alloc, actual)
        assert result is alloc  # Same object — no rebalancing needed

    @pytest.mark.asyncio
    async def test_rebalance_reduces_flexible_categories_first(self):
        """When overrun > 10%, flexible categories are reduced first."""
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        # Simulate 25% overrun
        actual = {
            "flights": alloc.flights * 1.3,
            "accommodation": alloc.accommodation * 1.3,
            "transport": alloc.transport,
            "activities": alloc.activities,
            "food": alloc.food,
            "miscellaneous": alloc.miscellaneous,
        }
        result = await agent.rebalance(alloc, actual)

        # Flexible categories should be reduced
        assert result.activities <= alloc.activities
        assert result.food <= alloc.food

    @pytest.mark.asyncio
    async def test_rebalance_maintains_misc_buffer(self):
        """After rebalancing, miscellaneous buffer should still be ≥ 5%."""
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        actual = {
            "flights": alloc.flights * 1.5,
            "accommodation": alloc.accommodation * 1.5,
            "transport": alloc.transport * 1.2,
            "activities": alloc.activities,
            "food": alloc.food,
            "miscellaneous": alloc.miscellaneous,
        }
        result = await agent.rebalance(alloc, actual)

        assert result.miscellaneous >= result.total_budget * 0.05 - 0.01

    @pytest.mark.asyncio
    async def test_rebalance_sums_to_total_budget(self):
        """After rebalancing, categories should sum to total_budget."""
        agent = BudgetAgent(rag_service=_mock_rag())
        alloc = await agent.allocate_budget(_request(budget=5000.0))

        actual = {
            "flights": alloc.flights * 1.3,
            "accommodation": alloc.accommodation * 1.2,
            "transport": alloc.transport * 1.1,
            "activities": alloc.activities,
            "food": alloc.food,
            "miscellaneous": alloc.miscellaneous,
        }
        result = await agent.rebalance(alloc, actual)

        total = result.flights + result.accommodation + result.transport + result.activities + result.food + result.miscellaneous
        assert abs(total - result.total_budget) <= 0.01


# ── Cost-of-living tier tests ───────────────────────────────────────

class TestCostOfLivingTiers:
    """Tests that different COL indices produce different proportions."""

    @pytest.mark.asyncio
    async def test_expensive_destination_higher_hotel_ratio(self):
        """Expensive destinations (COL > 1.3) should allocate more to accommodation."""
        expensive_rag = _mock_rag({"Dubai": {"col_index": "1.5"}})
        moderate_rag = _mock_rag({"Toronto": {"col_index": "1.0"}})

        agent_exp = BudgetAgent(rag_service=expensive_rag)
        agent_mod = BudgetAgent(rag_service=moderate_rag)

        alloc_exp = await agent_exp.allocate_budget(
            _request(budget=5000.0, destinations=["Dubai"])
        )
        alloc_mod = await agent_mod.allocate_budget(
            _request(budget=5000.0, destinations=["Toronto"])
        )

        # Expensive destinations allocate a higher proportion to accommodation
        exp_hotel_ratio = alloc_exp.accommodation / alloc_exp.total_budget
        mod_hotel_ratio = alloc_mod.accommodation / alloc_mod.total_budget
        assert exp_hotel_ratio > mod_hotel_ratio

    @pytest.mark.asyncio
    async def test_budget_destination_higher_flight_ratio(self):
        """Budget destinations (COL < 0.8) should allocate more to flights."""
        budget_rag = _mock_rag({"Dhaka": {"col_index": "0.5"}})
        moderate_rag = _mock_rag({"Toronto": {"col_index": "1.0"}})

        agent_budget = BudgetAgent(rag_service=budget_rag)
        agent_mod = BudgetAgent(rag_service=moderate_rag)

        alloc_budget = await agent_budget.allocate_budget(
            _request(budget=5000.0, destinations=["Dhaka"])
        )
        alloc_mod = await agent_mod.allocate_budget(
            _request(budget=5000.0, destinations=["Toronto"])
        )

        budget_flight_ratio = alloc_budget.flights / alloc_budget.total_budget
        mod_flight_ratio = alloc_mod.flights / alloc_mod.total_budget
        assert budget_flight_ratio > mod_flight_ratio
