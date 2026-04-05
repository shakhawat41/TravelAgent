"""Unit tests for TransportAgent — transport evaluation with mocked RAG service."""

from datetime import date
from typing import Optional
from unittest.mock import MagicMock

import pytest

from travel_planner.models.agent_models import TransportResults
from travel_planner.models.budget_models import BudgetAllocation
from travel_planner.models.travel_models import (
    TravelersInfo,
    TravelRequest,
    TransportPreference,
)
from travel_planner.travel_agents.transport_agent import (
    TransportAgent,
    _compute_options_for_city,
    _DEFAULT_COSTS,
    _parse_rag_cost_data,
    _select_recommended_mode,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _make_request(
    destinations: list[str] | None = None,
    budget: float = 5000.0,
    adults: int = 2,
    children: int = 0,
    start_date: date | None = None,
    end_date: date | None = None,
    transport_preference: Optional[TransportPreference] = None,
) -> TravelRequest:
    return TravelRequest(
        budget=budget,
        destinations=destinations or ["Paris"],
        travelers=TravelersInfo(adults=adults, children=children),
        start_date=start_date or date(2025, 8, 1),
        end_date=end_date or date(2025, 8, 8),
        transport_preference=transport_preference,
    )


def _make_allocation(budget: float = 5000.0, transport: float = 400.0) -> BudgetAllocation:
    remaining = budget - transport
    misc = budget * 0.05
    remaining_after_misc = remaining - misc
    return BudgetAllocation(
        total_budget=budget,
        feasible=True,
        flights=round(remaining_after_misc * 0.4, 2),
        accommodation=round(remaining_after_misc * 0.3, 2),
        transport=transport,
        activities=round(remaining_after_misc * 0.15, 2),
        food=round(remaining_after_misc * 0.15, 2),
        miscellaneous=round(
            budget
            - transport
            - round(remaining_after_misc * 0.4, 2)
            - round(remaining_after_misc * 0.3, 2)
            - round(remaining_after_misc * 0.15, 2)
            - round(remaining_after_misc * 0.15, 2),
            2,
        ),
    )


def _make_mock_rag(return_chunks: list[dict] | None = None) -> MagicMock:
    """Create a mock RAG service that returns configurable chunks."""
    rag = MagicMock()
    rag.retrieve_context.return_value = return_chunks if return_chunks is not None else []
    return rag


def _make_rag_chunks_with_costs(
    taxi: float = 35.0,
    rental: float = 45.0,
    public: float = 6.0,
    airport_taxi: float = 25.0,
    airport_public: float = 12.0,
) -> list[dict]:
    """Build RAG chunks with transport cost metadata."""
    return [
        {
            "id": "chunk_1",
            "content": "Transport cost data",
            "metadata": {
                "taxi_per_day": taxi,
                "rental_car_per_day": rental,
                "public_transport_per_day": public,
                "airport_transfer_taxi": airport_taxi,
                "airport_transfer_public": airport_public,
            },
            "distance": 0.1,
        }
    ]


# ── _parse_rag_cost_data tests ──────────────────────────────────────


class TestParseRagCostData:
    def test_extracts_costs_from_metadata(self):
        chunks = _make_rag_chunks_with_costs(taxi=50.0, rental=60.0)
        result = _parse_rag_cost_data(chunks)
        assert result["taxi_per_day"] == 50.0
        assert result["rental_car_per_day"] == 60.0

    def test_falls_back_to_defaults_for_missing_keys(self):
        chunks = [{"id": "c1", "content": "text", "metadata": {"taxi_per_day": 99.0}, "distance": 0.1}]
        result = _parse_rag_cost_data(chunks)
        assert result["taxi_per_day"] == 99.0
        assert result["rental_car_per_day"] == _DEFAULT_COSTS["rental_car_per_day"]

    def test_empty_chunks_returns_defaults(self):
        result = _parse_rag_cost_data([])
        assert result == _DEFAULT_COSTS


# ── _compute_options_for_city tests ─────────────────────────────────


class TestComputeOptionsForCity:
    def test_returns_three_modes(self):
        options = _compute_options_for_city("Paris", days=5, num_travelers=2, cost_data=dict(_DEFAULT_COSTS))
        modes = {o.mode for o in options}
        assert modes == {"taxi", "rental_car", "public_transport"}

    def test_taxi_cost_is_per_trip_not_per_person(self):
        """Taxi cost should be the same regardless of number of travelers."""
        opts_1 = _compute_options_for_city("Paris", days=3, num_travelers=1, cost_data=dict(_DEFAULT_COSTS))
        opts_4 = _compute_options_for_city("Paris", days=3, num_travelers=4, cost_data=dict(_DEFAULT_COSTS))
        taxi_1 = next(o for o in opts_1 if o.mode == "taxi")
        taxi_4 = next(o for o in opts_4 if o.mode == "taxi")
        assert taxi_1.total_cost == taxi_4.total_cost

    def test_public_transport_scales_with_travelers(self):
        """Public transport cost should scale with number of travelers."""
        opts_1 = _compute_options_for_city("Paris", days=3, num_travelers=1, cost_data=dict(_DEFAULT_COSTS))
        opts_3 = _compute_options_for_city("Paris", days=3, num_travelers=3, cost_data=dict(_DEFAULT_COSTS))
        pub_1 = next(o for o in opts_1 if o.mode == "public_transport")
        pub_3 = next(o for o in opts_3 if o.mode == "public_transport")
        assert pub_3.total_cost == pub_1.total_cost * 3

    def test_rental_car_cost_is_per_vehicle(self):
        """Rental car cost should be the same regardless of travelers."""
        opts_1 = _compute_options_for_city("Paris", days=3, num_travelers=1, cost_data=dict(_DEFAULT_COSTS))
        opts_4 = _compute_options_for_city("Paris", days=3, num_travelers=4, cost_data=dict(_DEFAULT_COSTS))
        car_1 = next(o for o in opts_1 if o.mode == "rental_car")
        car_4 = next(o for o in opts_4 if o.mode == "rental_car")
        assert car_1.total_cost == car_4.total_cost

    def test_includes_airport_transfer(self):
        options = _compute_options_for_city("Paris", days=3, num_travelers=2, cost_data=dict(_DEFAULT_COSTS))
        taxi = next(o for o in options if o.mode == "taxi")
        assert taxi.airport_transfer_cost == _DEFAULT_COSTS["airport_transfer_taxi"]

    def test_convenience_ratings(self):
        options = _compute_options_for_city("Paris", days=3, num_travelers=2, cost_data=dict(_DEFAULT_COSTS))
        for opt in options:
            if opt.mode == "taxi":
                assert opt.convenience_rating == 4
            elif opt.mode == "rental_car":
                assert opt.convenience_rating == 3
            elif opt.mode == "public_transport":
                assert opt.convenience_rating == 2

    def test_cost_calculation_with_defaults(self):
        """Verify exact cost calculation with default values."""
        # 5 days, 2 travelers, default costs
        options = _compute_options_for_city("Paris", days=5, num_travelers=2, cost_data=dict(_DEFAULT_COSTS))
        taxi = next(o for o in options if o.mode == "taxi")
        rental = next(o for o in options if o.mode == "rental_car")
        public = next(o for o in options if o.mode == "public_transport")

        # Taxi: 40*5 + 30 = 230
        assert taxi.total_cost == 230.0
        # Rental: 50*5 + 30 = 280
        assert rental.total_cost == 280.0
        # Public: 8*2*5 + 15*2 = 110
        assert public.total_cost == 110.0


# ── _select_recommended_mode tests ──────────────────────────────────


class TestSelectRecommendedMode:
    def _make_options(self):
        return _compute_options_for_city("Paris", days=5, num_travelers=2, cost_data=dict(_DEFAULT_COSTS))

    def test_optimize_cost_selects_cheapest(self):
        options = self._make_options()
        mode = _select_recommended_mode(options, "optimize_cost")
        # Public transport is cheapest for 2 travelers
        assert mode == "public_transport"

    def test_optimize_comfort_selects_highest_convenience(self):
        options = self._make_options()
        mode = _select_recommended_mode(options, "optimize_comfort")
        assert mode == "taxi"

    def test_balanced_returns_valid_mode(self):
        options = self._make_options()
        mode = _select_recommended_mode(options, None)
        assert mode in {"taxi", "rental_car", "public_transport"}

    def test_empty_options_returns_public_transport(self):
        mode = _select_recommended_mode([], None)
        assert mode == "public_transport"


# ── TransportAgent.evaluate tests ───────────────────────────────────


class TestTransportAgentEvaluate:
    @pytest.mark.asyncio
    async def test_returns_transport_results(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert isinstance(result, TransportResults)

    @pytest.mark.asyncio
    async def test_returns_3_options_per_destination(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert len(result.options) == 3
        modes = {o.mode for o in result.options}
        assert modes == {"taxi", "rental_car", "public_transport"}

    @pytest.mark.asyncio
    async def test_multi_destination_returns_options_for_each(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris", "Rome"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert len(result.options) == 6  # 3 modes × 2 cities
        assert "Paris" in result.destinations
        assert "Rome" in result.destinations

    @pytest.mark.asyncio
    async def test_uses_rag_data_when_available(self):
        chunks = _make_rag_chunks_with_costs(taxi=60.0)
        rag = _make_mock_rag(return_chunks=chunks)
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Dubai"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        taxi = next(o for o in result.options if o.mode == "taxi")
        assert taxi.estimated_daily_cost == 60.0
        assert result.data_source == "rag"

    @pytest.mark.asyncio
    async def test_falls_back_to_defaults_when_rag_empty(self):
        rag = _make_mock_rag(return_chunks=[])
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        taxi = next(o for o in result.options if o.mode == "taxi")
        assert taxi.estimated_daily_cost == _DEFAULT_COSTS["taxi_per_day"]
        assert result.data_source == "default"

    @pytest.mark.asyncio
    async def test_recommended_mode_with_optimize_cost(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(
            destinations=["Paris"],
            transport_preference=TransportPreference.OPTIMIZE_COST,
        )
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert result.recommended_mode == "public_transport"

    @pytest.mark.asyncio
    async def test_recommended_mode_with_optimize_comfort(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(
            destinations=["Paris"],
            transport_preference=TransportPreference.OPTIMIZE_COMFORT,
        )
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert result.recommended_mode == "taxi"

    @pytest.mark.asyncio
    async def test_total_cost_matches_recommended_mode(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        expected = sum(
            o.total_cost for o in result.options if o.mode == result.recommended_mode
        )
        assert result.total_transport_cost == round(expected, 2)

    @pytest.mark.asyncio
    async def test_rag_called_for_each_destination(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        request = _make_request(destinations=["Paris", "Rome", "Berlin"])
        allocation = _make_allocation()

        await agent.evaluate(request, allocation)

        assert rag.retrieve_context.call_count == 3

    @pytest.mark.asyncio
    async def test_works_without_llm(self):
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag, llm=None)
        request = _make_request(destinations=["Paris"])
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        assert isinstance(result, TransportResults)
        assert result.recommended_mode in {"taxi", "rental_car", "public_transport"}

    @pytest.mark.asyncio
    async def test_travelers_factor_in_public_transport_cost(self):
        """Public transport total should scale with number of travelers."""
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)

        req_1 = _make_request(destinations=["Paris"], adults=1, children=0)
        req_4 = _make_request(destinations=["Paris"], adults=3, children=1)
        allocation = _make_allocation()

        result_1 = await agent.evaluate(req_1, allocation)
        result_4 = await agent.evaluate(req_4, allocation)

        pub_1 = next(o for o in result_1.options if o.mode == "public_transport")
        pub_4 = next(o for o in result_4.options if o.mode == "public_transport")

        assert pub_4.total_cost == pub_1.total_cost * 4

    @pytest.mark.asyncio
    async def test_multi_dest_days_split_correctly(self):
        """Days should be split across destinations, last gets remainder."""
        rag = _make_mock_rag()
        agent = TransportAgent(rag_service=rag)
        # 7 days, 2 destinations → 3 days each, last gets 4
        request = _make_request(
            destinations=["Paris", "Rome"],
            start_date=date(2025, 8, 1),
            end_date=date(2025, 8, 8),
        )
        allocation = _make_allocation()

        result = await agent.evaluate(request, allocation)

        paris_taxi = next(o for o in result.options if o.city == "Paris" and o.mode == "taxi")
        rome_taxi = next(o for o in result.options if o.city == "Rome" and o.mode == "taxi")

        # Paris: 3 days × $40 + $30 = $150
        assert paris_taxi.total_cost == 150.0
        # Rome: 4 days × $40 + $30 = $190
        assert rome_taxi.total_cost == 190.0
