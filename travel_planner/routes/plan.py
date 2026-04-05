"""POST /api/plan — generate a dual travel plan."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError

from travel_planner.dependencies import get_planner_agent
from travel_planner.models.plan_models import DualPlanResponse
from travel_planner.models.travel_models import TravelRequest
from travel_planner.travel_agents.planner_agent import PlannerAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["plan"])


@router.post("/plan", response_model=DualPlanResponse)
async def create_plan(
    request: TravelRequest,
    planner: PlannerAgent = Depends(get_planner_agent),
) -> DualPlanResponse:
    """Accept a TravelRequest, generate plans, and return a DualPlanResponse.

    Returns HTTP 200 with status ``success``, ``partial``, or ``budget_infeasible``.
    Returns HTTP 400 for invalid request bodies.
    """
    try:
        result = await planner.generate_plan(request)
        return result
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Plan generation failed: %s", exc)
        raise HTTPException(
            status_code=500, detail="Internal error during plan generation"
        ) from exc
