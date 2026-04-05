"""FastAPI dependency injection functions.

Retrieves pre-initialized services and agents from ``request.app.state``,
which are set up during the lifespan handler in ``main.py``.
"""

from fastapi import Request

from travel_planner.services.cache_service import CacheService
from travel_planner.services.rag_service import RAGService
from travel_planner.travel_agents.planner_agent import PlannerAgent


def get_cache_service(request: Request) -> CacheService:
    """Return the CacheService stored on app state."""
    return request.app.state.cache_service


def get_rag_service(request: Request) -> RAGService:
    """Return the RAGService stored on app state."""
    return request.app.state.rag_service


def get_planner_agent(request: Request) -> PlannerAgent:
    """Return the PlannerAgent stored on app state."""
    return request.app.state.planner_agent
