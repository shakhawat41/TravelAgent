"""FastAPI application factory with lifespan handler.

Initialises Redis, ChromaDB, and Ollama connections on startup,
creates all agents and services, and stores them on ``app.state``
for dependency injection.
"""

import logging
import os
from contextlib import asynccontextmanager

import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from travel_planner.integrations.mock_provider import (
    MockActivityProvider,
    MockFlightProvider,
    MockHotelProvider,
    MockWeatherProvider,
)
from travel_planner.routes.feedback import router as feedback_router
from travel_planner.routes.health import router as health_router
from travel_planner.routes.plan import router as plan_router
from travel_planner.routes.query import router as query_router
from travel_planner.services.cache_service import CacheService
from travel_planner.services.rag_service import RAGService
from travel_planner.travel_agents.activities_agent import ActivitiesAgent
from travel_planner.travel_agents.budget_agent import BudgetAgent
from travel_planner.travel_agents.composer_agent import ComposerAgent
from travel_planner.travel_agents.flight_agent import FlightAgent
from travel_planner.travel_agents.hotel_agent import HotelAgent
from travel_planner.travel_agents.planner_agent import PlannerAgent
from travel_planner.travel_agents.transport_agent import TransportAgent

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise services on startup and tear down on shutdown."""
    # --- Redis ---
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    cache_service = CacheService(redis_url=redis_url)

    # --- ChromaDB ---
    chroma_host = os.getenv("CHROMA_HOST", "localhost")
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
    try:
        chroma_client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
    except Exception:
        logger.warning("ChromaDB unavailable, using ephemeral client")
        chroma_client = chromadb.Client()

    rag_service = RAGService(chroma_client=chroma_client)

    # --- Providers (mock by default for MVP) ---
    flight_provider = MockFlightProvider()
    hotel_provider = MockHotelProvider()
    activity_provider = MockActivityProvider()
    weather_provider = MockWeatherProvider()

    # --- Agents ---
    budget_agent = BudgetAgent(rag_service=rag_service)
    flight_agent = FlightAgent(flight_provider=flight_provider)
    hotel_agent = HotelAgent(hotel_provider=hotel_provider)
    transport_agent = TransportAgent(rag_service=rag_service)
    activities_agent = ActivitiesAgent(
        activity_provider=activity_provider,
        rag_service=rag_service,
        weather_provider=weather_provider,
    )
    composer_agent = ComposerAgent(budget_agent=budget_agent)
    planner_agent = PlannerAgent(
        budget_agent=budget_agent,
        flight_agent=flight_agent,
        hotel_agent=hotel_agent,
        transport_agent=transport_agent,
        activities_agent=activities_agent,
        composer_agent=composer_agent,
    )

    # --- Store on app.state ---
    app.state.cache_service = cache_service
    app.state.rag_service = rag_service
    app.state.planner_agent = planner_agent

    logger.info("Travel planner services initialised")
    yield
    logger.info("Travel planner services shutting down")


def create_app() -> FastAPI:
    """Build and return the configured FastAPI application."""
    app = FastAPI(
        title="AI Travel Planner",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS
    allowed_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(plan_router)
    app.include_router(query_router)
    app.include_router(health_router)
    app.include_router(feedback_router)

    return app
