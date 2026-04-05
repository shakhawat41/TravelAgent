"""GET /api/health — service health check."""

import logging
import os

import httpx
from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["health"])


async def _check_redis(request: Request) -> str:
    """Ping Redis and return status string."""
    try:
        cache = request.app.state.cache_service
        ok = await cache.ping()
        return "ok" if ok else "unavailable"
    except Exception:
        return "unavailable"


async def _check_chromadb() -> str:
    """Check ChromaDB connectivity."""
    try:
        host = os.getenv("CHROMA_HOST", "localhost")
        port = int(os.getenv("CHROMA_PORT", "8000"))
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"http://{host}:{port}/api/v1/heartbeat")
            return "ok" if resp.status_code == 200 else "unavailable"
    except Exception:
        return "unavailable"


async def _check_ollama() -> str:
    """Check Ollama connectivity."""
    try:
        host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{host}/api/tags")
            return "ok" if resp.status_code == 200 else "unavailable"
    except Exception:
        return "unavailable"


async def _check_postgres() -> str:
    """Check PostgreSQL connectivity."""
    try:
        import asyncpg

        dsn = os.getenv(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/travel_planner",
        )
        conn = await asyncpg.connect(dsn, timeout=3.0)
        await conn.execute("SELECT 1")
        await conn.close()
        return "ok"
    except Exception:
        return "unavailable"


@router.get("/health")
async def health_check(request: Request) -> dict:
    """Return service status for Redis, ChromaDB, Ollama, and PostgreSQL."""
    redis_status = await _check_redis(request)
    chroma_status = await _check_chromadb()
    ollama_status = await _check_ollama()
    postgres_status = await _check_postgres()

    services = {
        "redis": redis_status,
        "chromadb": chroma_status,
        "ollama": ollama_status,
        "postgresql": postgres_status,
    }

    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"

    return {"status": overall, "services": services}
