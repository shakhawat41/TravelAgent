"""Structured observability service for agent tracing, API call logging, and cost tracking."""

import json
import logging
from datetime import datetime, timezone

from travel_planner.models.plan_models import AgentTraceEntry

logger = logging.getLogger(__name__)


class _JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data"):
            payload["data"] = record.extra_data
        return json.dumps(payload, default=str)


def _get_json_logger(name: str = "travel_planner.observability") -> logging.Logger:
    """Return a logger configured with the JSON formatter (idempotent)."""
    obs_logger = logging.getLogger(name)
    if not obs_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JSONFormatter())
        obs_logger.addHandler(handler)
        obs_logger.propagate = False
    return obs_logger


_json_logger = _get_json_logger()


def _log_json(level: int, message: str, data: dict) -> None:
    """Emit a structured JSON log entry."""
    record = _json_logger.makeRecord(
        name=_json_logger.name,
        level=level,
        fn="",
        lno=0,
        msg=message,
        args=(),
        exc_info=None,
    )
    record.extra_data = data  # type: ignore[attr-defined]
    _json_logger.handle(record)


def log_agent_step(
    agent_name: str,
    input_summary: str,
    output_summary: str,
    elapsed_seconds: float,
) -> AgentTraceEntry:
    """Log an agent execution step and return the corresponding trace entry.

    Satisfies Requirement 12.1 (structured agent logging) and
    Requirement 12.4 (trace for plan reconstruction).
    """
    entry = AgentTraceEntry(
        agent_name=agent_name,
        input_summary=input_summary,
        output_summary=output_summary,
        elapsed_seconds=elapsed_seconds,
    )
    _log_json(
        logging.INFO,
        f"agent_step:{agent_name}",
        {
            "agent_name": agent_name,
            "input_summary": input_summary,
            "output_summary": output_summary,
            "elapsed_seconds": elapsed_seconds,
            "timestamp": entry.timestamp.isoformat(),
        },
    )
    return entry


def log_api_call(
    provider: str,
    endpoint: str,
    params: dict,
    status_code: int,
    elapsed_ms: float,
) -> None:
    """Log an external API call with timing and status.

    Satisfies Requirement 12.2.
    """
    _log_json(
        logging.INFO,
        f"api_call:{provider}",
        {
            "provider": provider,
            "endpoint": endpoint,
            "params": params,
            "status_code": status_code,
            "elapsed_ms": elapsed_ms,
        },
    )


def log_cost_deviation(
    category: str,
    estimated: float,
    actual: float,
) -> None:
    """Log the deviation between an estimated and actual cost.

    Satisfies Requirement 12.3.
    """
    deviation = actual - estimated
    pct = (deviation / estimated * 100) if estimated else 0.0
    level = logging.WARNING if abs(pct) > 10 else logging.INFO
    _log_json(
        level,
        f"cost_deviation:{category}",
        {
            "category": category,
            "estimated": estimated,
            "actual": actual,
            "deviation": deviation,
            "deviation_pct": round(pct, 2),
        },
    )


class TraceLogger:
    """Collects :class:`AgentTraceEntry` items for a single planning request.

    Satisfies Requirement 12.4 — enables full reconstruction of agent
    decisions for a given ``request_id``.
    """

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.entries: list[AgentTraceEntry] = []

    def log_step(
        self,
        agent_name: str,
        input_summary: str,
        output_summary: str,
        elapsed_seconds: float,
    ) -> AgentTraceEntry:
        """Record and return a trace entry, also emitting a structured log."""
        entry = log_agent_step(agent_name, input_summary, output_summary, elapsed_seconds)
        self.entries.append(entry)
        return entry

    def get_entries(self) -> list[AgentTraceEntry]:
        """Return all collected trace entries."""
        return list(self.entries)


def create_trace_logger(request_id: str) -> TraceLogger:
    """Create a :class:`TraceLogger` scoped to *request_id*."""
    return TraceLogger(request_id)
