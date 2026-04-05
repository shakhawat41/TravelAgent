"""Unit tests for the observability service."""

import json
import logging
from datetime import timezone
from unittest.mock import patch

import pytest

from travel_planner.models.plan_models import AgentTraceEntry
from travel_planner.services.observability import (
    TraceLogger,
    _json_logger,
    create_trace_logger,
    log_agent_step,
    log_api_call,
    log_cost_deviation,
)


class TestLogAgentStep:
    """Tests for log_agent_step."""

    def test_returns_agent_trace_entry(self):
        entry = log_agent_step("BudgetAgent", "input", "output", 1.5)
        assert isinstance(entry, AgentTraceEntry)
        assert entry.agent_name == "BudgetAgent"
        assert entry.input_summary == "input"
        assert entry.output_summary == "output"
        assert entry.elapsed_seconds == 1.5

    def test_timestamp_is_utc(self):
        entry = log_agent_step("FlightAgent", "in", "out", 0.1)
        assert entry.timestamp.tzinfo == timezone.utc

    def test_emits_structured_json_log(self):
        with patch.object(_json_logger, "handle") as mock_handle:
            log_agent_step("HotelAgent", "search hotels", "3 results", 2.0)
            assert mock_handle.called
            record = mock_handle.call_args[0][0]
            assert "HotelAgent" in record.getMessage()
            assert hasattr(record, "extra_data")
            assert record.extra_data["agent_name"] == "HotelAgent"


class TestLogApiCall:
    """Tests for log_api_call."""

    def test_logs_api_call(self):
        with patch.object(_json_logger, "handle") as mock_handle:
            log_api_call(
                provider="amadeus",
                endpoint="/v2/shopping/flights",
                params={"origin": "YYZ", "destination": "DXB"},
                status_code=200,
                elapsed_ms=342.5,
            )
            assert mock_handle.called
            record = mock_handle.call_args[0][0]
            assert record.extra_data["provider"] == "amadeus"
            assert record.extra_data["status_code"] == 200
            assert record.extra_data["elapsed_ms"] == 342.5

    def test_does_not_raise_on_empty_params(self):
        log_api_call("test", "/health", {}, 200, 10.0)


class TestLogCostDeviation:
    """Tests for log_cost_deviation."""

    def test_small_deviation_logs_at_info(self):
        """4% deviation should log at INFO level."""
        with patch.object(_json_logger, "handle") as mock_handle:
            log_cost_deviation("flights", 500.0, 520.0)
            assert mock_handle.called
            record = mock_handle.call_args[0][0]
            assert record.levelno == logging.INFO

    def test_large_deviation_logs_at_warning(self):
        """33% deviation should log at WARNING level."""
        with patch.object(_json_logger, "handle") as mock_handle:
            log_cost_deviation("accommodation", 300.0, 400.0)
            assert mock_handle.called
            record = mock_handle.call_args[0][0]
            assert record.levelno == logging.WARNING

    def test_zero_estimated_does_not_raise(self):
        # Should not divide by zero
        log_cost_deviation("misc", 0.0, 50.0)


class TestTraceLogger:
    """Tests for TraceLogger and create_trace_logger."""

    def test_create_trace_logger(self):
        tl = create_trace_logger("req-123")
        assert isinstance(tl, TraceLogger)
        assert tl.request_id == "req-123"
        assert tl.entries == []

    def test_log_step_appends_entry(self):
        tl = create_trace_logger("req-456")
        entry = tl.log_step("BudgetAgent", "in", "out", 0.5)
        assert isinstance(entry, AgentTraceEntry)
        assert len(tl.entries) == 1
        assert tl.entries[0] is entry

    def test_get_entries_returns_copy(self):
        tl = create_trace_logger("req-789")
        tl.log_step("A", "i", "o", 0.1)
        tl.log_step("B", "i", "o", 0.2)
        entries = tl.get_entries()
        assert len(entries) == 2
        # Mutating the returned list should not affect internal state
        entries.clear()
        assert len(tl.entries) == 2

    def test_multiple_steps_preserve_order(self):
        tl = create_trace_logger("req-order")
        tl.log_step("First", "i", "o", 0.1)
        tl.log_step("Second", "i", "o", 0.2)
        tl.log_step("Third", "i", "o", 0.3)
        names = [e.agent_name for e in tl.get_entries()]
        assert names == ["First", "Second", "Third"]


class TestJSONFormatter:
    """Verify the JSON formatter produces valid JSON."""

    def test_formatter_produces_valid_json(self, capfd):
        # Use the internal logger directly to capture formatted output
        from travel_planner.services.observability import _json_logger

        _json_logger.setLevel(logging.DEBUG)
        log_agent_step("TestAgent", "test_in", "test_out", 0.01)
        captured = capfd.readouterr()
        # The handler writes to stderr by default (StreamHandler)
        output = captured.err.strip()
        if output:
            # May contain multiple lines; check the last one
            last_line = output.strip().split("\n")[-1]
            parsed = json.loads(last_line)
            assert "timestamp" in parsed
            assert "level" in parsed
            assert "data" in parsed
