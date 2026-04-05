"""Unit tests for Orchestrator."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from platform.models import (
    AgentConfig,
    ExecutionPattern,
    InferenceParams,
    Task,
    WorkflowStep,
)
from platform.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent(
    agent_id: str = "agent-1",
    role: str = "research",
    response: str = "agent response",
    side_effect=None,
) -> MagicMock:
    """Create a mock Agent with a given role and process() return value."""
    agent = MagicMock()
    agent.config = AgentConfig(
        agent_id=agent_id,
        role=role,
        system_prompt="sys",
        model="llama3",
        inference_params=InferenceParams(),
    )
    if side_effect is not None:
        agent.process = AsyncMock(side_effect=side_effect)
    else:
        agent.process = AsyncMock(return_value=response)
    return agent


def _make_task(
    task_id: str = "t1",
    task_type: str = "research",
    content: str = "do research",
) -> Task:
    return Task(task_id=task_id, task_type=task_type, content=content)


# ---------------------------------------------------------------------------
# submit_task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_task_routes_to_matching_agent():
    orch = Orchestrator()
    agent = _make_agent(role="research", response="found it")
    orch.register_agent("a1", agent)

    result = await orch.submit_task(_make_task(task_type="research"))

    assert result.status == "success"
    assert result.result == "found it"
    agent.process.assert_awaited_once()


@pytest.mark.asyncio
async def test_submit_task_returns_failure_when_no_agent_matches():
    orch = Orchestrator()
    orch.register_agent("a1", _make_agent(role="coding"))

    result = await orch.submit_task(_make_task(task_type="research"))

    assert result.status == "failed"
    assert "No agent found" in result.error


@pytest.mark.asyncio
async def test_submit_task_returns_failure_on_agent_exception():
    orch = Orchestrator()
    agent = _make_agent(role="research", side_effect=RuntimeError("boom"))
    orch.register_agent("a1", agent)

    result = await orch.submit_task(_make_task(task_type="research"))

    assert result.status == "failed"
    assert "boom" in result.error


# ---------------------------------------------------------------------------
# execute_workflow – sequential
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sequential_workflow_passes_context():
    orch = Orchestrator()
    agent = _make_agent(agent_id="a1", response="done")
    orch.register_agent("a1", agent)

    steps = [
        WorkflowStep(agent_id="a1", pattern=ExecutionPattern.SEQUENTIAL),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "hello"})

    assert ctx["status"] == "success"
    assert ctx["result"] == "done"


@pytest.mark.asyncio
async def test_sequential_workflow_chains_steps():
    orch = Orchestrator()
    a1 = _make_agent(agent_id="a1", response="step1-out")
    a2 = _make_agent(agent_id="a2", response="step2-out")
    orch.register_agent("a1", a1)
    orch.register_agent("a2", a2)

    steps = [
        WorkflowStep(agent_id="a1", pattern=ExecutionPattern.SEQUENTIAL),
        WorkflowStep(agent_id="a2", pattern=ExecutionPattern.SEQUENTIAL),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go"})

    # Both agents should have been called
    a1.process.assert_awaited_once()
    a2.process.assert_awaited_once()
    # Last step's result is in context
    assert ctx["result"] == "step2-out"


# ---------------------------------------------------------------------------
# execute_workflow – parallel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parallel_workflow_runs_concurrently():
    orch = Orchestrator()
    a1 = _make_agent(agent_id="a1", response="r1")
    a2 = _make_agent(agent_id="a2", response="r2")
    orch.register_agent("a1", a1)
    orch.register_agent("a2", a2)

    steps = [
        WorkflowStep(agent_id="a1", pattern=ExecutionPattern.PARALLEL),
        WorkflowStep(agent_id="a2", pattern=ExecutionPattern.PARALLEL),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go"})

    a1.process.assert_awaited_once()
    a2.process.assert_awaited_once()
    assert ctx["status"] == "success"


# ---------------------------------------------------------------------------
# execute_workflow – conditional
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_conditional_step_runs_when_condition_true():
    orch = Orchestrator()
    agent = _make_agent(agent_id="a1", response="conditional-out")
    orch.register_agent("a1", agent)

    steps = [
        WorkflowStep(
            agent_id="a1",
            pattern=ExecutionPattern.CONDITIONAL,
            condition="flag == True",
        ),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go", "flag": True})

    agent.process.assert_awaited_once()
    assert ctx["result"] == "conditional-out"


@pytest.mark.asyncio
async def test_conditional_step_skipped_when_condition_false():
    orch = Orchestrator()
    agent = _make_agent(agent_id="a1", response="should-not-run")
    orch.register_agent("a1", agent)

    steps = [
        WorkflowStep(
            agent_id="a1",
            pattern=ExecutionPattern.CONDITIONAL,
            condition="flag == True",
        ),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go", "flag": False})

    agent.process.assert_not_awaited()
    assert "result" not in ctx


# ---------------------------------------------------------------------------
# execute_parallel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_parallel_returns_list_of_results():
    orch = Orchestrator()
    a1 = _make_agent(agent_id="a1", response="r1")
    a2 = _make_agent(agent_id="a2", response="r2")
    orch.register_agent("a1", a1)
    orch.register_agent("a2", a2)

    steps = [
        WorkflowStep(agent_id="a1", pattern=ExecutionPattern.PARALLEL),
        WorkflowStep(agent_id="a2", pattern=ExecutionPattern.PARALLEL),
    ]
    results = await orch.execute_parallel(steps, {"task_content": "go"})

    assert len(results) == 2
    assert all(r["status"] == "success" for r in results)


# ---------------------------------------------------------------------------
# resolve_conflicts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_conflicts_higher_priority_wins():
    orch = Orchestrator()
    # a1 registered first → higher priority
    orch.register_agent("a1", _make_agent(agent_id="a1"))
    orch.register_agent("a2", _make_agent(agent_id="a2"))

    results = [
        {"_agent_id": "a1", "key": "from-a1"},
        {"_agent_id": "a2", "key": "from-a2"},
    ]
    merged = await orch.resolve_conflicts(results)

    assert merged["key"] == "from-a1"


@pytest.mark.asyncio
async def test_resolve_conflicts_merges_non_overlapping_keys():
    orch = Orchestrator()
    orch.register_agent("a1", _make_agent(agent_id="a1"))
    orch.register_agent("a2", _make_agent(agent_id="a2"))

    results = [
        {"_agent_id": "a1", "alpha": 1},
        {"_agent_id": "a2", "beta": 2},
    ]
    merged = await orch.resolve_conflicts(results)

    assert merged["alpha"] == 1
    assert merged["beta"] == 2


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_exhaustion_reports_failure():
    orch = Orchestrator()
    agent = _make_agent(
        agent_id="a1", side_effect=RuntimeError("always fails")
    )
    orch.register_agent("a1", agent)

    steps = [
        WorkflowStep(
            agent_id="a1",
            pattern=ExecutionPattern.SEQUENTIAL,
            max_retries=2,
            timeout=5.0,
        ),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go"})

    # initial + 2 retries = 3 total attempts
    assert agent.process.await_count == 3
    assert ctx["status"] == "failed"


@pytest.mark.asyncio
async def test_timeout_triggers_retry():
    call_count = 0

    async def slow_then_fast(content, session_id):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await asyncio.sleep(10)  # will be cancelled by timeout
        return "ok"

    orch = Orchestrator()
    agent = _make_agent(agent_id="a1", side_effect=slow_then_fast)
    orch.register_agent("a1", agent)

    steps = [
        WorkflowStep(
            agent_id="a1",
            pattern=ExecutionPattern.SEQUENTIAL,
            timeout=0.05,
            max_retries=2,
        ),
    ]
    ctx = await orch.execute_workflow(steps, {"task_content": "go"})

    assert call_count >= 2
    # Second call succeeds (timeout is generous enough for instant return)
    # but the first timed out, so we should have at least retried.


@pytest.mark.asyncio
async def test_unregistered_agent_in_step_returns_failure():
    orch = Orchestrator()

    steps = [
        WorkflowStep(agent_id="ghost", pattern=ExecutionPattern.SEQUENTIAL),
    ]
    ctx = await orch.execute_workflow(steps, {})

    assert ctx["status"] == "failed"
    assert "not registered" in ctx["error"]
