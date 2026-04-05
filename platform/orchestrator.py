"""Orchestrator: Coordinates agent execution with workflow patterns and retry logic."""

import asyncio
import logging
from typing import Optional

from platform.agent import Agent
from platform.models import (
    ExecutionPattern,
    Task,
    TaskResult,
    WorkflowStep,
)

logger = logging.getLogger(__name__)


class Orchestrator:
    """Coordinates multiple agents, routing tasks and executing workflows.

    Agents are registered with :meth:`register_agent` and looked up by role
    when :meth:`submit_task` is called.  Workflows support sequential,
    parallel, and conditional execution patterns with configurable retry
    and timeout behaviour.
    """

    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}
        # Insertion-ordered list used for priority (first registered = highest).
        self._agent_order: list[str] = []

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def register_agent(self, agent_id: str, agent: Agent) -> None:
        """Register an agent.  Earlier registrations have higher priority."""
        self._agents[agent_id] = agent
        if agent_id not in self._agent_order:
            self._agent_order.append(agent_id)

    # ------------------------------------------------------------------
    # Task submission
    # ------------------------------------------------------------------

    async def submit_task(self, task: Task) -> TaskResult:
        """Route *task* to the agent whose role matches ``task.task_type``."""
        agent = self._find_agent_for_task(task)
        if agent is None:
            return TaskResult(
                task_id=task.task_id,
                status="failed",
                error=f"No agent found for task type '{task.task_type}'",
            )

        try:
            session_id = task.metadata.get("session_id", task.task_id)
            result = await agent.process(task.content, session_id)
            return TaskResult(
                task_id=task.task_id,
                status="success",
                result=result,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task.task_id,
                status="failed",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Workflow execution
    # ------------------------------------------------------------------

    async def execute_workflow(
        self, steps: list[WorkflowStep], context: dict
    ) -> dict:
        """Execute workflow *steps*, threading *context* through each one.

        * **SEQUENTIAL** – steps run one at a time; each step's output is
          merged into *context* before the next step starts.
        * **PARALLEL** – consecutive parallel steps are gathered and run
          concurrently; results are merged via :meth:`resolve_conflicts`.
        * **CONDITIONAL** – the step only runs when its ``condition``
          expression evaluates to a truthy value against the current context.
        """
        ctx = dict(context)
        i = 0
        while i < len(steps):
            step = steps[i]

            if step.pattern == ExecutionPattern.PARALLEL:
                # Collect the contiguous block of parallel steps.
                parallel_block: list[WorkflowStep] = []
                while i < len(steps) and steps[i].pattern == ExecutionPattern.PARALLEL:
                    parallel_block.append(steps[i])
                    i += 1
                results = await self.execute_parallel(parallel_block, ctx)
                merged = await self.resolve_conflicts(results)
                ctx.update(merged)

            elif step.pattern == ExecutionPattern.CONDITIONAL:
                if self._evaluate_condition(step.condition, ctx):
                    step_result = await self._run_step_with_retry(step, ctx)
                    ctx.update(step_result)
                i += 1

            else:  # SEQUENTIAL (default)
                step_result = await self._run_step_with_retry(step, ctx)
                ctx.update(step_result)
                i += 1

        return ctx

    # ------------------------------------------------------------------
    # Parallel execution
    # ------------------------------------------------------------------

    async def execute_parallel(
        self, steps: list[WorkflowStep], context: dict
    ) -> list[dict]:
        """Run *steps* concurrently via :func:`asyncio.gather`."""
        tasks = [self._run_step_with_retry(step, context) for step in steps]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------
    # Conflict resolution
    # ------------------------------------------------------------------

    async def resolve_conflicts(self, results: list[dict]) -> dict:
        """Merge *results* by agent priority (earlier registration wins).

        For each key present in multiple result dicts the value from the
        highest-priority agent is kept.  The ``_agent_id`` key in each
        result dict is used to determine priority.
        """
        merged: dict = {}
        # Sort results so highest-priority agent's values are applied last
        # (i.e. they overwrite lower-priority ones).
        def _priority(r: dict) -> int:
            aid = r.get("_agent_id", "")
            try:
                return self._agent_order.index(aid)
            except ValueError:
                return len(self._agent_order)

        # Apply in reverse priority order so highest priority wins.
        for r in sorted(results, key=_priority, reverse=True):
            merged.update(r)
        return merged

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_agent_for_task(self, task: Task) -> Optional[Agent]:
        """Return the first agent whose role matches ``task.task_type``."""
        for agent_id, agent in self._agents.items():
            if agent.config.role == task.task_type:
                return agent
        return None

    @staticmethod
    def _evaluate_condition(condition: Optional[str], context: dict) -> bool:
        """Evaluate a Python expression against *context*.

        Returns ``False`` when *condition* is ``None`` or empty, or when
        evaluation raises an exception.
        """
        if not condition:
            return False
        try:
            return bool(eval(condition, {"__builtins__": {}}, context))  # noqa: S307
        except Exception:
            logger.warning("Condition evaluation failed: %s", condition, exc_info=True)
            return False

    async def _run_step_with_retry(
        self, step: WorkflowStep, context: dict
    ) -> dict:
        """Execute a single workflow step with timeout and retry logic.

        The step is attempted up to ``step.max_retries + 1`` times (initial
        attempt + retries).  Each attempt is bounded by ``step.timeout``
        seconds.  On exhaustion a dict with ``status: "failed"`` is returned.
        """
        agent = self._agents.get(step.agent_id)
        if agent is None:
            return {
                "_agent_id": step.agent_id,
                "status": "failed",
                "error": f"Agent '{step.agent_id}' not registered",
            }

        last_error: Optional[str] = None
        total_attempts = step.max_retries + 1

        for attempt in range(total_attempts):
            try:
                content = context.get("task_content", "")
                session_id = context.get("session_id", "workflow")
                result = await asyncio.wait_for(
                    agent.process(content, session_id),
                    timeout=step.timeout,
                )
                return {"_agent_id": step.agent_id, "status": "success", "result": result}
            except asyncio.TimeoutError:
                last_error = (
                    f"Agent '{step.agent_id}' timed out after {step.timeout}s "
                    f"(attempt {attempt + 1}/{total_attempts})"
                )
                logger.warning(last_error)
            except Exception as exc:
                last_error = (
                    f"Agent '{step.agent_id}' failed: {exc} "
                    f"(attempt {attempt + 1}/{total_attempts})"
                )
                logger.warning(last_error)

        return {
            "_agent_id": step.agent_id,
            "status": "failed",
            "error": last_error,
        }
