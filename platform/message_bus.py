"""Message bus for agent-to-agent communication."""

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Callable, Optional

from platform.models import AgentMessage


class MessageBus:
    """Routes messages between agents, supporting async and sync patterns."""

    def __init__(self) -> None:
        self._handlers: dict[str, Callable] = {}
        # Pending futures keyed by correlation_id for request-response
        self._pending: dict[str, asyncio.Future[AgentMessage]] = {}

    async def subscribe(self, agent_id: str, handler: Callable) -> None:
        """Register a message handler for an agent."""
        self._handlers[agent_id] = handler

    async def send(self, message: AgentMessage) -> None:
        """Send an async (fire-and-forget) message to an agent.

        Ensures sender_id and timestamp are present, then dispatches
        to the recipient's handler via ``asyncio.create_task``.
        """
        message = self._ensure_metadata(message)
        handler = self._handlers.get(message.recipient_id)
        if handler is None:
            return  # No handler registered – silently drop

        asyncio.create_task(self._dispatch(handler, message))

    async def request(
        self, message: AgentMessage, timeout: float
    ) -> AgentMessage:
        """Send a synchronous message and wait for a correlated response.

        A ``correlation_id`` is generated when not already set.  The
        recipient's handler is expected to return an ``AgentMessage``
        whose ``correlation_id`` matches the request.  If no response
        arrives within *timeout* seconds a ``TimeoutError`` is raised.
        """
        message = self._ensure_metadata(message)

        if not message.correlation_id:
            message = message.model_copy(update={"correlation_id": str(uuid.uuid4())})

        correlation_id: str = message.correlation_id  # type: ignore[assignment]

        loop = asyncio.get_running_loop()
        future: asyncio.Future[AgentMessage] = loop.create_future()
        self._pending[correlation_id] = future

        handler = self._handlers.get(message.recipient_id)
        if handler is None:
            self._pending.pop(correlation_id, None)
            raise TimeoutError(
                f"No handler registered for agent '{message.recipient_id}'"
            )

        # Dispatch the message; the handler's response will resolve the future.
        asyncio.create_task(self._dispatch_request(handler, message, correlation_id))

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"Request to agent '{message.recipient_id}' timed out after {timeout}s"
            )
        finally:
            self._pending.pop(correlation_id, None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_metadata(message: AgentMessage) -> AgentMessage:
        """Guarantee sender_id and timestamp are present."""
        updates: dict = {}
        if not message.timestamp:
            updates["timestamp"] = datetime.now(UTC)
        if not message.sender_id:
            updates["sender_id"] = "unknown"
        if updates:
            return message.model_copy(update=updates)
        return message

    async def _dispatch(self, handler: Callable, message: AgentMessage) -> None:
        """Invoke *handler* with *message*, resolving pending futures if applicable."""
        result = handler(message)
        if asyncio.iscoroutine(result):
            result = await result

        # If the handler returns an AgentMessage with a matching
        # correlation_id, resolve the pending future (covers the case
        # where send() is used but a response is still expected).
        if isinstance(result, AgentMessage) and result.correlation_id:
            fut = self._pending.get(result.correlation_id)
            if fut and not fut.done():
                fut.set_result(self._ensure_metadata(result))

    async def _dispatch_request(
        self,
        handler: Callable,
        message: AgentMessage,
        correlation_id: str,
    ) -> None:
        """Invoke *handler* and resolve the pending future with the response."""
        result = handler(message)
        if asyncio.iscoroutine(result):
            result = await result

        if isinstance(result, AgentMessage):
            response = result.model_copy(update={"correlation_id": correlation_id})
            response = self._ensure_metadata(response)
            fut = self._pending.get(correlation_id)
            if fut and not fut.done():
                fut.set_result(response)
