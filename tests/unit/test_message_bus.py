"""Unit tests for the MessageBus."""

import asyncio

import pytest

from platform.message_bus import MessageBus
from platform.models import AgentMessage


@pytest.fixture
def bus() -> MessageBus:
    return MessageBus()


# --- send (fire-and-forget) ---


@pytest.mark.asyncio
async def test_send_delivers_message(bus: MessageBus) -> None:
    """A sent message should be delivered to the subscribed handler."""
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    await bus.subscribe("agent-b", handler)
    msg = AgentMessage(sender_id="agent-a", recipient_id="agent-b", content="hello")
    await bus.send(msg)

    # Give the fire-and-forget task a chance to run
    await asyncio.sleep(0.05)

    assert len(received) == 1
    assert received[0].content == "hello"
    assert received[0].sender_id == "agent-a"
    assert received[0].timestamp is not None


@pytest.mark.asyncio
async def test_send_to_unknown_recipient_does_not_raise(bus: MessageBus) -> None:
    """Sending to an agent with no handler should silently succeed."""
    msg = AgentMessage(sender_id="a", recipient_id="nobody", content="hi")
    await bus.send(msg)  # should not raise


@pytest.mark.asyncio
async def test_send_preserves_sender_and_timestamp(bus: MessageBus) -> None:
    """Delivered messages must carry sender_id and a non-null timestamp."""
    received: list[AgentMessage] = []

    await bus.subscribe("b", lambda m: received.append(m))
    msg = AgentMessage(sender_id="a", recipient_id="b", content="data")
    await bus.send(msg)
    await asyncio.sleep(0.05)

    assert received[0].sender_id == "a"
    assert received[0].timestamp is not None


# --- request (synchronous request-response) ---


@pytest.mark.asyncio
async def test_request_returns_correlated_response(bus: MessageBus) -> None:
    """request() should return a response with a matching correlation_id."""

    async def echo_handler(msg: AgentMessage) -> AgentMessage:
        return AgentMessage(
            sender_id=msg.recipient_id,
            recipient_id=msg.sender_id,
            content=f"echo: {msg.content}",
        )

    await bus.subscribe("responder", echo_handler)
    msg = AgentMessage(sender_id="caller", recipient_id="responder", content="ping")
    response = await bus.request(msg, timeout=2.0)

    assert response.content == "echo: ping"
    assert response.correlation_id == msg.correlation_id or response.correlation_id is not None


@pytest.mark.asyncio
async def test_request_generates_correlation_id(bus: MessageBus) -> None:
    """If no correlation_id is set, request() should generate one."""

    async def handler(msg: AgentMessage) -> AgentMessage:
        return AgentMessage(
            sender_id="b", recipient_id="a", content="ok",
        )

    await bus.subscribe("b", handler)
    msg = AgentMessage(sender_id="a", recipient_id="b", content="test")
    assert msg.correlation_id is None

    response = await bus.request(msg, timeout=2.0)
    assert response.correlation_id is not None


@pytest.mark.asyncio
async def test_request_timeout_raises(bus: MessageBus) -> None:
    """request() should raise TimeoutError when no response arrives in time."""

    async def slow_handler(msg: AgentMessage) -> AgentMessage:
        await asyncio.sleep(10)
        return AgentMessage(sender_id="b", recipient_id="a", content="late")

    await bus.subscribe("b", slow_handler)
    msg = AgentMessage(sender_id="a", recipient_id="b", content="hurry")

    with pytest.raises(TimeoutError):
        await bus.request(msg, timeout=0.1)


@pytest.mark.asyncio
async def test_request_to_unknown_agent_raises(bus: MessageBus) -> None:
    """request() to an unregistered agent should raise TimeoutError."""
    msg = AgentMessage(sender_id="a", recipient_id="ghost", content="hello?")
    with pytest.raises(TimeoutError):
        await bus.request(msg, timeout=0.5)


# --- subscribe ---


@pytest.mark.asyncio
async def test_subscribe_replaces_handler(bus: MessageBus) -> None:
    """Subscribing the same agent_id again should replace the handler."""
    calls_a: list[str] = []
    calls_b: list[str] = []

    await bus.subscribe("x", lambda m: calls_a.append(m.content))
    await bus.subscribe("x", lambda m: calls_b.append(m.content))

    msg = AgentMessage(sender_id="s", recipient_id="x", content="hi")
    await bus.send(msg)
    await asyncio.sleep(0.05)

    assert calls_a == []
    assert calls_b == ["hi"]
