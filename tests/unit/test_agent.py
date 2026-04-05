"""Unit tests for Agent."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from platform.agent import Agent
from platform.models import (
    AgentConfig,
    InferenceParams,
    MemoryEntry,
    MemoryRole,
    MemoryType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(
    agent_id: str = "test-agent",
    role: str = "assistant",
    system_prompt: str = "You are a helpful assistant.",
    model: str = "llama3",
) -> AgentConfig:
    return AgentConfig(
        agent_id=agent_id,
        role=role,
        system_prompt=system_prompt,
        model=model,
        tools=["rag", "web"],
        inference_params=InferenceParams(temperature=0.5, top_p=0.9, max_tokens=1024),
    )


def _make_history_entry(
    role: MemoryRole = MemoryRole.USER,
    content: str = "previous question",
) -> MemoryEntry:
    return MemoryEntry(
        agent_id="test-agent",
        session_id="sess-1",
        role=role,
        content=content,
        timestamp=datetime.now(timezone.utc),
        memory_type=MemoryType.SHORT_TERM,
        token_count=len(content.split()),
    )


def _build_agent(
    config: AgentConfig | None = None,
    history: list[MemoryEntry] | None = None,
    augmented_prompt: str = "augmented system prompt",
    ollama_response: str = "model response",
) -> tuple[Agent, AsyncMock, AsyncMock, AsyncMock, AsyncMock]:
    """Build an Agent with mocked dependencies and return them all."""
    cfg = config or _make_config()

    memory = AsyncMock()
    memory.load_history.return_value = history or []

    rag = AsyncMock()
    rag.augment_prompt.return_value = augmented_prompt

    ollama = AsyncMock()
    ollama.chat.return_value = ollama_response

    web = AsyncMock()

    agent = Agent(config=cfg, memory=memory, rag=rag, ollama=ollama, web=web)
    return agent, memory, rag, ollama, web


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_returns_model_response():
    agent, *_ = _build_agent(ollama_response="Hello from the model!")

    result = await agent.process("What is Python?", "sess-1")

    assert result == "Hello from the model!"


@pytest.mark.asyncio
async def test_process_loads_history():
    agent, memory, *_ = _build_agent()

    await agent.process("task", "sess-1")

    memory.load_history.assert_awaited_once_with("test-agent", "sess-1")


@pytest.mark.asyncio
async def test_process_calls_rag_augment_prompt():
    agent, _, rag, *_ = _build_agent()

    await agent.process("my question", "sess-1")

    rag.augment_prompt.assert_awaited_once_with(
        "my question", "You are a helpful assistant."
    )


@pytest.mark.asyncio
async def test_process_calls_ollama_chat_with_correct_model():
    agent, _, _, ollama, _ = _build_agent()

    await agent.process("task", "sess-1")

    ollama.chat.assert_awaited_once()
    call_kwargs = ollama.chat.call_args
    assert call_kwargs.kwargs["model"] == "llama3"


@pytest.mark.asyncio
async def test_process_passes_inference_params():
    agent, _, _, ollama, _ = _build_agent()

    await agent.process("task", "sess-1")

    call_kwargs = ollama.chat.call_args
    params = call_kwargs.kwargs["params"]
    assert params.temperature == 0.5
    assert params.top_p == 0.9
    assert params.max_tokens == 1024


@pytest.mark.asyncio
async def test_process_builds_messages_with_system_and_user():
    agent, _, _, ollama, _ = _build_agent(augmented_prompt="aug prompt")

    await agent.process("user task", "sess-1")

    messages = ollama.chat.call_args.kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "aug prompt"
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "user task"


@pytest.mark.asyncio
async def test_process_includes_history_in_messages():
    history = [
        _make_history_entry(MemoryRole.USER, "earlier question"),
        _make_history_entry(MemoryRole.ASSISTANT, "earlier answer"),
    ]
    agent, _, _, ollama, _ = _build_agent(history=history)

    await agent.process("new question", "sess-1")

    messages = ollama.chat.call_args.kwargs["messages"]
    # system + 2 history + user = 4 messages
    assert len(messages) == 4
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "earlier question"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "earlier answer"


@pytest.mark.asyncio
async def test_process_persists_user_and_assistant_entries():
    agent, memory, *_ = _build_agent(ollama_response="bot reply")

    await agent.process("user msg", "sess-1")

    assert memory.save.await_count == 2

    user_entry = memory.save.call_args_list[0].args[0]
    assert user_entry.role == MemoryRole.USER
    assert user_entry.content == "user msg"
    assert user_entry.agent_id == "test-agent"
    assert user_entry.session_id == "sess-1"
    assert user_entry.memory_type == MemoryType.SHORT_TERM

    assistant_entry = memory.save.call_args_list[1].args[0]
    assert assistant_entry.role == MemoryRole.ASSISTANT
    assert assistant_entry.content == "bot reply"
    assert assistant_entry.agent_id == "test-agent"
    assert assistant_entry.session_id == "sess-1"


@pytest.mark.asyncio
async def test_process_with_empty_history():
    """Agent should work fine when there's no prior conversation."""
    agent, _, _, ollama, _ = _build_agent(history=[])

    result = await agent.process("first message", "sess-1")

    messages = ollama.chat.call_args.kwargs["messages"]
    # system + user = 2 messages
    assert len(messages) == 2
    assert result == "model response"


@pytest.mark.asyncio
async def test_process_token_count_is_positive():
    """Persisted entries should have a positive token count."""
    agent, memory, *_ = _build_agent()

    await agent.process("hello world", "sess-1")

    for call in memory.save.call_args_list:
        entry = call.args[0]
        assert entry.token_count >= 1
