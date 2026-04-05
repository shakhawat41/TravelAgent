"""Agent: Autonomous unit that processes tasks using a model, memory, RAG, and tools."""

from datetime import datetime, timezone

from platform.memory_store import MemoryStore
from platform.models import AgentConfig, MemoryEntry, MemoryRole, MemoryType
from platform.ollama_connector import OllamaConnector
from platform.rag_engine import RAGEngine
from platform.web_browser import WebBrowserTool


class Agent:
    """An autonomous agent that uses an LLM, memory, RAG, and web tools to process tasks.

    The agent loads conversation history, retrieves relevant RAG context,
    calls the configured Ollama model, persists the conversation turn,
    and returns the model's response.
    """

    def __init__(
        self,
        config: AgentConfig,
        memory: MemoryStore,
        rag: RAGEngine,
        ollama: OllamaConnector,
        web: WebBrowserTool,
    ) -> None:
        self.config = config
        self._memory = memory
        self._rag = rag
        self._ollama = ollama
        self._web = web

    async def process(self, task: str, session_id: str) -> str:
        """Process a task: load memory, retrieve context, call model, persist.

        Steps:
        1. Load conversation history from MemoryStore for this agent/session.
        2. Use RAGEngine.augment_prompt() to build an augmented prompt with
           retrieved document context.
        3. Build the messages list (system prompt + history + augmented user
           message).
        4. Call OllamaConnector.chat() with the agent's configured model and
           inference parameters.
        5. Save both the user message and assistant response to MemoryStore.
        6. Return the model's response.
        """
        # 1. Load conversation history
        history = await self._memory.load_history(self.config.agent_id, session_id)

        # 2. Build augmented prompt with RAG context
        augmented_prompt = await self._rag.augment_prompt(
            task, self.config.system_prompt
        )

        # 3. Build messages list
        messages: list[dict[str, str]] = [
            {"role": "system", "content": augmented_prompt}
        ]

        # Append conversation history
        for entry in history:
            messages.append({"role": entry.role.value, "content": entry.content})

        # Append the current user message
        messages.append({"role": "user", "content": task})

        # 4. Call Ollama
        response = await self._ollama.chat(
            model=self.config.model,
            messages=messages,
            params=self.config.inference_params,
        )

        # 5. Persist conversation turn (user + assistant)
        now = datetime.now(timezone.utc)

        user_entry = MemoryEntry(
            agent_id=self.config.agent_id,
            session_id=session_id,
            role=MemoryRole.USER,
            content=task,
            timestamp=now,
            memory_type=MemoryType.SHORT_TERM,
            token_count=max(1, len(task.split())),
        )
        await self._memory.save(user_entry)

        assistant_entry = MemoryEntry(
            agent_id=self.config.agent_id,
            session_id=session_id,
            role=MemoryRole.ASSISTANT,
            content=response,
            timestamp=now,
            memory_type=MemoryType.SHORT_TERM,
            token_count=max(1, len(response.split())),
        )
        await self._memory.save(assistant_entry)

        # 6. Return the model's response
        return response
