"""MemoryStore: Persistent storage for agent conversation history using PostgreSQL."""

from datetime import datetime, timezone

import asyncpg

from platform.models import MemoryEntry, MemoryRole, MemoryType


def _estimate_token_count(text: str) -> int:
    """Estimate token count from text using a simple word-based heuristic.

    Roughly 1 token ≈ 0.75 words for English text.  We use word count as a
    conservative approximation.
    """
    return max(1, len(text.split()))


class MemoryStore:
    """Manages agent memory persistence with PostgreSQL via asyncpg.

    Supports saving, loading, summarizing, and deleting memory entries
    for agent conversation history.
    """

    def __init__(self, pool: asyncpg.Pool, token_limit: int) -> None:
        self._pool = pool
        self._token_limit = token_limit

    async def save(self, entry: MemoryEntry) -> None:
        """Persist a memory entry to the memory_entries table."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO memory_entries
                    (agent_id, session_id, role, content, timestamp, memory_type, token_count)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                entry.agent_id,
                entry.session_id,
                entry.role.value,
                entry.content,
                entry.timestamp,
                entry.memory_type.value,
                entry.token_count,
            )

    async def load_history(
        self, agent_id: str, session_id: str
    ) -> list[MemoryEntry]:
        """Retrieve conversation history for an agent/session ordered by timestamp."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT agent_id, session_id, role, content, timestamp,
                       memory_type, token_count
                FROM memory_entries
                WHERE agent_id = $1 AND session_id = $2
                ORDER BY timestamp ASC
                """,
                agent_id,
                session_id,
            )
        return [
            MemoryEntry(
                agent_id=row["agent_id"],
                session_id=row["session_id"],
                role=MemoryRole(row["role"]),
                content=row["content"],
                timestamp=row["timestamp"],
                memory_type=MemoryType(row["memory_type"]),
                token_count=row["token_count"],
            )
            for row in rows
        ]

    async def summarize_if_needed(
        self, agent_id: str, session_id: str
    ) -> None:
        """Summarize older entries when token count exceeds the configured limit.

        Keeps the most recent entries that fit within a portion of the token
        limit and replaces all older entries with a single compact summary
        entry whose token count is estimated from the summary text.  After
        summarization the total token count for the agent/session is at most
        the configured token_limit.
        """
        async with self._pool.acquire() as conn:
            # Get total token count for this agent/session
            total = await conn.fetchval(
                """
                SELECT COALESCE(SUM(token_count), 0)
                FROM memory_entries
                WHERE agent_id = $1 AND session_id = $2
                """,
                agent_id,
                session_id,
            )

            if total <= self._token_limit:
                return

            # Fetch all entries ordered newest-first so we can keep recent ones
            rows = await conn.fetch(
                """
                SELECT id, content, token_count
                FROM memory_entries
                WHERE agent_id = $1 AND session_id = $2
                ORDER BY timestamp DESC
                """,
                agent_id,
                session_id,
            )

            # Reserve space for the summary entry — use at most half the limit
            # for kept entries so the summary can fit in the other half.
            keep_budget = self._token_limit // 2

            keep_ids: list[int] = []
            running_tokens = 0
            for row in rows:
                if running_tokens + row["token_count"] <= keep_budget:
                    keep_ids.append(row["id"])
                    running_tokens += row["token_count"]
                else:
                    break

            # Collect older entries to summarize
            older_rows = [r for r in rows if r["id"] not in set(keep_ids)]
            if not older_rows:
                return

            # Build a compact summary from older content
            summary_parts = [r["content"] for r in reversed(older_rows)]
            summary_text = "Summary of previous conversation:\n" + "\n".join(
                summary_parts
            )

            # Estimate the summary's token count from its actual text length
            summary_token_count = _estimate_token_count(summary_text)

            # If the summary itself would push us over the limit, truncate it
            remaining_budget = self._token_limit - running_tokens
            if summary_token_count > remaining_budget and remaining_budget > 0:
                # Truncate summary text to fit within budget
                words = summary_text.split()
                summary_text = " ".join(words[:remaining_budget])
                summary_token_count = remaining_budget

            older_ids = [r["id"] for r in older_rows]

            # Delete older entries and insert summary in a transaction
            async with conn.transaction():
                await conn.execute(
                    """
                    DELETE FROM memory_entries
                    WHERE id = ANY($1::int[])
                    """,
                    older_ids,
                )
                await conn.execute(
                    """
                    INSERT INTO memory_entries
                        (agent_id, session_id, role, content, timestamp,
                         memory_type, token_count)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    agent_id,
                    session_id,
                    MemoryRole.SYSTEM.value,
                    summary_text,
                    datetime.now(timezone.utc),
                    MemoryType.LONG_TERM.value,
                    summary_token_count,
                )

    async def delete_agent_memory(self, agent_id: str) -> None:
        """Remove all memory entries for a given agent."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM memory_entries WHERE agent_id = $1",
                agent_id,
            )
