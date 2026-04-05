"""Platform entry point: loads config, initializes components, and runs the CLI."""

import argparse
import asyncio
import logging
import sys
import uuid

import asyncpg
import chromadb

from platform.agent import Agent
from platform.config_loader import ConfigLoader
from platform.memory_store import MemoryStore
from platform.message_bus import MessageBus
from platform.model_registry import ModelRegistry
from platform.models import PlatformConfig
from platform.ollama_connector import OllamaConnector
from platform.orchestrator import Orchestrator
from platform.rag_engine import RAGEngine
from platform.training_pipeline import TrainingPipeline
from platform.web_browser import WebBrowserTool
from platform.models import Task

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Multi-Agent Ollama Platform")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml)",
    )
    return parser.parse_args(argv)


def load_and_validate_config(config_path: str) -> PlatformConfig:
    """Load config from *config_path*, validate, and exit on errors."""
    loader = ConfigLoader()
    try:
        config = loader.load(config_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    errors = loader.validate(config)
    if errors:
        print("Configuration validation errors:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    return config


async def create_pool(config: PlatformConfig) -> asyncpg.Pool:
    """Create an asyncpg connection pool from memory config."""
    mem = config.memory
    pool = await asyncpg.create_pool(
        host=mem.db_host,
        port=mem.db_port,
        database=mem.db_name,
        user=mem.db_user,
        password=mem.db_password,
        min_size=mem.pool_min_size,
        max_size=mem.pool_max_size,
    )
    return pool


async def verify_models(
    config: PlatformConfig, ollama: OllamaConnector
) -> None:
    """Verify that every agent's model is available in Ollama.

    Logs warnings for unavailable models but does not abort startup.
    """
    for agent_cfg in config.agents:
        available = await ollama.verify_model(agent_cfg.model)
        if available:
            logger.info("Model '%s' verified for agent '%s'.", agent_cfg.model, agent_cfg.agent_id)
        else:
            logger.warning(
                "Model '%s' for agent '%s' is NOT available in Ollama.",
                agent_cfg.model,
                agent_cfg.agent_id,
            )


async def run_cli(orchestrator: Orchestrator) -> None:
    """Run a simple async CLI loop for task submission."""
    print("\nMulti-Agent Ollama Platform is running.")
    print("Type a task to submit (format: <task_type> <content>), or 'quit' to exit.\n")

    loop = asyncio.get_running_loop()

    while True:
        try:
            line = await loop.run_in_executor(None, lambda: input(">>> "))
        except (EOFError, KeyboardInterrupt):
            print("\nShutting down...")
            break

        line = line.strip()
        if not line:
            continue
        if line.lower() in ("quit", "exit"):
            print("Shutting down...")
            break

        # Parse: first token is task_type, rest is content
        parts = line.split(None, 1)
        task_type = parts[0]
        content = parts[1] if len(parts) > 1 else ""

        task = Task(
            task_id=str(uuid.uuid4()),
            task_type=task_type,
            content=content,
        )

        print(f"Submitting task {task.task_id} (type={task_type})...")
        result = await orchestrator.submit_task(task)
        print(f"[{result.status}] {result.result or result.error or ''}\n")


async def async_main(config_path: str) -> None:
    """Async entry point: initialize all components and start the platform."""
    config = load_and_validate_config(config_path)

    # --- Infrastructure ---
    pool = await create_pool(config)
    chroma_client = chromadb.PersistentClient(path=config.rag.vector_db_path)
    ollama = OllamaConnector(base_url=config.ollama.base_url)

    # --- Core services ---
    registry = ModelRegistry(pool)
    memory = MemoryStore(pool, token_limit=config.memory.token_limit)
    rag = RAGEngine(
        vector_db=chroma_client,
        embedding_model=config.rag.embedding_model,
        top_k=config.rag.top_k,
        similarity_threshold=config.rag.similarity_threshold,
    )
    web = WebBrowserTool(
        timeout=config.web.timeout,
        rate_limit=config.web.rate_limit,
        search_api_key=config.web.search_api_key,
    )
    bus = MessageBus()

    # --- Verify models ---
    await verify_models(config, ollama)

    # --- Agents & Orchestrator ---
    orchestrator = Orchestrator()
    for agent_cfg in config.agents:
        agent = Agent(
            config=agent_cfg,
            memory=memory,
            rag=rag,
            ollama=ollama,
            web=web,
        )
        orchestrator.register_agent(agent_cfg.agent_id, agent)
        logger.info("Registered agent '%s' (role=%s).", agent_cfg.agent_id, agent_cfg.role)

    # --- Training pipeline ---
    pipeline = TrainingPipeline(pool, registry)

    logger.info("Platform initialized successfully.")

    # --- Run CLI ---
    try:
        await run_cli(orchestrator)
    finally:
        await ollama.close()
        await pool.close()
        logger.info("Platform shut down.")


def main(argv: list[str] | None = None) -> None:
    """Synchronous entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    asyncio.run(async_main(args.config))


if __name__ == "__main__":
    main()
