# Implementation Plan: Multi-Agent Ollama Platform

## Overview

Incremental implementation of a multi-agent platform integrated with Ollama, built in Python with asyncio. Each task builds on previous work, starting with project scaffolding and core data models, then implementing each component (config, memory, RAG, Ollama connector, web tool, message bus, orchestrator, training pipeline), and finally wiring everything together with Docker Compose deployment.

## Tasks

- [x] 1. Set up project structure, dependencies, and core data models
  - [x] 1.1 Create project directory structure (`platform/`, `tests/unit/`, `tests/property/`), `pyproject.toml` (or `requirements.txt`) with all dependencies (asyncpg, httpx, chromadb, pydantic, pyyaml, hypothesis, pytest, pytest-asyncio, sentence-transformers, beautifulsoup4, unsloth, peft), and `__init__.py` files
    - _Requirements: 8.1_
  - [x] 1.2 Define all Pydantic data models and enums: `PlatformConfig`, `AgentConfig`, `OllamaConfig`, `RAGConfig`, `MemoryConfig`, `TrainingConfig`, `InferenceParams`, `MemoryEntry`, `DocumentChunk`, `ChunkMetadata`, `AgentMessage`, `ModelRecord`, `TrainingJob`, `TrainingProgress`, `WorkflowStep`, `ExecutionPattern`, `SearchResult`, `Task`, `TaskResult`
    - Place in `platform/models.py`
    - Include all fields, types, defaults, and validators as specified in the design
    - _Requirements: 1.1, 2.1, 2.5, 3.2, 3.5, 4.2, 6.1, 6.8, 6.9, 7.1, 7.2, 8.1_

- [x] 2. Implement ConfigLoader
  - [x] 2.1 Create `platform/config_loader.py` with `ConfigLoader` class
    - Implement `load(path: str) -> PlatformConfig` that reads YAML, parses with PyYAML, and validates with Pydantic
    - Implement `validate(config: PlatformConfig) -> list[str]` for semantic validation (e.g., agent model references exist, no duplicate agent IDs)
    - On missing file or invalid YAML, raise descriptive error and exit
    - _Requirements: 8.1, 8.2, 8.3_
  - [ ]* 2.2 Write property test for configuration round-trip
    - **Property 1: Configuration round-trip**
    - **Validates: Requirements 1.1, 8.1, 6.8**
  - [ ]* 2.3 Write property test for configuration validation
    - **Property 25: Configuration validation catches all errors**
    - **Validates: Requirements 8.2**
  - [ ]* 2.4 Write unit tests for ConfigLoader
    - Test missing file, invalid YAML syntax, missing required sections, valid config loading
    - _Requirements: 8.2, 8.3_

- [x] 3. Implement MemoryStore with PostgreSQL
  - [x] 3.1 Create `platform/memory_store.py` with `MemoryStore` class
    - Implement `__init__` accepting an asyncpg connection pool and token_limit
    - Implement `save(entry: MemoryEntry)` to persist entries to the `memory_entries` table
    - Implement `load_history(agent_id, session_id)` to retrieve conversation history ordered by timestamp
    - Implement `summarize_if_needed(agent_id, session_id)` that summarizes older entries when token count exceeds the limit
    - Implement `delete_agent_memory(agent_id)` to remove all entries for an agent
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_
  - [x] 3.2 Create SQL migration script `migrations/001_init.sql` with the database schema (memory_entries, model_registry, training_jobs tables, enums, and indexes as defined in the design)
    - _Requirements: 2.1, 6.9_
  - [ ]* 3.3 Write property tests for MemoryStore
    - **Property 6: Memory persistence round-trip**
    - **Property 7: Memory agent isolation**
    - **Property 8: Memory type filtering**
    - **Property 9: Memory summarization respects token limit**
    - **Property 10: Memory deletion completeness**
    - **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 2.6**
  - [ ]* 3.4 Write unit tests for MemoryStore
    - Test empty history, session loading, token limit boundary, deletion of non-existent agent
    - _Requirements: 2.1, 2.2, 2.6_

- [x] 4. Implement OllamaConnector
  - [x] 4.1 Create `platform/ollama_connector.py` with `OllamaConnector` class
    - Implement `__init__` with base_url and httpx.AsyncClient
    - Implement `chat(model, messages, params)` for non-streaming chat completion
    - Implement `chat_stream(model, messages, params)` as an async generator yielding tokens
    - Implement `list_models()` querying the Ollama `/api/tags` endpoint
    - Implement `verify_model(model_name)` checking model availability
    - Return descriptive error with endpoint URL on connection failure
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7_
  - [ ]* 4.2 Write property test for OllamaConnector
    - **Property 15: Inference request includes configured parameters**
    - **Validates: Requirements 4.2**
  - [ ]* 4.3 Write unit tests for OllamaConnector
    - Test successful chat, streaming, model listing, connection failure error message (mock httpx)
    - _Requirements: 4.1, 4.3, 4.4, 4.5, 4.6_

- [x] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement RAGEngine
  - [x] 6.1 Create `platform/rag_engine.py` with `RAGEngine` class
    - Implement `__init__` with ChromaDB client, embedding model (sentence-transformers), top_k, similarity_threshold
    - Implement `ingest(file_path)` supporting PDF, Markdown, plain text, HTML — split into chunks, generate embeddings, store in ChromaDB with metadata (file_name, page_number, chunk_index)
    - Implement `retrieve(query, top_k)` returning top-k chunks ordered by similarity with metadata
    - Implement `augment_prompt(query, system_prompt)` that retrieves context and builds the augmented prompt; indicate when no relevant context found
    - Implement `delete_document(file_path)` removing all chunks for a document
    - Implement `update_document(file_path)` re-ingesting a document (delete + ingest)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7_
  - [ ]* 6.2 Write property tests for RAGEngine
    - **Property 11: Document ingestion produces stored chunks**
    - **Property 12: Retrieval returns ordered, bounded results with metadata**
    - **Property 13: Prompt augmentation includes retrieved content**
    - **Property 14: Document deletion removes all embeddings**
    - **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.7**
  - [ ]* 6.3 Write unit tests for RAGEngine
    - Test ingestion of each format, empty document, similarity threshold filtering, metadata presence
    - _Requirements: 3.1, 3.2, 3.5, 3.6_

- [x] 7. Implement WebBrowserTool
  - [x] 7.1 Create `platform/web_browser.py` with `WebBrowserTool` class
    - Implement `__init__` with timeout, rate_limit, and optional search_api_key
    - Implement `fetch(url)` using httpx with configured timeout, returning extracted text
    - Implement `search(query, num_results)` calling a configurable search engine API
    - Implement `extract_text(html)` using BeautifulSoup to strip script, style, nav, ad elements and return meaningful text
    - Return descriptive error with HTTP status code and URL on failure
    - Enforce rate limiting using an asyncio semaphore or token bucket
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6_
  - [ ]* 7.2 Write property tests for WebBrowserTool
    - **Property 16: HTML extraction removes boilerplate elements**
    - **Property 17: Web error messages include status code and URL**
    - **Validates: Requirements 5.3, 5.4**
  - [ ]* 7.3 Write unit tests for WebBrowserTool
    - Test successful fetch, timeout, rate limiting, HTML extraction edge cases
    - _Requirements: 5.1, 5.3, 5.4, 5.5_

- [-] 8. Implement MessageBus
  - [x] 8.1 Create `platform/message_bus.py` with `MessageBus` class
    - Implement `send(message)` for async fire-and-forget delivery
    - Implement `request(message, timeout)` for synchronous request-response with correlation_id matching and TimeoutError on expiry
    - Implement `subscribe(agent_id, handler)` to register message handlers per agent
    - Include sender_id and timestamp on all delivered messages
    - _Requirements: 7.1, 7.2, 7.3, 7.4_
  - [ ]* 8.2 Write property tests for MessageBus
    - **Property 22: Message delivery with sender and timestamp**
    - **Property 23: Synchronous request-response pairing**
    - **Property 24: Synchronous message timeout enforcement**
    - **Validates: Requirements 7.1, 7.2, 7.3, 7.4**
  - [ ]* 8.3 Write unit tests for MessageBus
    - Test async send, sync request-response, timeout, unknown recipient
    - _Requirements: 7.1, 7.3, 7.4_

- [-] 9. Implement Orchestrator and Agent
  - [x] 9.1 Create `platform/agent.py` with `Agent` class
    - Implement `__init__` accepting AgentConfig, MemoryStore, RAGEngine, OllamaConnector, WebBrowserTool
    - Implement `process(task, session_id)` that loads memory, retrieves RAG context, calls Ollama, persists conversation turn, and returns result
    - _Requirements: 1.1, 2.2, 3.3, 3.4, 4.3_
  - [x] 9.2 Create `platform/orchestrator.py` with `Orchestrator` class
    - Implement `submit_task(task)` routing tasks to agents based on task type and agent roles
    - Implement `execute_workflow(steps, context)` handling sequential, parallel, and conditional patterns
    - Implement `execute_parallel(steps, context)` running steps concurrently via asyncio.gather
    - Implement `resolve_conflicts(results)` merging parallel results by agent priority
    - Implement retry logic with configurable timeout and max_retries, reporting failure when exhausted
    - _Requirements: 1.2, 1.3, 1.4, 1.5, 1.6_
  - [ ]* 9.3 Write property tests for Orchestrator
    - **Property 2: Task routing correctness**
    - **Property 3: Workflow pattern execution preserves data flow**
    - **Property 4: Parallel result aggregation produces valid merge**
    - **Property 5: Retry exhaustion reports failure**
    - **Validates: Requirements 1.2, 1.3, 1.4, 1.5, 1.6**
  - [ ]* 9.4 Write unit tests for Orchestrator and Agent
    - Test task routing, sequential workflow, parallel execution, conditional branching, retry exhaustion, agent process flow
    - _Requirements: 1.2, 1.3, 1.4, 1.5, 1.6_

- [x] 10. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [-] 11. Implement TrainingPipeline and ModelRegistry
  - [x] 11.1 Create `platform/model_registry.py` with `ModelRegistry` class
    - Implement `register(record)`, `list_models()`, `get(model_name)`, `update_status(model_name, status)` backed by the PostgreSQL `model_registry` table
    - _Requirements: 4.6, 4.7, 6.9_
  - [x] 11.2 Create `platform/training_pipeline.py` with `TrainingPipeline` class
    - Implement `validate_dataset(path)` checking JSONL format, ensuring each line has "prompt" and "completion" string fields
    - Implement `start_training(job)` that validates dataset, runs fine-tuning with unsloth/PEFT and LoRA, tracks progress (epoch, loss, ETA), and updates job status in PostgreSQL
    - Implement `get_progress(job_id)` returning current training metrics
    - Implement `export_gguf(job_id, output_path)` converting the fine-tuned model to GGUF format
    - Implement `deploy_to_ollama(model_name, gguf_path, base_model)` generating an Ollama Modelfile and registering the model
    - On failure, set job status to "failed", log error, notify user
    - Allow configurable hyperparameters: learning_rate, epochs, batch_size, lora_rank
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9_
  - [ ]* 11.3 Write property tests for TrainingPipeline and ModelRegistry
    - **Property 18: Dataset validation correctness**
    - **Property 19: Training progress contains required metrics**
    - **Property 20: Modelfile generation correctness**
    - **Property 21: Model registry records contain required fields**
    - **Validates: Requirements 6.1, 6.2, 6.4, 6.6, 6.9**
  - [ ]* 11.4 Write unit tests for TrainingPipeline and ModelRegistry
    - Test valid/invalid dataset validation, model registration, status updates, export failure handling
    - _Requirements: 6.1, 6.2, 6.7, 6.9_

- [-] 12. Wire platform startup and integrate all components
  - [x] 12.1 Create `platform/main.py` as the platform entry point
    - Load config via ConfigLoader, validate, and exit on errors
    - Initialize asyncpg connection pool for PostgreSQL
    - Initialize ChromaDB client
    - Initialize OllamaConnector and verify model availability via ModelRegistry
    - Initialize MemoryStore, RAGEngine, WebBrowserTool, MessageBus
    - Create Agent instances from config and register with Orchestrator
    - Initialize TrainingPipeline
    - Start the platform (expose a simple CLI or HTTP interface for task submission)
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 4.6, 4.7_
  - [ ]* 12.2 Write integration tests for platform startup
    - Test full startup with valid config, startup failure with invalid config, Ollama model verification
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

- [x] 13. Create Docker Compose deployment
  - [x] 13.1 Create `Dockerfile` for the platform application (Python 3.11-slim base, install dependencies, copy source, expose port 8000)
    - _Requirements: 8.4_
  - [x] 13.2 Create `docker-compose.yml` with services: platform, postgres (16-alpine with healthcheck), chromadb, ollama — with volumes, environment variables, and dependency ordering as specified in the design
    - _Requirements: 8.4_
  - [x] 13.3 Create a sample `config.yaml` with example agent definitions, Ollama settings, RAG config, memory settings, and training parameters
    - _Requirements: 8.1_

- [x] 14. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The implementation language is Python as specified in the design
