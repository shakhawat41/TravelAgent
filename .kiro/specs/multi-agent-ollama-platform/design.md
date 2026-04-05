# Design Document: Multi-Agent Ollama Platform

## Overview

This document describes the technical design for a Multi-Agent Platform integrated with Ollama. The platform orchestrates multiple AI agents, each with persistent memory and RAG capabilities, communicating with locally-hosted LLMs via Ollama. It includes a model training pipeline for fine-tuning and deploying custom models.

The system is implemented in Python and follows a modular architecture where each major capability (orchestration, memory, RAG, Ollama integration, web interaction, training, messaging) is an independent component connected through well-defined interfaces. A single YAML configuration file drives the entire platform setup.

### Key Design Decisions

- **Python** as the implementation language for its rich ML/AI ecosystem (PyTorch, sentence-transformers, langchain-style patterns)
- **ChromaDB** as the vector database for RAG — lightweight, embeddable, no external server required
- **asyncio** as the concurrency model — agents run as async tasks, enabling parallel execution without thread complexity
- **PostgreSQL** (via **asyncpg**) for the Memory Store and all relational data — robust, supports concurrent connections, ACID-compliant, with async connection pooling for high-throughput agent workloads
- **PyYAML + Pydantic** for configuration — YAML for human-friendly config, Pydantic for strict validation
- **httpx** for async HTTP — used for both Ollama API calls and web fetching with streaming support
- **unsloth/PEFT** for fine-tuning with LoRA — efficient parameter-efficient fine-tuning
- **llama.cpp** (via ctypes or subprocess) for GGUF export

## Architecture

The platform follows a layered architecture with a central Orchestrator coordinating all components.

```mermaid
graph TB
    subgraph Platform
        Config[Config Loader] --> Orchestrator
        Orchestrator --> AgentPool[Agent Pool]
        Orchestrator --> MessageBus[Message Bus]
        
        AgentPool --> Agent1[Agent 1]
        AgentPool --> Agent2[Agent 2]
        AgentPool --> AgentN[Agent N]
        
        Agent1 --> MemoryStore[Memory Store]
        Agent1 --> RAGEngine[RAG Engine]
        Agent1 --> OllamaConnector[Ollama Connector]
        Agent1 --> WebBrowserTool[Web Browser Tool]
        
        RAGEngine --> VectorDB[(ChromaDB)]
        MemoryStore --> PostgreSQL[(PostgreSQL)]
        OllamaConnector --> Ollama[Ollama Instance]
        
        TrainingPipeline[Training Pipeline] --> ModelRegistry[Model Registry]
        ModelRegistry --> OllamaConnector
    end
    
    User[User / CLI] --> Config
    User --> Orchestrator
```

### Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant Orchestrator
    participant Agent
    participant Memory as Memory Store
    participant RAG as RAG Engine
    participant Ollama as Ollama Connector

    User->>Orchestrator: Submit task
    Orchestrator->>Orchestrator: Route task to agent(s)
    Orchestrator->>Agent: Assign subtask
    Agent->>Memory: Load session history
    Agent->>RAG: Retrieve relevant context
    RAG-->>Agent: Document chunks + metadata
    Agent->>Ollama: Send augmented prompt
    Ollama-->>Agent: Model response (streamed)
    Agent->>Memory: Persist conversation turn
    Agent-->>Orchestrator: Return result
    Orchestrator-->>User: Aggregated result
```

## Components and Interfaces

### 1. ConfigLoader

Loads and validates the YAML configuration file using Pydantic models.

```python
class PlatformConfig(BaseModel):
    agents: list[AgentConfig]
    ollama: OllamaConfig
    rag: RAGConfig
    memory: MemoryConfig
    training: TrainingConfig

class ConfigLoader:
    def load(self, path: str) -> PlatformConfig:
        """Load and validate YAML config. Raises ValidationError on failure."""
        ...
    
    def validate(self, config: PlatformConfig) -> list[str]:
        """Return list of validation error messages. Empty list = valid."""
        ...
```

### 2. Orchestrator

Coordinates agent execution with support for sequential, parallel, and conditional patterns.

```python
class ExecutionPattern(Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONDITIONAL = "conditional"

class WorkflowStep:
    agent_id: str
    pattern: ExecutionPattern
    condition: Optional[str]  # Python expression for conditional steps
    timeout: float
    max_retries: int

class Orchestrator:
    async def submit_task(self, task: Task) -> TaskResult:
        """Route and execute a task through the configured workflow."""
        ...
    
    async def execute_workflow(self, steps: list[WorkflowStep], context: dict) -> dict:
        """Execute a sequence of workflow steps, handling patterns."""
        ...
    
    async def execute_parallel(self, steps: list[WorkflowStep], context: dict) -> list[dict]:
        """Run steps concurrently, aggregate results."""
        ...
    
    async def resolve_conflicts(self, results: list[dict]) -> dict:
        """Merge parallel results, resolving conflicts by priority."""
        ...
```

### 3. Agent

An autonomous unit that uses a model, memory, RAG, and tools to process tasks.

```python
class AgentConfig(BaseModel):
    agent_id: str
    role: str
    system_prompt: str
    model: str
    tools: list[str]
    inference_params: InferenceParams
    timeout: float = 30.0
    max_retries: int = 3

class Agent:
    def __init__(self, config: AgentConfig, memory: MemoryStore, 
                 rag: RAGEngine, ollama: OllamaConnector, 
                 web: WebBrowserTool):
        ...
    
    async def process(self, task: str, session_id: str) -> str:
        """Process a task: load memory, retrieve context, call model, persist."""
        ...
```

### 4. MemoryStore

Persistent storage for agent conversation history with short-term and long-term memory.

```python
class MemoryEntry:
    agent_id: str
    session_id: str
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: datetime
    memory_type: str  # "short_term" | "long_term"

class MemoryStore:
    def __init__(self, pool: asyncpg.Pool, token_limit: int):
        ...
    
    async def save(self, entry: MemoryEntry) -> None:
        """Persist a memory entry."""
        ...
    
    async def load_history(self, agent_id: str, session_id: str) -> list[MemoryEntry]:
        """Load conversation history for an agent session."""
        ...
    
    async def summarize_if_needed(self, agent_id: str, session_id: str) -> None:
        """Summarize older entries if token limit exceeded."""
        ...
    
    async def delete_agent_memory(self, agent_id: str) -> None:
        """Delete all memory entries for an agent."""
        ...
```

### 5. RAGEngine

Document ingestion, embedding, and semantic retrieval.

```python
class DocumentChunk:
    content: str
    metadata: ChunkMetadata  # file_name, page_number, chunk_index
    embedding: Optional[list[float]]

class RAGEngine:
    def __init__(self, vector_db: ChromaDB, embedding_model: str, 
                 top_k: int, similarity_threshold: float):
        ...
    
    async def ingest(self, file_path: str) -> int:
        """Ingest a document (PDF, MD, TXT, HTML). Returns chunk count."""
        ...
    
    async def retrieve(self, query: str, top_k: Optional[int] = None) -> list[DocumentChunk]:
        """Retrieve top-k relevant chunks for a query."""
        ...
    
    async def augment_prompt(self, query: str, system_prompt: str) -> str:
        """Retrieve context and build augmented prompt."""
        ...
    
    async def delete_document(self, file_path: str) -> None:
        """Remove all chunks/embeddings for a document."""
        ...
    
    async def update_document(self, file_path: str) -> int:
        """Re-ingest a document, replacing old embeddings."""
        ...
```

### 6. OllamaConnector

Communication layer with the Ollama REST API.

```python
class InferenceParams(BaseModel):
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048

class OllamaConnector:
    def __init__(self, base_url: str):
        ...
    
    async def chat(self, model: str, messages: list[dict], 
                   params: InferenceParams) -> str:
        """Send a chat completion request. Returns full response."""
        ...
    
    async def chat_stream(self, model: str, messages: list[dict],
                          params: InferenceParams) -> AsyncIterator[str]:
        """Stream chat completion tokens."""
        ...
    
    async def list_models(self) -> list[dict]:
        """Query Ollama for available models."""
        ...
    
    async def verify_model(self, model_name: str) -> bool:
        """Check if a model is available in Ollama."""
        ...
```

### 7. WebBrowserTool

Web content fetching and extraction.

```python
class SearchResult:
    title: str
    url: str
    snippet: str

class WebBrowserTool:
    def __init__(self, timeout: float, rate_limit: float, 
                 search_api_key: Optional[str]):
        ...
    
    async def fetch(self, url: str) -> str:
        """Fetch and extract text content from a URL."""
        ...
    
    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Execute a web search and return results."""
        ...
    
    async def extract_text(self, html: str) -> str:
        """Parse HTML and extract meaningful text content."""
        ...
```

### 8. TrainingPipeline

Model fine-tuning and deployment.

```python
class TrainingConfig(BaseModel):
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 4
    lora_rank: int = 16

class TrainingJob:
    job_id: str
    base_model: str
    dataset_path: str
    config: TrainingConfig
    status: str  # "pending" | "validating" | "training" | "exporting" | "complete" | "failed"
    progress: TrainingProgress

class TrainingPipeline:
    async def validate_dataset(self, path: str) -> list[str]:
        """Validate JSONL dataset. Returns list of errors (empty = valid)."""
        ...
    
    async def start_training(self, job: TrainingJob) -> str:
        """Start a fine-tuning job. Returns job_id."""
        ...
    
    async def get_progress(self, job_id: str) -> TrainingProgress:
        """Get current training progress metrics."""
        ...
    
    async def export_gguf(self, job_id: str, output_path: str) -> str:
        """Export fine-tuned model to GGUF format."""
        ...
    
    async def deploy_to_ollama(self, model_name: str, gguf_path: str, 
                                base_model: str) -> None:
        """Create Modelfile and register with Ollama."""
        ...
```

### 9. MessageBus

Agent-to-agent communication.

```python
class AgentMessage:
    sender_id: str
    recipient_id: str
    content: str
    timestamp: datetime
    correlation_id: Optional[str]  # For request-response pairing

class MessageBus:
    async def send(self, message: AgentMessage) -> None:
        """Send async (fire-and-forget) message to an agent."""
        ...
    
    async def request(self, message: AgentMessage, timeout: float) -> AgentMessage:
        """Send sync message and wait for response. Raises TimeoutError."""
        ...
    
    async def subscribe(self, agent_id: str, handler: Callable) -> None:
        """Register a message handler for an agent."""
        ...
```

### 10. ModelRegistry

Tracks available models and their metadata.

```python
class ModelRecord:
    model_name: str
    base_model: Optional[str]
    dataset_ref: Optional[str]
    created_at: datetime
    status: str  # "available" | "pending" | "unavailable"

class ModelRegistry:
    async def register(self, record: ModelRecord) -> None:
        """Register a new model."""
        ...
    
    async def list_models(self) -> list[ModelRecord]:
        """List all registered models."""
        ...
    
    async def get(self, model_name: str) -> Optional[ModelRecord]:
        """Get a model record by name."""
        ...
    
    async def update_status(self, model_name: str, status: str) -> None:
        """Update model availability status."""
        ...
```

## Data Models

### Configuration Schema (YAML)

```yaml
platform:
  name: "my-platform"

ollama:
  base_url: "http://localhost:11434"

memory:
  db_host: "localhost"
  db_port: 5432
  db_name: "platform"
  db_user: "platform"
  db_password: "platform"
  pool_min_size: 2
  pool_max_size: 10
  token_limit: 4096

rag:
  embedding_model: "all-MiniLM-L6-v2"
  vector_db_path: "./data/chroma"
  top_k: 5
  similarity_threshold: 0.7

web:
  timeout: 10.0
  rate_limit: 1.0  # requests per second
  search_api_key: null

training:
  output_dir: "./models"
  default_config:
    learning_rate: 0.00002
    epochs: 3
    batch_size: 4
    lora_rank: 16

agents:
  - agent_id: "researcher"
    role: "research"
    system_prompt: "You are a research assistant..."
    model: "llama3"
    tools: ["web", "rag"]
    inference_params:
      temperature: 0.7
      top_p: 0.9
      max_tokens: 2048
    timeout: 30.0
    max_retries: 3

workflows:
  - name: "research-and-summarize"
    steps:
      - agent_id: "researcher"
        pattern: "sequential"
      - agent_id: "summarizer"
        pattern: "sequential"
```

### Database Schema (PostgreSQL)

```sql
CREATE TYPE memory_role AS ENUM ('user', 'assistant', 'system');
CREATE TYPE memory_type AS ENUM ('short_term', 'long_term');
CREATE TYPE model_status AS ENUM ('available', 'pending', 'unavailable');

CREATE TABLE memory_entries (
    id SERIAL PRIMARY KEY,
    agent_id VARCHAR(255) NOT NULL,
    session_id VARCHAR(255) NOT NULL,
    role memory_role NOT NULL,
    content TEXT NOT NULL,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    memory_type memory_type NOT NULL,
    token_count INTEGER NOT NULL
);

CREATE INDEX idx_memory_agent_session ON memory_entries(agent_id, session_id);
CREATE INDEX idx_memory_agent ON memory_entries(agent_id);

CREATE TABLE model_registry (
    model_name VARCHAR(255) PRIMARY KEY,
    base_model VARCHAR(255),
    dataset_ref VARCHAR(512),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    status model_status NOT NULL DEFAULT 'pending'
);

CREATE TABLE training_jobs (
    job_id VARCHAR(255) PRIMARY KEY,
    base_model VARCHAR(255) NOT NULL,
    dataset_path VARCHAR(512) NOT NULL,
    config_json JSONB NOT NULL,
    status VARCHAR(50) NOT NULL,
    progress_json JSONB,
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);
```

### JSONL Training Dataset Format

Each line is a JSON object with prompt-completion pairs:

```json
{"prompt": "What is the capital of France?", "completion": "The capital of France is Paris."}
{"prompt": "Explain photosynthesis.", "completion": "Photosynthesis is the process by which plants..."}
```

### ChromaDB Collection Schema

The RAG Engine stores document chunks in a ChromaDB collection:

- **Collection name**: `"documents"`
- **Document**: The chunk text content
- **Metadata**: `{ "file_name": str, "page_number": int, "chunk_index": int, "file_path": str }`
- **Embedding**: Generated by the configured sentence-transformer model


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Configuration round-trip

*For any* valid platform configuration (containing agents, ollama settings, RAG config, memory settings, and training parameters), serializing it to YAML and loading it back via ConfigLoader should produce an equivalent PlatformConfig object with all fields preserved.

**Validates: Requirements 1.1, 8.1, 6.8**

### Property 2: Task routing correctness

*For any* task with a defined type and any set of agents with distinct role definitions, the Orchestrator should route the task to the agent whose role matches the task type, and never to an agent with a non-matching role.

**Validates: Requirements 1.2**

### Property 3: Workflow pattern execution preserves data flow

*For any* workflow containing sequential steps, the output of step i should be passed as input to step i+1, and the final result should reflect the processing of all steps in order. For parallel steps, all branches should execute and their results should be collected. For conditional steps, only branches whose conditions evaluate to true should execute.

**Validates: Requirements 1.3, 1.4**

### Property 4: Parallel result aggregation produces valid merge

*For any* set of results from parallel agent executions, the aggregation function should produce a single output that contains information from all input results, with conflicts resolved deterministically by agent priority.

**Validates: Requirements 1.5**

### Property 5: Retry exhaustion reports failure

*For any* configurable timeout and max retry count, when an agent consistently fails to respond, the Orchestrator should attempt exactly max_retries requests before reporting failure. The total number of attempts should equal max_retries + 1 (initial + retries).

**Validates: Requirements 1.6**

### Property 6: Memory persistence round-trip

*For any* MemoryEntry with valid agent_id, session_id, role, content, and memory_type, saving it to the MemoryStore and then loading the history for that agent and session should return an entry with all original fields preserved.

**Validates: Requirements 2.1, 2.5**

### Property 7: Memory agent isolation

*For any* two distinct agent identifiers and any set of memory entries stored for both agents, loading history for one agent should return only entries belonging to that agent and never entries belonging to the other.

**Validates: Requirements 2.2**

### Property 8: Memory type filtering

*For any* agent with both short-term and long-term memory entries, querying by memory type should return only entries matching the requested type, and the union of both types should equal the full history.

**Validates: Requirements 2.3**

### Property 9: Memory summarization respects token limit

*For any* token limit and conversation history whose total token count exceeds that limit, after summarization the total token count of the remaining entries should be less than or equal to the configured limit.

**Validates: Requirements 2.4**

### Property 10: Memory deletion completeness

*For any* agent_id with stored memory entries, after calling delete_agent_memory, loading history for that agent should return an empty list, while entries for other agents remain unaffected.

**Validates: Requirements 2.6**

### Property 11: Document ingestion produces stored chunks

*For any* document in a supported format (PDF, Markdown, plain text, HTML) with non-empty content, ingesting it should produce at least one chunk stored in the vector database, and each chunk should have a non-empty embedding vector.

**Validates: Requirements 3.1, 3.2**

### Property 12: Retrieval returns ordered, bounded results with metadata

*For any* query against an indexed document collection, the retrieved chunks should be ordered by descending similarity score, the count should be at most top_k, and each chunk should include file_name, page_number, and chunk_index metadata.

**Validates: Requirements 3.3, 3.5**

### Property 13: Prompt augmentation includes retrieved content

*For any* query that has relevant documents above the similarity threshold, the augmented prompt returned by augment_prompt should contain the text content of each retrieved chunk.

**Validates: Requirements 3.4**

### Property 14: Document deletion removes all embeddings

*For any* ingested document, after calling delete_document, querying for content from that document should return no matching chunks, while chunks from other documents remain intact.

**Validates: Requirements 3.7**

### Property 15: Inference request includes configured parameters

*For any* valid InferenceParams (temperature, top_p, max_tokens), the request payload constructed by OllamaConnector should contain all specified parameter values exactly as configured.

**Validates: Requirements 4.2**

### Property 16: HTML extraction removes boilerplate elements

*For any* HTML document containing script, style, nav, and ad-related elements alongside meaningful paragraph content, the extracted text should contain the paragraph content and should not contain content from script, style, or nav elements.

**Validates: Requirements 5.3**

### Property 17: Web error messages include status code and URL

*For any* URL and HTTP error status code (4xx or 5xx), the error message returned by WebBrowserTool should contain both the numeric status code and the original URL string.

**Validates: Requirements 5.4**

### Property 18: Dataset validation correctness

*For any* valid JSONL dataset where every line contains both "prompt" and "completion" string fields, validation should return no errors. For any JSONL dataset with at least one malformed line (missing fields, invalid JSON), validation should return at least one error describing the issue.

**Validates: Requirements 6.1, 6.2**

### Property 19: Training progress contains required metrics

*For any* training job in "training" status, the progress report should contain non-null values for current_epoch, training_loss, and estimated_time_remaining.

**Validates: Requirements 6.4**

### Property 20: Modelfile generation correctness

*For any* model name, GGUF file path, and base model name, the generated Ollama Modelfile should contain a FROM directive referencing the GGUF path and should be parseable as a valid Modelfile.

**Validates: Requirements 6.6**

### Property 21: Model registry records contain required fields

*For any* model registered by the Training Pipeline, the ModelRecord should contain non-null model_name, base_model, dataset_ref, and created_at fields.

**Validates: Requirements 6.9**

### Property 22: Message delivery with sender and timestamp

*For any* message sent from one agent to another via the MessageBus, the delivered message should contain the original content, the sender's agent_id, and a non-null timestamp.

**Validates: Requirements 7.1, 7.2**

### Property 23: Synchronous request-response pairing

*For any* synchronous message exchange between two agents, the response message should have a correlation_id matching the original request's correlation_id, ensuring correct request-response pairing.

**Validates: Requirements 7.3**

### Property 24: Synchronous message timeout enforcement

*For any* configurable timeout value, when a synchronous message recipient does not respond within the timeout period, the MessageBus should raise a TimeoutError. The error should occur no earlier than the timeout duration.

**Validates: Requirements 7.4**

### Property 25: Configuration validation catches all errors

*For any* configuration with one or more invalid fields (missing required sections, invalid types, out-of-range values), the validator should return at least one error message, and no platform components should be initialized.

**Validates: Requirements 8.2**


## Deployment (Docker Compose)

The platform is deployed as a set of containers managed by Docker Compose, suitable for Docker Desktop.

### Dockerfile (Platform Application)

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "-m", "platform.main"]
```

### Docker Compose Configuration

```yaml
version: "3.9"

services:
  platform:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - ./config.yaml:/app/config.yaml
      - ./data:/app/data
      - model-cache:/app/models
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
      - POSTGRES_HOST=postgres
      - POSTGRES_PORT=5432
      - POSTGRES_DB=platform
      - POSTGRES_USER=platform
      - POSTGRES_PASSWORD=platform
      - CHROMA_HOST=chromadb
      - CHROMA_PORT=8001
    depends_on:
      postgres:
        condition: service_healthy
      chromadb:
        condition: service_started
      ollama:
        condition: service_started

  postgres:
    image: postgres:16-alpine
    ports:
      - "5432:5432"
    environment:
      - POSTGRES_DB=platform
      - POSTGRES_USER=platform
      - POSTGRES_PASSWORD=platform
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U platform -d platform"]
      interval: 5s
      timeout: 5s
      retries: 5

  chromadb:
    image: chromadb/chroma:latest
    ports:
      - "8001:8000"
    volumes:
      - chromadata:/chroma/chroma

  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama-models:/root/.ollama

volumes:
  pgdata:
  chromadata:
  ollama-models:
  model-cache:
```

### Container Responsibilities

| Service | Image | Purpose |
|---------|-------|---------|
| `platform` | Custom (Dockerfile) | Runs the multi-agent orchestration platform |
| `postgres` | `postgres:16-alpine` | Stores memory entries, model registry, and training jobs |
| `chromadb` | `chromadb/chroma` | Vector database for RAG document embeddings |
| `ollama` | `ollama/ollama` | Hosts local LLMs for inference |

### Startup Order

1. PostgreSQL starts and passes health check (`pg_isready`)
2. ChromaDB and Ollama start (no health dependency needed — the platform retries connections)
3. Platform starts, connects to all services, validates config, and initializes agents


## Error Handling

### Error Categories

| Category | Source | Handling Strategy |
|----------|--------|-------------------|
| Configuration errors | ConfigLoader | Fail fast with descriptive message listing all validation errors. Exit before initializing components. |
| Ollama connection errors | OllamaConnector | Return descriptive error with endpoint URL. Agents surface the error to the Orchestrator. |
| Agent timeout | Orchestrator | Retry up to max_retries. If exhausted, mark task as failed and propagate error upstream. |
| Message timeout | MessageBus | Raise TimeoutError for synchronous requests. Async messages are fire-and-forget (no error on no response). |
| RAG ingestion errors | RAGEngine | Return error with file path and format details. Skip the document, don't halt the platform. |
| Training failures | TrainingPipeline | Set job status to "failed", log error details, notify user. Don't affect running agents. |
| Web request failures | WebBrowserTool | Return error with HTTP status code and URL. Agent decides how to proceed. |
| Memory store errors | MemoryStore | Log error, attempt recovery. If PostgreSQL connection is lost, attempt reconnection via pool. If unrecoverable, disable memory for affected agent. |
| Dataset validation errors | TrainingPipeline | Return all errors (line numbers, descriptions) before starting training. Never start training with invalid data. |

### Error Propagation

```mermaid
graph TD
    A[Component Error] --> B{Retryable?}
    B -->|Yes| C[Retry with backoff]
    C --> D{Max retries?}
    D -->|No| C
    D -->|Yes| E[Report failure]
    B -->|No| E
    E --> F[Log error details]
    F --> G[Notify caller]
```

- All errors are logged with timestamp, component name, and error details
- Retryable errors (network, timeout) use exponential backoff
- Non-retryable errors (validation, format) fail immediately with descriptive messages
- Component failures are isolated — one agent's failure doesn't crash the platform

## Testing Strategy

### Dual Testing Approach

The platform uses both unit tests and property-based tests for comprehensive coverage:

- **Unit tests** verify specific examples, edge cases, integration points, and error conditions
- **Property-based tests** verify universal properties across randomly generated inputs
- Together they provide both concrete bug detection and general correctness guarantees

### Property-Based Testing Configuration

- **Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (Python's standard PBT library)
- **Minimum iterations**: 100 per property test (configured via `@settings(max_examples=100)`)
- **Each property test** references its design document property with a tag comment:
  ```python
  # Feature: multi-agent-ollama-platform, Property 1: Configuration round-trip
  ```
- **Each correctness property** is implemented by a single property-based test function
- **Custom strategies** (Hypothesis `@composite`) for generating:
  - Valid/invalid PlatformConfig objects
  - MemoryEntry instances with random agent/session IDs
  - JSONL datasets with random prompt-completion pairs
  - HTML documents with mixed content and boilerplate
  - AgentMessage instances with random sender/recipient pairs
  - WorkflowStep sequences with mixed execution patterns

### Unit Test Coverage

Unit tests focus on areas not covered by property tests:

- **Edge cases**: Empty configs, zero-length documents, boundary token limits, empty JSONL files
- **Integration points**: Ollama API mocking (connection success/failure), ChromaDB operations, PostgreSQL transactions (via asyncpg)
- **Error conditions**: Missing config file, invalid YAML syntax, unreachable Ollama, training job failures
- **Specific examples**: Known good/bad configurations, specific HTML parsing scenarios, specific workflow patterns
- **Async behavior**: Verifying non-blocking execution, parallel agent coordination timing

### Test Organization

```
tests/
├── unit/
│   ├── test_config_loader.py
│   ├── test_orchestrator.py
│   ├── test_memory_store.py
│   ├── test_rag_engine.py
│   ├── test_ollama_connector.py
│   ├── test_web_browser.py
│   ├── test_training_pipeline.py
│   ├── test_message_bus.py
│   └── test_model_registry.py
├── property/
│   ├── test_config_properties.py       # Properties 1, 25
│   ├── test_orchestrator_properties.py # Properties 2, 3, 4, 5
│   ├── test_memory_properties.py       # Properties 6, 7, 8, 9, 10
│   ├── test_rag_properties.py          # Properties 11, 12, 13, 14
│   ├── test_ollama_properties.py       # Property 15
│   ├── test_web_properties.py          # Properties 16, 17
│   ├── test_training_properties.py     # Properties 18, 19, 20, 21
│   └── test_message_properties.py      # Properties 22, 23, 24
└── conftest.py                         # Shared fixtures and Hypothesis strategies
```

### Testing Tools

- **pytest** as the test runner
- **hypothesis** for property-based testing
- **pytest-asyncio** for async test support
- **asyncpg** test utilities with a disposable test database (or **testcontainers-python** for spinning up a PostgreSQL container in tests)
- **respx** or **pytest-httpx** for mocking HTTP requests (Ollama API, web fetching)
- **pytest-cov** for coverage reporting

