"""Pydantic data models and enums for the Multi-Agent Ollama Platform."""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# --- Enums ---


class ExecutionPattern(str, Enum):
    """Execution pattern for workflow steps."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONDITIONAL = "conditional"


class MemoryRole(str, Enum):
    """Role of a memory entry."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class MemoryType(str, Enum):
    """Type of memory entry."""

    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"


class ModelStatus(str, Enum):
    """Status of a model in the registry."""

    AVAILABLE = "available"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


class TrainingJobStatus(str, Enum):
    """Status of a training job."""

    PENDING = "pending"
    VALIDATING = "validating"
    TRAINING = "training"
    EXPORTING = "exporting"
    COMPLETE = "complete"
    FAILED = "failed"


# --- Configuration Models ---


class InferenceParams(BaseModel):
    """Parameters for LLM inference requests."""

    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048


class AgentConfig(BaseModel):
    """Configuration for a single agent."""

    agent_id: str
    role: str
    system_prompt: str
    model: str
    tools: list[str] = Field(default_factory=list)
    inference_params: InferenceParams = Field(default_factory=InferenceParams)
    timeout: float = 30.0
    max_retries: int = 3


class OllamaConfig(BaseModel):
    """Configuration for the Ollama connection."""

    base_url: str = "http://localhost:11434"


class RAGConfig(BaseModel):
    """Configuration for the RAG engine."""

    embedding_model: str = "all-MiniLM-L6-v2"
    vector_db_path: str = "./data/chroma"
    top_k: int = 5
    similarity_threshold: float = 0.7


class MemoryConfig(BaseModel):
    """Configuration for the memory store (PostgreSQL)."""

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "platform"
    db_user: str = "platform"
    db_password: str = "platform"
    pool_min_size: int = 2
    pool_max_size: int = 10
    token_limit: int = 4096


class TrainingConfig(BaseModel):
    """Configuration for model training hyperparameters."""

    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 4
    lora_rank: int = 16


class WebConfig(BaseModel):
    """Configuration for the web browser tool."""

    timeout: float = 10.0
    rate_limit: float = 1.0
    search_api_key: Optional[str] = None


class PlatformConfig(BaseModel):
    """Top-level platform configuration loaded from YAML."""

    agents: list[AgentConfig] = Field(default_factory=list)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    web: WebConfig = Field(default_factory=WebConfig)


# --- Data Models ---


class MemoryEntry(BaseModel):
    """A single memory entry in the conversation history."""

    agent_id: str
    session_id: str
    role: MemoryRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    memory_type: MemoryType
    token_count: int = 0


class ChunkMetadata(BaseModel):
    """Metadata associated with a document chunk."""

    file_name: str
    page_number: int = 0
    chunk_index: int = 0
    file_path: str = ""


class DocumentChunk(BaseModel):
    """A chunk of a document with its embedding and metadata."""

    content: str
    metadata: ChunkMetadata
    embedding: Optional[list[float]] = None


class SearchResult(BaseModel):
    """A web search result."""

    title: str
    url: str
    snippet: str


class AgentMessage(BaseModel):
    """A message exchanged between agents via the message bus."""

    sender_id: str
    recipient_id: str
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: Optional[str] = None


class ModelRecord(BaseModel):
    """A record of a model in the model registry."""

    model_name: str
    base_model: Optional[str] = None
    dataset_ref: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: ModelStatus = ModelStatus.PENDING


class TrainingProgress(BaseModel):
    """Progress metrics for a training job."""

    current_epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    training_loss: Optional[float] = None
    estimated_time_remaining: Optional[float] = None


class TrainingJob(BaseModel):
    """A model fine-tuning job."""

    job_id: str
    base_model: str
    dataset_path: str
    config: TrainingConfig = Field(default_factory=TrainingConfig)
    status: TrainingJobStatus = TrainingJobStatus.PENDING
    progress: TrainingProgress = Field(default_factory=TrainingProgress)
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None


class WorkflowStep(BaseModel):
    """A single step in a workflow definition."""

    agent_id: str
    pattern: ExecutionPattern
    condition: Optional[str] = None
    timeout: float = 30.0
    max_retries: int = 3


class Task(BaseModel):
    """A task submitted to the orchestrator."""

    task_id: str
    task_type: str
    content: str
    metadata: dict = Field(default_factory=dict)


class TaskResult(BaseModel):
    """The result of a completed task."""

    task_id: str
    status: str
    result: Optional[str] = None
    error: Optional[str] = None
    metadata: dict = Field(default_factory=dict)
