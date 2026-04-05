-- Multi-Agent Ollama Platform: Initial Database Schema
-- Requirements: 2.1 (Memory persistence), 6.9 (Model registry records)

-- Enums
CREATE TYPE memory_role AS ENUM ('user', 'assistant', 'system');
CREATE TYPE memory_type AS ENUM ('short_term', 'long_term');
CREATE TYPE model_status AS ENUM ('available', 'pending', 'unavailable');

-- Memory entries table for agent conversation history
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

-- Model registry for tracking available models
CREATE TABLE model_registry (
    model_name VARCHAR(255) PRIMARY KEY,
    base_model VARCHAR(255),
    dataset_ref VARCHAR(512),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    status model_status NOT NULL DEFAULT 'pending'
);

-- Training jobs for fine-tuning pipeline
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
