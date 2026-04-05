-- Session Records: Captures all travel planning session data for AI/ML training
-- Requirements: 21.5

CREATE TABLE IF NOT EXISTS session_records (
    session_id          VARCHAR(64) PRIMARY KEY,
    user_id             VARCHAR(64),
    request_json        JSONB NOT NULL,
    api_interactions_json JSONB DEFAULT '[]',
    agent_outputs_json  JSONB DEFAULT '{}',
    response_json       JSONB NOT NULL,
    feedback_rating     SMALLINT CHECK (feedback_rating BETWEEN 1 AND 5),
    feedback_comment    TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    elapsed_seconds     FLOAT NOT NULL DEFAULT 0
);

CREATE INDEX idx_session_records_user_id ON session_records(user_id);
CREATE INDEX idx_session_records_created_at ON session_records(created_at);
CREATE INDEX idx_session_records_feedback ON session_records(feedback_rating) WHERE feedback_rating IS NOT NULL;
