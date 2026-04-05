"""Unit tests for TrainingPipeline."""

import json
import os
import tempfile
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from platform.models import (
    ModelRecord,
    ModelStatus,
    TrainingConfig,
    TrainingJob,
    TrainingJobStatus,
    TrainingProgress,
)
from platform.training_pipeline import TrainingPipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pool() -> tuple[MagicMock, AsyncMock]:
    """Create a mock asyncpg pool with an acquire context manager."""
    pool = MagicMock()
    conn = AsyncMock()
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = ctx
    return pool, conn


def _make_registry() -> MagicMock:
    registry = MagicMock()
    registry.register = AsyncMock()
    return registry


def _make_pipeline() -> tuple[TrainingPipeline, MagicMock, AsyncMock, MagicMock]:
    pool, conn = _make_pool()
    registry = _make_registry()
    pipeline = TrainingPipeline(pool, registry)
    return pipeline, pool, conn, registry


def _write_jsonl(lines: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for obj in lines:
            fh.write(json.dumps(obj) + "\n")


# ---------------------------------------------------------------------------
# Tests — validate_dataset
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_validate_dataset_valid():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": "Hello", "completion": "Hi"}) + "\n")
        f.write(json.dumps({"prompt": "Q?", "completion": "A."}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert errors == []
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_file_not_found():
    pipeline, *_ = _make_pipeline()
    errors = await pipeline.validate_dataset("/nonexistent/path.jsonl")
    assert len(errors) == 1
    assert "not found" in errors[0].lower()


@pytest.mark.asyncio
async def test_validate_dataset_invalid_json():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("not valid json\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "Line 1" in errors[0]
        assert "invalid JSON" in errors[0]
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_missing_prompt():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"completion": "answer"}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "prompt" in errors[0].lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_missing_completion():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": "question"}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "completion" in errors[0].lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_wrong_type_prompt():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": 123, "completion": "ok"}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "string" in errors[0].lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_wrong_type_completion():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": "q", "completion": ["a"]}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "string" in errors[0].lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_not_object():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write('"just a string"\n')
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 1
        assert "object" in errors[0].lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_blank_lines_skipped():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": "a", "completion": "b"}) + "\n")
        f.write("\n")
        f.write(json.dumps({"prompt": "c", "completion": "d"}) + "\n")
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert errors == []
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_validate_dataset_multiple_errors():
    pipeline, *_ = _make_pipeline()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("bad json\n")
        f.write(json.dumps({"prompt": "ok"}) + "\n")  # missing completion
        path = f.name
    try:
        errors = await pipeline.validate_dataset(path)
        assert len(errors) == 2
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# Tests — start_training
# ---------------------------------------------------------------------------


def _make_job(dataset_path: str = "/tmp/train.jsonl") -> TrainingJob:
    return TrainingJob(
        job_id="job-001",
        base_model="llama3",
        dataset_path=dataset_path,
        config=TrainingConfig(learning_rate=2e-5, epochs=2, batch_size=4, lora_rank=16),
        status=TrainingJobStatus.PENDING,
    )


@pytest.mark.asyncio
async def test_start_training_invalid_dataset():
    pipeline, pool, conn, registry = _make_pipeline()
    job = _make_job(dataset_path="/nonexistent/data.jsonl")

    result = await pipeline.start_training(job)

    assert result == "job-001"
    assert job.status == TrainingJobStatus.FAILED
    assert "validation failed" in (job.error_message or "").lower()


@pytest.mark.asyncio
async def test_start_training_success_simulated():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        _write_jsonl(
            [{"prompt": "Q1", "completion": "A1"}, {"prompt": "Q2", "completion": "A2"}],
            f.name,
        )
        path = f.name

    try:
        job = _make_job(dataset_path=path)
        result = await pipeline.start_training(job)

        assert result == "job-001"
        assert job.status == TrainingJobStatus.COMPLETE
        assert job.completed_at is not None
        # Progress should reflect completed epochs
        progress = await pipeline.get_progress("job-001")
        assert progress.current_epoch == job.config.epochs
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_start_training_saves_job_to_db():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        _write_jsonl([{"prompt": "Q", "completion": "A"}], f.name)
        path = f.name

    try:
        job = _make_job(dataset_path=path)
        await pipeline.start_training(job)

        # _save_job is called multiple times (validating, training, per-epoch, complete)
        assert conn.execute.await_count >= 3
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# Tests — get_progress
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_progress_from_cache():
    pipeline, *_ = _make_pipeline()
    expected = TrainingProgress(
        current_epoch=2, total_epochs=3, training_loss=0.5, estimated_time_remaining=10.0
    )
    pipeline._progress["job-x"] = expected

    result = await pipeline.get_progress("job-x")
    assert result == expected


@pytest.mark.asyncio
async def test_get_progress_unknown_job():
    pipeline, pool, conn, registry = _make_pipeline()
    conn.fetchrow.return_value = None

    result = await pipeline.get_progress("no-such-job")
    assert result == TrainingProgress()


# ---------------------------------------------------------------------------
# Tests — export_gguf
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_export_gguf_job_not_found():
    pipeline, pool, conn, registry = _make_pipeline()
    conn.fetchrow.return_value = None

    with pytest.raises(ValueError, match="not found"):
        await pipeline.export_gguf("missing-job", "/tmp/out.gguf")


@pytest.mark.asyncio
async def test_export_gguf_wrong_status():
    pipeline, pool, conn, registry = _make_pipeline()
    conn.fetchrow.return_value = {
        "job_id": "job-1",
        "base_model": "llama3",
        "dataset_path": "data.jsonl",
        "config_json": json.dumps({"learning_rate": 2e-5, "epochs": 3, "batch_size": 4, "lora_rank": 16}),
        "status": "training",
        "progress_json": "{}",
        "error_message": None,
        "created_at": datetime.now(timezone.utc),
        "completed_at": None,
    }

    with pytest.raises(ValueError, match="status"):
        await pipeline.export_gguf("job-1", "/tmp/out.gguf")


@pytest.mark.asyncio
async def test_export_gguf_success():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "model.gguf")
        conn.fetchrow.return_value = {
            "job_id": "job-done",
            "base_model": "llama3",
            "dataset_path": "data.jsonl",
            "config_json": json.dumps({"learning_rate": 2e-5, "epochs": 3, "batch_size": 4, "lora_rank": 16}),
            "status": "complete",
            "progress_json": "{}",
            "error_message": None,
            "created_at": datetime.now(timezone.utc),
            "completed_at": datetime.now(timezone.utc),
        }

        result = await pipeline.export_gguf("job-done", output_path)

        assert result == output_path
        assert os.path.exists(output_path)


# ---------------------------------------------------------------------------
# Tests — deploy_to_ollama
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deploy_to_ollama_generates_modelfile():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.TemporaryDirectory() as tmpdir:
        gguf_path = os.path.join(tmpdir, "model.gguf")
        with open(gguf_path, "wb") as f:
            f.write(b"fake-gguf")

        await pipeline.deploy_to_ollama("my-model", gguf_path, "llama3")

        modelfile_path = f"{gguf_path}.Modelfile"
        assert os.path.exists(modelfile_path)
        with open(modelfile_path, "r") as f:
            content = f.read()
        assert f"FROM {gguf_path}" in content


@pytest.mark.asyncio
async def test_deploy_to_ollama_registers_model():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.TemporaryDirectory() as tmpdir:
        gguf_path = os.path.join(tmpdir, "model.gguf")
        with open(gguf_path, "wb") as f:
            f.write(b"fake-gguf")

        await pipeline.deploy_to_ollama("my-model", gguf_path, "llama3")

        registry.register.assert_awaited_once()
        record = registry.register.call_args[0][0]
        assert isinstance(record, ModelRecord)
        assert record.model_name == "my-model"
        assert record.base_model == "llama3"
        assert record.status == ModelStatus.AVAILABLE


# ---------------------------------------------------------------------------
# Tests — generate_modelfile (static)
# ---------------------------------------------------------------------------


def test_generate_modelfile_content():
    content = TrainingPipeline.generate_modelfile("/path/to/model.gguf")
    assert content == "FROM /path/to/model.gguf\n"


def test_generate_modelfile_contains_from_directive():
    content = TrainingPipeline.generate_modelfile("custom.gguf")
    lines = content.strip().split("\n")
    assert any(line.startswith("FROM ") for line in lines)


# ---------------------------------------------------------------------------
# Tests — failure handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_training_failure_sets_status_and_logs():
    pipeline, pool, conn, registry = _make_pipeline()
    job = _make_job(dataset_path="/nonexistent.jsonl")

    await pipeline.start_training(job)

    assert job.status == TrainingJobStatus.FAILED
    assert job.error_message is not None
    assert job.completed_at is not None


# ---------------------------------------------------------------------------
# Tests — configurable hyperparameters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_custom_hyperparameters_used():
    pipeline, pool, conn, registry = _make_pipeline()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        _write_jsonl([{"prompt": "Q", "completion": "A"}], f.name)
        path = f.name

    try:
        custom_config = TrainingConfig(
            learning_rate=1e-4, epochs=5, batch_size=8, lora_rank=32
        )
        job = TrainingJob(
            job_id="job-custom",
            base_model="llama3",
            dataset_path=path,
            config=custom_config,
        )
        await pipeline.start_training(job)

        assert job.status == TrainingJobStatus.COMPLETE
        progress = await pipeline.get_progress("job-custom")
        assert progress.current_epoch == 5
        assert progress.total_epochs == 5
    finally:
        os.unlink(path)
