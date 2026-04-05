"""Unit tests for the RAGEngine class."""

import os
import tempfile
import uuid

import chromadb
import pytest
import pytest_asyncio

from platform.rag_engine import RAGEngine


@pytest.fixture
def chroma_client():
    """Create an ephemeral in-memory ChromaDB client for testing."""
    client = chromadb.Client()
    yield client


@pytest_asyncio.fixture
async def rag_engine(chroma_client):
    """Create a RAGEngine with a fresh collection per test."""
    # Use a unique collection name per test to avoid cross-test pollution
    unique_name = f"documents_{uuid.uuid4().hex[:8]}"
    engine = RAGEngine(
        vector_db=chroma_client,
        embedding_model="all-MiniLM-L6-v2",
        top_k=5,
        similarity_threshold=0.0,  # low threshold so results come back in tests
    )
    # Replace the default collection with a unique one
    engine._collection = chroma_client.get_or_create_collection(
        name=unique_name,
        metadata={"hnsw:space": "cosine"},
    )
    yield engine


def _write_temp_file(content: str, suffix: str = ".txt") -> str:
    """Write content to a temporary file and return its path."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


# ------------------------------------------------------------------
# Ingestion tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_plain_text(rag_engine):
    """Ingesting a plain text file should produce at least one chunk."""
    path = _write_temp_file("The quick brown fox jumps over the lazy dog. " * 20)
    try:
        count = await rag_engine.ingest(path)
        assert count > 0
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_ingest_markdown(rag_engine):
    """Ingesting a Markdown file should produce stored chunks."""
    content = "# Heading\n\nSome paragraph text about AI agents.\n" * 15
    path = _write_temp_file(content, suffix=".md")
    try:
        count = await rag_engine.ingest(path)
        assert count > 0
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_ingest_html(rag_engine):
    """Ingesting an HTML file should extract text and produce chunks."""
    paragraphs = "<p>Important content about machine learning.</p>" * 15
    html = (
        "<html><body>"
        "<nav>Navigation</nav>"
        "<script>var x = 1;</script>"
        f"{paragraphs}"
        "</body></html>"
    )
    path = _write_temp_file(html, suffix=".html")
    try:
        count = await rag_engine.ingest(path)
        assert count > 0
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_ingest_empty_file(rag_engine):
    """Ingesting an empty file should return 0 chunks."""
    path = _write_temp_file("")
    try:
        count = await rag_engine.ingest(path)
        assert count == 0
    finally:
        os.unlink(path)


# ------------------------------------------------------------------
# Retrieval tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieve_returns_results(rag_engine):
    """Retrieving after ingestion should return relevant chunks."""
    path = _write_temp_file(
        "Python is a programming language used for data science and AI. " * 20
    )
    try:
        await rag_engine.ingest(path)
        results = await rag_engine.retrieve("programming language")
        assert len(results) > 0
        assert all(r.content for r in results)
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_retrieve_includes_metadata(rag_engine):
    """Retrieved chunks should include file_name and chunk_index metadata."""
    path = _write_temp_file("Metadata test content. " * 30)
    try:
        await rag_engine.ingest(path)
        results = await rag_engine.retrieve("metadata test")
        assert len(results) > 0
        for chunk in results:
            assert chunk.metadata.file_name != ""
            assert chunk.metadata.file_path != ""
            assert chunk.metadata.chunk_index >= 0
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_retrieve_respects_top_k(rag_engine):
    """Retrieve should return at most top_k results."""
    path = _write_temp_file("Chunk content for top-k test. " * 100)
    try:
        await rag_engine.ingest(path)
        results = await rag_engine.retrieve("chunk content", top_k=2)
        assert len(results) <= 2
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_retrieve_empty_collection(rag_engine):
    """Retrieving from an empty collection should return an empty list."""
    results = await rag_engine.retrieve("anything")
    assert results == []


# ------------------------------------------------------------------
# Augment prompt tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_augment_prompt_with_context(rag_engine):
    """augment_prompt should include retrieved context in the output."""
    path = _write_temp_file("Neural networks are used in deep learning. " * 20)
    try:
        await rag_engine.ingest(path)
        prompt = await rag_engine.augment_prompt(
            "What are neural networks?", "You are a helpful assistant."
        )
        assert "You are a helpful assistant." in prompt
        assert "What are neural networks?" in prompt
        assert "neural networks" in prompt.lower()
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_augment_prompt_no_context(rag_engine):
    """augment_prompt with no relevant docs should indicate no context found."""
    # Use a high similarity threshold engine with a fresh empty collection
    client = chromadb.Client()
    engine = RAGEngine(
        vector_db=client,
        embedding_model="all-MiniLM-L6-v2",
        top_k=5,
        similarity_threshold=0.99,
    )
    unique_name = f"empty_{uuid.uuid4().hex[:8]}"
    engine._collection = client.get_or_create_collection(
        name=unique_name,
        metadata={"hnsw:space": "cosine"},
    )
    prompt = await engine.augment_prompt(
        "random query", "You are a helpful assistant."
    )
    assert "No relevant context was found" in prompt
    assert "You are a helpful assistant." in prompt


# ------------------------------------------------------------------
# Delete / Update tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_document(rag_engine):
    """delete_document should remove all chunks for that file."""
    path = _write_temp_file("Content to be deleted. " * 30)
    try:
        await rag_engine.ingest(path)
        # Verify chunks exist
        results = await rag_engine.retrieve("content deleted")
        assert len(results) > 0

        await rag_engine.delete_document(path)

        # Verify chunks are gone
        results = await rag_engine.retrieve("content deleted")
        assert len(results) == 0
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_update_document(rag_engine):
    """update_document should replace old chunks with new ones."""
    path = _write_temp_file("Original content about cats. " * 20)
    try:
        count1 = await rag_engine.ingest(path)
        assert count1 > 0

        # Overwrite file with new content
        with open(path, "w", encoding="utf-8") as f:
            f.write("Updated content about dogs. " * 20)

        count2 = await rag_engine.update_document(path)
        assert count2 > 0

        results = await rag_engine.retrieve("dogs")
        assert len(results) > 0
        assert any("dogs" in r.content.lower() for r in results)
    finally:
        os.unlink(path)
