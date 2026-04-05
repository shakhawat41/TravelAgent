"""Unit tests for RAGService (mocked ChromaDB & SentenceTransformer — no downloads required)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from travel_planner.services.rag_service import RAGService, _CHUNK_SIZE, _CHUNK_OVERLAP


# ── Helpers ──────────────────────────────────────────────────────────────

_EMBEDDING_DIM = 384
_FIXED_VECTOR = [0.1] * _EMBEDDING_DIM


def _make_service() -> tuple[RAGService, MagicMock, MagicMock]:
    """Build a RAGService with mocked ChromaDB client and SentenceTransformer."""
    mock_client = MagicMock()
    mock_model = MagicMock()
    # encode returns a numpy array (single vector or batch)
    mock_model.encode = MagicMock(
        side_effect=lambda texts: (
            np.array(_FIXED_VECTOR)
            if isinstance(texts, str)
            else np.array([_FIXED_VECTOR] * len(texts))
        )
    )

    svc = RAGService.__new__(RAGService)
    svc._client = mock_client
    svc._model = mock_model
    return svc, mock_client, mock_model


@pytest.fixture
def rag_setup():
    return _make_service()


# ── _chunk_text ──────────────────────────────────────────────────────────

class TestChunkText:
    def test_empty_string_returns_empty(self):
        assert RAGService._chunk_text("") == []

    def test_short_text_single_chunk(self):
        text = "Hello world"
        chunks = RAGService._chunk_text(text)
        assert chunks == [text]

    def test_exact_chunk_size(self):
        text = "a" * _CHUNK_SIZE
        chunks = RAGService._chunk_text(text)
        # The overlap causes a second pass: start moves to CHUNK_SIZE - OVERLAP
        # which is still < len(text), producing a small trailing chunk.
        assert len(chunks) == 2
        assert chunks[0] == text
        assert len(chunks[1]) == _CHUNK_OVERLAP

    def test_overlap_produces_correct_chunks(self):
        # Text slightly longer than one chunk
        text = "a" * (_CHUNK_SIZE + 100)
        chunks = RAGService._chunk_text(text)
        assert len(chunks) == 2
        # First chunk is full size
        assert len(chunks[0]) == _CHUNK_SIZE
        # Second chunk starts at CHUNK_SIZE - OVERLAP
        expected_start = _CHUNK_SIZE - _CHUNK_OVERLAP
        assert chunks[1] == text[expected_start:]

    def test_chunks_cover_full_text(self):
        text = "x" * 1200
        chunks = RAGService._chunk_text(text)
        # Reconstruct: first chunk fully, then only the non-overlapping part of each subsequent chunk
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            new_part = chunk[_CHUNK_OVERLAP:]
            reconstructed += new_part
        assert len(reconstructed) >= len(text)


# ── retrieve_context ─────────────────────────────────────────────────────

class TestRetrieveContext:
    def test_returns_results(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.query.return_value = {
            "ids": [["id1", "id2"]],
            "documents": [["doc one", "doc two"]],
            "metadatas": [[{"city": "Toronto"}, {"city": "Dubai"}]],
            "distances": [[0.1, 0.3]],
        }

        results = svc.retrieve_context("best food", "city_food_costs")

        assert len(results) == 2
        assert results[0]["id"] == "id1"
        assert results[0]["content"] == "doc one"
        assert results[0]["metadata"] == {"city": "Toronto"}
        assert results[0]["distance"] == 0.1

    def test_city_filter_passed_as_where(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
        }

        svc.retrieve_context("tips", "city_tips", city_filter="Dubai", k=3)

        mock_collection.query.assert_called_once()
        call_kwargs = mock_collection.query.call_args[1]
        assert call_kwargs["where"] == {"city": "Dubai"}
        assert call_kwargs["n_results"] == 3

    def test_no_city_filter_passes_none(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
        }

        svc.retrieve_context("tips", "city_tips")

        call_kwargs = mock_collection.query.call_args[1]
        assert call_kwargs["where"] is None

    def test_returns_empty_on_chromadb_error(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_client.get_or_create_collection.side_effect = Exception("ChromaDB down")

        results = svc.retrieve_context("query", "collection")
        assert results == []

    def test_handles_missing_distances(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.query.return_value = {
            "ids": [["id1"]],
            "documents": [["doc"]],
            "metadatas": [[{"city": "Toronto"}]],
        }

        results = svc.retrieve_context("query", "col")
        assert len(results) == 1
        assert results[0]["distance"] is None


# ── ingest ───────────────────────────────────────────────────────────────

class TestIngest:
    def test_ingests_documents_and_returns_chunk_count(self, rag_setup):
        svc, mock_client, mock_model = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        docs = [
            {"content": "Short doc", "metadata": {"city": "Toronto", "category": "tips"}},
        ]
        count = svc.ingest(docs, "city_tips")

        assert count == 1  # short text → 1 chunk
        mock_collection.add.assert_called_once()
        call_kwargs = mock_collection.add.call_args[1]
        assert len(call_kwargs["ids"]) == 1
        assert call_kwargs["documents"] == ["Short doc"]
        assert call_kwargs["metadatas"][0]["city"] == "Toronto"
        assert call_kwargs["metadatas"][0]["chunk_index"] == 0

    def test_ingest_multiple_docs(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        docs = [
            {"content": "Doc one", "metadata": {"city": "Toronto"}},
            {"content": "Doc two", "metadata": {"city": "Dubai"}},
        ]
        count = svc.ingest(docs, "col")
        assert count == 2

    def test_ingest_long_doc_produces_multiple_chunks(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        long_content = "x" * 1200
        docs = [{"content": long_content, "metadata": {"city": "Dhaka"}}]
        count = svc.ingest(docs, "col")

        expected_chunks = len(RAGService._chunk_text(long_content))
        assert count == expected_chunks
        assert count > 1

    def test_ingest_empty_list_returns_zero(self, rag_setup):
        svc, mock_client, _ = rag_setup
        assert svc.ingest([], "col") == 0

    def test_ingest_empty_content_returns_zero(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        docs = [{"content": "", "metadata": {}}]
        count = svc.ingest(docs, "col")
        assert count == 0

    def test_ingest_returns_zero_on_chromadb_error(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_client.get_or_create_collection.side_effect = Exception("ChromaDB down")

        count = svc.ingest([{"content": "data", "metadata": {}}], "col")
        assert count == 0


# ── update_document ──────────────────────────────────────────────────────

class TestUpdateDocument:
    def test_deletes_old_chunks_and_reingests(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.get.return_value = {
            "ids": ["toronto_tips_0", "toronto_tips_1", "dubai_food_0"],
        }

        count = svc.update_document(
            doc_id_prefix="toronto_tips",
            content="Updated tips for Toronto",
            metadata={"city": "Toronto", "category": "tips"},
            collection_name="city_tips",
        )

        # Should have deleted the two matching IDs
        mock_collection.delete.assert_called_once_with(
            ids=["toronto_tips_0", "toronto_tips_1"]
        )
        # Should have re-ingested (1 chunk for short content)
        assert count == 1

    def test_no_matching_ids_skips_delete(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.get.return_value = {"ids": ["other_0"]}

        count = svc.update_document("nonexistent", "new content", {}, "col")

        mock_collection.delete.assert_not_called()
        assert count == 1

    def test_returns_zero_on_chromadb_error(self, rag_setup):
        svc, mock_client, _ = rag_setup
        mock_client.get_or_create_collection.side_effect = Exception("ChromaDB down")

        count = svc.update_document("prefix", "content", {}, "col")
        assert count == 0


# ── Constructor ──────────────────────────────────────────────────────────

class TestConstructor:
    @patch("travel_planner.services.rag_service.SentenceTransformer")
    def test_constructor_stores_client_and_model(self, mock_st_cls):
        mock_model_instance = MagicMock()
        mock_st_cls.return_value = mock_model_instance
        mock_chroma = MagicMock()

        svc = RAGService(mock_chroma, model_name="test-model")

        assert svc._client is mock_chroma
        assert svc._model is mock_model_instance
        mock_st_cls.assert_called_once_with("test-model")

    @patch("travel_planner.services.rag_service.SentenceTransformer")
    def test_default_model_name(self, mock_st_cls):
        mock_st_cls.return_value = MagicMock()
        RAGService(MagicMock())
        mock_st_cls.assert_called_once_with("all-MiniLM-L6-v2")
