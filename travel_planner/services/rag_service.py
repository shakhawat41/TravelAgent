"""ChromaDB-backed RAG service with graceful failure handling."""

import logging
import uuid
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Chunking defaults
_CHUNK_SIZE = 500
_CHUNK_OVERLAP = 50


class RAGService:
    """Vector-store retrieval service wrapping ChromaDB and SentenceTransformer.

    All operations handle ChromaDB errors gracefully — the system continues
    to work without RAG context when ChromaDB is unavailable.
    """

    def __init__(
        self,
        chroma_client: chromadb.ClientAPI,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._client = chroma_client
        self._model = SentenceTransformer(model_name)

    # ── Public API ───────────────────────────────────────────────────────

    def retrieve_context(
        self,
        query: str,
        collection_name: str,
        city_filter: Optional[str] = None,
        k: int = 5,
    ) -> list[dict]:
        """Return top-*k* chunks matching *query*, optionally filtered by city."""
        try:
            collection = self._client.get_or_create_collection(collection_name)
            query_embedding = self._model.encode(query).tolist()

            where_filter: Optional[dict] = None
            if city_filter is not None:
                where_filter = {"city": city_filter}

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_filter,
            )

            # Flatten ChromaDB's nested list structure into a simple list of dicts
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0] if results.get("distances") else [None] * len(documents)

            return [
                {
                    "id": ids[i],
                    "content": documents[i],
                    "metadata": metadatas[i] if metadatas[i] else {},
                    "distance": distances[i],
                }
                for i in range(len(documents))
            ]
        except Exception as exc:
            logger.warning("RAG retrieve_context failed: %s", exc)
            return []

    def ingest(
        self,
        documents: list[dict],
        collection_name: str,
    ) -> int:
        """Chunk, embed, and store *documents* into *collection_name*.

        Each document must have ``"content"`` (str) and ``"metadata"`` (dict).
        Returns the total number of chunks stored.
        """
        try:
            collection = self._client.get_or_create_collection(collection_name)

            all_chunks: list[str] = []
            all_metadatas: list[dict] = []
            all_ids: list[str] = []

            for doc in documents:
                content = doc["content"]
                metadata = doc.get("metadata", {})
                chunks = self._chunk_text(content)

                for idx, chunk in enumerate(chunks):
                    chunk_id = f"{uuid.uuid4().hex[:12]}_{idx}"
                    all_chunks.append(chunk)
                    all_metadatas.append({**metadata, "chunk_index": idx})
                    all_ids.append(chunk_id)

            if not all_chunks:
                return 0

            embeddings = self._model.encode(all_chunks).tolist()

            collection.add(
                ids=all_ids,
                documents=all_chunks,
                embeddings=embeddings,
                metadatas=all_metadatas,
            )
            return len(all_chunks)
        except Exception as exc:
            logger.warning("RAG ingest failed: %s", exc)
            return 0

    def update_document(
        self,
        doc_id_prefix: str,
        content: str,
        metadata: dict,
        collection_name: str,
    ) -> int:
        """Delete existing chunks matching *doc_id_prefix*, then re-ingest.

        Returns the number of new chunks stored.
        """
        try:
            collection = self._client.get_or_create_collection(collection_name)

            # Fetch all IDs in the collection and delete those matching the prefix
            existing = collection.get()
            ids_to_delete = [
                eid for eid in existing["ids"] if eid.startswith(doc_id_prefix)
            ]
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)

            # Re-ingest as a single document
            return self.ingest(
                documents=[{"content": content, "metadata": metadata}],
                collection_name=collection_name,
            )
        except Exception as exc:
            logger.warning("RAG update_document failed: %s", exc)
            return 0

    # ── Internal helpers ─────────────────────────────────────────────────

    @staticmethod
    def _chunk_text(text: str) -> list[str]:
        """Split *text* into chunks of up to *_CHUNK_SIZE* chars with *_CHUNK_OVERLAP* overlap."""
        if not text:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + _CHUNK_SIZE
            chunks.append(text[start:end])
            start = end - _CHUNK_OVERLAP
        return chunks
