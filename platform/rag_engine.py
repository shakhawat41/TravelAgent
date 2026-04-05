"""RAG Engine for document ingestion, embedding, and semantic retrieval."""

import os
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

from platform.models import ChunkMetadata, DocumentChunk


class RAGEngine:
    """Retrieval Augmented Generation engine using ChromaDB and sentence-transformers."""

    COLLECTION_NAME = "documents"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50

    def __init__(
        self,
        vector_db: chromadb.ClientAPI,
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        similarity_threshold: float = 0.7,
    ):
        self._client = vector_db
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._model = SentenceTransformer(embedding_model)
        self._top_k = top_k
        self._similarity_threshold = similarity_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ingest(self, file_path: str) -> int:
        """Ingest a document (PDF, MD, TXT, HTML). Returns chunk count."""
        text = self._read_file(file_path)
        if not text.strip():
            return 0

        file_name = os.path.basename(file_path)
        chunks = self._split_into_chunks(text)

        # Generate embeddings for all chunks at once
        embeddings = self._model.encode([c for c in chunks]).tolist()

        ids = []
        documents = []
        metadatas = []
        embedding_list = []

        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{file_path}::chunk_{idx}"
            ids.append(chunk_id)
            documents.append(chunk_text)
            metadatas.append({
                "file_name": file_name,
                "page_number": 0,
                "chunk_index": idx,
                "file_path": file_path,
            })
            embedding_list.append(embedding)

        if ids:
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embedding_list,
            )

        return len(ids)

    async def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[DocumentChunk]:
        """Retrieve top-k relevant chunks for a query."""
        k = top_k if top_k is not None else self._top_k

        query_embedding = self._model.encode([query]).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        chunks: list[DocumentChunk] = []
        if not results["ids"] or not results["ids"][0]:
            return chunks

        for i, doc_id in enumerate(results["ids"][0]):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity: similarity = 1 - (distance / 2)
            distance = results["distances"][0][i] if results["distances"] else 0.0
            similarity = 1.0 - (distance / 2.0)

            if similarity < self._similarity_threshold:
                continue

            meta = results["metadatas"][0][i]
            content = results["documents"][0][i]
            emb = None
            try:
                emb_data = results.get("embeddings")
                if emb_data is not None and len(emb_data) > 0 and len(emb_data[0]) > i:
                    raw = emb_data[0][i]
                    emb = raw if isinstance(raw, list) else list(raw)
            except (TypeError, IndexError):
                pass

            chunks.append(
                DocumentChunk(
                    content=content,
                    metadata=ChunkMetadata(
                        file_name=meta.get("file_name", ""),
                        page_number=meta.get("page_number", 0),
                        chunk_index=meta.get("chunk_index", 0),
                        file_path=meta.get("file_path", ""),
                    ),
                    embedding=emb,
                )
            )

        return chunks

    async def augment_prompt(self, query: str, system_prompt: str) -> str:
        """Retrieve context and build augmented prompt."""
        chunks = await self.retrieve(query)

        if not chunks:
            return (
                f"{system_prompt}\n\n"
                "No relevant context was found in the knowledge base.\n\n"
                f"User query: {query}"
            )

        context_parts: list[str] = []
        for chunk in chunks:
            source = (
                f"[Source: {chunk.metadata.file_name}, "
                f"page {chunk.metadata.page_number}, "
                f"chunk {chunk.metadata.chunk_index}]"
            )
            context_parts.append(f"{source}\n{chunk.content}")

        context_block = "\n\n".join(context_parts)

        return (
            f"{system_prompt}\n\n"
            "Use the following context to answer the user's query:\n\n"
            f"{context_block}\n\n"
            f"User query: {query}"
        )

    async def delete_document(self, file_path: str) -> None:
        """Remove all chunks/embeddings for a document."""
        self._collection.delete(where={"file_path": file_path})

    async def update_document(self, file_path: str) -> int:
        """Re-ingest a document, replacing old embeddings."""
        await self.delete_document(file_path)
        return await self.ingest(file_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_file(self, file_path: str) -> str:
        """Read file content based on extension."""
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".html" or ext == ".htm":
            return self._read_html(file_path)
        elif ext == ".pdf":
            return self._read_pdf(file_path)
        else:
            # Markdown (.md) and plain text (.txt) — read directly
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

    def _read_html(self, file_path: str) -> str:
        """Extract text from an HTML file using BeautifulSoup."""
        from bs4 import BeautifulSoup

        with open(file_path, "r", encoding="utf-8") as f:
            html = f.read()

        soup = BeautifulSoup(html, "html.parser")

        # Remove non-content elements
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()

        return soup.get_text(separator="\n", strip=True)

    def _read_pdf(self, file_path: str) -> str:
        """Read text from a PDF file.

        Attempts to use PyPDF2 if available, otherwise falls back to
        reading the file as raw text (best-effort).
        """
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(file_path)
            pages: list[str] = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n".join(pages)
        except ImportError:
            # Fallback: read as binary and decode what we can
            with open(file_path, "rb") as f:
                raw = f.read()
            try:
                return raw.decode("utf-8", errors="ignore")
            except Exception:
                return ""

    def _split_into_chunks(self, text: str) -> list[str]:
        """Split text into ~CHUNK_SIZE character chunks with overlap."""
        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.CHUNK_SIZE
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - self.CHUNK_OVERLAP

        return chunks
