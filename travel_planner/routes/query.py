"""POST /api/query — answer travel questions using RAG + LLM fallback."""

import logging

from fastapi import APIRouter, Depends

from travel_planner.dependencies import get_rag_service
from travel_planner.models.travel_models import QueryRequest, QueryResponse
from travel_planner.services.rag_service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["query"])

_RAG_COLLECTION = "travel_knowledge"


@router.post("/query", response_model=QueryResponse)
async def answer_query(
    request: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> QueryResponse:
    """Retrieve context from RAG and return an answer.

    When RAG finds no relevant context the response answer is
    ``"Insufficient data available"``.
    """
    chunks = rag_service.retrieve_context(
        query=request.question,
        collection_name=_RAG_COLLECTION,
        k=5,
    )

    if not chunks:
        return QueryResponse(
            answer="Insufficient data available",
            sources=[],
            confidence=0.0,
        )

    # Build a simple answer from retrieved context
    context_texts = [c.get("content", "") for c in chunks if c.get("content")]
    sources = []
    for c in chunks:
        meta = c.get("metadata", {})
        source = meta.get("source") or meta.get("city") or c.get("id", "")
        if source and source not in sources:
            sources.append(source)

    combined_context = "\n\n".join(context_texts)
    answer = combined_context[:2000] if combined_context else "Insufficient data available"

    # Confidence based on number of chunks and distance
    distances = [c.get("distance") for c in chunks if c.get("distance") is not None]
    if distances:
        avg_distance = sum(distances) / len(distances)
        confidence = max(0.0, min(1.0, 1.0 - avg_distance))
    else:
        confidence = 0.5

    return QueryResponse(
        answer=answer,
        sources=sources,
        confidence=round(confidence, 2),
    )
