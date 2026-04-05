"""LangChain memory and chain factory functions.

These are configuration wrappers called during FastAPI lifespan initialization —
they do not create connections at import time.
"""

from langchain_classic.chains import RetrievalQA
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.chat_message_histories import RedisChatMessageHistory


def create_short_term_memory(redis_url: str, session_id: str) -> ConversationBufferMemory:
    """Create a Redis-backed conversation buffer for a single session."""
    message_history = RedisChatMessageHistory(
        session_id=session_id,
        url=redis_url,
        ttl=3600,
    )
    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        chat_memory=message_history,
    )


def create_qa_chain(llm, vectorstore) -> RetrievalQA:
    """Create a RetrievalQA chain for the Q&A endpoint."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
