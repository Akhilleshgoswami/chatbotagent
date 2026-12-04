"""Tool for querying the Pinecone knowledge base (RAG READ path)."""

from __future__ import annotations

from langchain_core.tools import tool

from rag.services.vectorstore import similarity_search
from services.trace import trace_rag


@tool
def knowledge_search(query: str, k: int = 4) -> str:
    """
    Search the internal RAG knowledge base for relevant document chunks.
    Use for questions about AgentOps, ingested docs, or knowledge-base topics.
    Do NOT use for greetings or small talk.
    """
    docs = similarity_search(query, k=k)
    titles = [str(d.metadata.get("title") or "untitled") for d in docs]
    trace_rag(query=query, k=k, hit_count=len(docs), titles=titles)

    if not docs:
        return "No matching knowledge found."

    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title") or "untitled"
        score = doc.metadata.get("score")
        score_txt = f" (score={score:.4f})" if isinstance(score, (int, float)) else ""
        parts.append(f"[{i}] {title}{score_txt}\n{doc.page_content}")
    return "\n\n".join(parts)


def get_knowledge_tools():
    return [knowledge_search]
