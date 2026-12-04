"""RAG vector store facade over the Pinecone Documents API.

Your index (`agentops-knowledge`) uses a document schema:
  - title: string
  - chunk_text: string (embedded by Pinecone with llama-text-embed-v2)

So we do NOT call the raw vectors upsert API / OpenAIEmbeddings here.
Writes and searches go through services.db (Documents API).
"""

from __future__ import annotations

from langchain_core.documents import Document

from services.db import (
    add_documents as _db_add_documents,
    get_index,
    similarity_search as _db_similarity_search,
)

_DEFAULT_NAMESPACE = "__default__"


def get_vectorstore():
    """Compatibility helper used by older call sites."""
    return {
        "index": get_index(),
        "add_documents": add_documents,
        "similarity_search": similarity_search,
    }


def add_documents(
    documents: list[Document],
    *,
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[str]:
    """Upsert chunks into Pinecone via the Documents API (server-side embed)."""
    return _db_add_documents(documents, namespace=namespace)


def similarity_search(
    query: str,
    k: int = 4,
    *,
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[Document]:
    """Semantic search over chunk_text (Pinecone built-in embed model)."""
    return _db_similarity_search(query, k=k, namespace=namespace)
