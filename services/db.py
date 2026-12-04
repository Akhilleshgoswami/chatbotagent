"""Pinecone document store helpers (Documents API / SDK v10+).

Index schema (`agentops-knowledge`):
  - title: string (full-text)
  - chunk_text: string (full-text + llama-text-embed-v2 semantic embed)
"""

from __future__ import annotations

import uuid
from typing import Any

from pinecone import Pinecone
from langchain_core.documents import Document

from config.config import load_settings

_DEFAULT_NAMESPACE = "__default__"
_pc: Pinecone | None = None
_index = None


def get_pinecone() -> Pinecone:
    global _pc
    if _pc is None:
        settings = load_settings()
        _pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return _pc


def get_index():
    """Return the configured Pinecone index (Documents API)."""
    global _index
    if _index is None:
        settings = load_settings()
        _index = get_pinecone().index(settings.PINECONE_INDEX_NAME)
    return _index


def get_vector_store():
    """Alias for get_index() — kept for existing import sites."""
    return get_index()


def add_texts(
    texts: list[str],
    metadatas: list[dict] | None = None,
    *,
    namespace: str = _DEFAULT_NAMESPACE,
    ids: list[str] | None = None,
) -> list[str]:
    """
    Upsert texts into Pinecone.

    Each text becomes `chunk_text`. Optional metadata may include `title`
    (defaults to empty). Returns document IDs.
    """
    metadatas = metadatas or [{} for _ in texts]
    if len(metadatas) != len(texts):
        raise ValueError("metadatas length must match texts length")

    doc_ids = ids or [str(uuid.uuid4()) for _ in texts]
    if len(doc_ids) != len(texts):
        raise ValueError("ids length must match texts length")

    documents = []
    for doc_id, text, meta in zip(doc_ids, texts, metadatas):
        documents.append(
            {
                "_id": doc_id,
                "title": str(meta.get("title", "")),
                "chunk_text": text,
            }
        )

    get_index().documents.upsert(namespace=namespace, documents=documents)
    return doc_ids


def add_documents(
    documents: list[Document],
    *,
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[str]:
    """Upsert LangChain Documents (`page_content` → chunk_text)."""
    texts = [d.page_content for d in documents]
    metadatas = [dict(d.metadata or {}) for d in documents]
    ids = [d.id for d in documents if d.id] or None
    if ids is not None and len(ids) != len(documents):
        ids = None
    return add_texts(texts, metadatas=metadatas, namespace=namespace, ids=ids)


def similarity_search(
    query: str,
    k: int = 4,
    *,
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[Document]:
    """
    Semantic search over `chunk_text` using the index's built-in embed model.
    """
    response = get_index().documents.search(
        namespace=namespace,
        top_k=k,
        score_by=[{"type": "embed", "fields": ["chunk_text"], "query": query}],
        include_fields=["title", "chunk_text"],
    )

    docs: list[Document] = []
    for match in response.matches:
        docs.append(
            Document(
                page_content=getattr(match, "chunk_text", "") or "",
                metadata={
                    "id": match.id,
                    "score": match.score,
                    "title": getattr(match, "title", "") or "",
                },
            )
        )
    return docs


def text_search(
    query: str,
    k: int = 4,
    *,
    namespace: str = _DEFAULT_NAMESPACE,
    fields: list[str] | None = None,
) -> list[Document]:
    """Full-text (BM25) search over title/chunk_text."""
    response = get_index().documents.search(
        namespace=namespace,
        top_k=k,
        score_by=[
            {
                "type": "text",
                "fields": fields or ["title", "chunk_text"],
                "query": query,
            }
        ],
        include_fields=["title", "chunk_text"],
    )
    docs: list[Document] = []
    for match in response.matches:
        docs.append(
            Document(
                page_content=getattr(match, "chunk_text", "") or "",
                metadata={
                    "id": match.id,
                    "score": match.score,
                    "title": getattr(match, "title", "") or "",
                },
            )
        )
    return docs
