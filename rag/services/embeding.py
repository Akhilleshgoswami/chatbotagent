"""Document embedding / ingest service (WRITE path for RAG).

Flow:
  1. Load a text/markdown file from disk
  2. Split into overlapping chunks (RecursiveCharacterTextSplitter)
  3. Upsert into Pinecone Documents API (index embeds chunk_text server-side)

This module is safe to import: nothing runs until you call embed_file()
or embed_knowledge_base(). The LangGraph ingest_node calls these helpers.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.services.vectorstore import add_documents

# Default knowledge file shipped with the app.
_DEFAULT_KNOWLEDGE = (
    Path(__file__).resolve().parent / "docs" / "rag_knowledge.txt"
)

# Chunking defaults — tune later if retrieval quality needs it.
_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 200


def get_text_splitter(
    *,
    chunk_size: int = _CHUNK_SIZE,
    chunk_overlap: int = _CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Build the recursive character splitter used before embedding."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )


def load_text_file(path: str | Path, *, title: str | None = None) -> list[Document]:
    """
    Load a local .txt / .md file into a single LangChain Document.

    Metadata keeps a stable title + source path for later filtering.
    """
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    return [
        Document(
            page_content=text,
            metadata={
                "title": title or file_path.stem,
                "source": str(file_path),
                "filename": file_path.name,
            },
        )
    ]


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = _CHUNK_SIZE,
    chunk_overlap: int = _CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into smaller chunks (metadata is preserved)."""
    splitter = get_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def embed_file(
    path: str | Path,
    *,
    title: str | None = None,
    chunk_size: int = _CHUNK_SIZE,
    chunk_overlap: int = _CHUNK_OVERLAP,
) -> list[str]:
    """
    Load → chunk → embed → upsert one file.

    Returns the list of vector / document ids written to Pinecone.
    """
    docs = load_text_file(path, title=title)
    chunks = chunk_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return add_documents(chunks)


def embed_knowledge_base(
    *,
    path: str | Path | None = None,
    title: str | None = None,
) -> list[str]:
    """
    Convenience wrapper to embed the default rag_knowledge.txt
    (or another path you pass in).
    """
    return embed_file(
        path or _DEFAULT_KNOWLEDGE,
        title=title or "RAG Knowledge",
    )


# ---------------------------------------------------------------------------
# Manual seed (optional):
#   from rag.services.embeding import embed_knowledge_base
#   embed_knowledge_base()
# Do NOT call this at import time — that would embed on every server start.
# ---------------------------------------------------------------------------
