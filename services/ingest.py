"""Document ingestion: load file/PDF → recursive chunking → Pinecone upsert.

Embedding is handled by the Pinecone index (`llama-text-embed-v2` on
`chunk_text`). This service only loads, splits, and delegates persistence to
`services.db`.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from services.db import add_documents

_DEFAULT_NAMESPACE = "__default__"
_DEFAULT_CHUNK_SIZE = 1000
_DEFAULT_CHUNK_OVERLAP = 200
_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".log"}
_PDF_SUFFIXES = {".pdf"}


def get_text_splitter(
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )


def load_file(path: str | Path, *, title: str | None = None) -> list[Document]:
    """Load a local text or PDF file into LangChain Documents."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    doc_title = title or file_path.stem
    base_meta = {
        "title": doc_title,
        "source": str(file_path),
        "filename": file_path.name,
    }

    if suffix in _TEXT_SUFFIXES:
        text = file_path.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata=dict(base_meta))]

    if suffix in _PDF_SUFFIXES:
        reader = PdfReader(str(file_path))
        docs: list[Document] = []
        for i, page in enumerate(reader.pages):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            docs.append(
                Document(
                    page_content=page_text,
                    metadata={**base_meta, "page": i + 1},
                )
            )
        if not docs:
            raise ValueError(f"No extractable text in PDF: {file_path}")
        return docs

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        f"Supported: {sorted(_TEXT_SUFFIXES | _PDF_SUFFIXES)}"
    )


def chunk_texts(
    texts: list[str],
    metadatas: list[dict] | None = None,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split raw texts into LangChain Documents via recursive character splitting."""
    metadatas = metadatas or [{} for _ in texts]
    if len(metadatas) != len(texts):
        raise ValueError("metadatas length must match texts length")

    docs = [
        Document(page_content=text, metadata=dict(meta))
        for text, meta in zip(texts, metadatas)
    ]
    return chunk_documents(
        docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split LangChain Documents into smaller chunks (metadata preserved)."""
    splitter = get_text_splitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)


def ingest_texts(
    texts: list[str],
    metadatas: list[dict] | None = None,
    *,
    namespace: str = _DEFAULT_NAMESPACE,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Chunk texts recursively, then upsert into Pinecone.

    Optional metadata may include `title` (passed through to the index).
    Returns upserted document IDs.
    """
    chunks = chunk_texts(
        texts,
        metadatas=metadatas,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return add_documents(chunks, namespace=namespace)


def ingest_documents(
    documents: list[Document],
    *,
    namespace: str = _DEFAULT_NAMESPACE,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Chunk LangChain Documents recursively, then upsert into Pinecone."""
    chunks = chunk_documents(
        documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return add_documents(chunks, namespace=namespace)


def ingest_file(
    path: str | Path,
    *,
    title: str | None = None,
    namespace: str = _DEFAULT_NAMESPACE,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Load a text/PDF file, chunk recursively, then upsert into Pinecone."""
    documents = load_file(path, title=title)
    return ingest_documents(
        documents,
        namespace=namespace,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
