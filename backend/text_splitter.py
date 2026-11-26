"""Document chunking using RecursiveCharacterTextSplitter."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.logger import get_logger

logger = get_logger(__name__)


class TextSplittingError(Exception):
    """Raised when document splitting fails due to invalid configuration or content."""


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split extracted PDF page documents into overlapping text chunks.

    Preserves source filename, page_number, total_pages, and file_hash metadata,
    and attaches a deterministic chunk_index per source document.
    """
    if chunk_size < 100:
        raise TextSplittingError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise TextSplittingError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "। ", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(documents)
    enriched_chunks: list[Document] = []

    for idx, chunk in enumerate(chunks):
        content = (chunk.page_content or "").strip()
        if not content:
            continue
        meta = dict(chunk.metadata or {})
        meta["chunk_index"] = idx
        source = meta.get("source", "unknown.pdf")
        page_num = meta.get("page_number", 1)
        file_hash = str(meta.get("file_hash", ""))[:12]
        meta["chunk_id"] = f"{source}:p{page_num}:c{idx}:{file_hash}"
        enriched_chunks.append(Document(page_content=content, metadata=meta))

    logger.info(
        "Split %d page(s) into %d chunk(s) (chunk_size=%d, chunk_overlap=%d)",
        len(documents),
        len(enriched_chunks),
        chunk_size,
        chunk_overlap,
    )
    return enriched_chunks

