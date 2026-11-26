"""Tests for FAISS persistence, duplicate detection, hybrid search, filtering, and deletion."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from backend.pdf_loader import load_pdf_file, save_pdf_bytes
from backend.retriever import HybridRetriever
from backend.text_splitter import split_documents
from backend.vector_store import VectorStoreManager
from config.settings import Settings
from tests.conftest import DeterministicTestEmbeddings, build_pdf_bytes


def _ingest_pdf(
    store: VectorStoreManager,
    upload_dir: Path,
    filename: str,
    pages: list[str],
    chunk_size: int = 300,
    chunk_overlap: int = 40,
) -> tuple[str, int]:
    pdf_bytes = build_pdf_bytes(pages)
    saved_path, safe_name, file_hash = save_pdf_bytes(pdf_bytes, filename, upload_dir)
    if store.is_duplicate(file_hash):
        return file_hash, 0
    loaded = load_pdf_file(saved_path, safe_name, file_hash)
    chunks = split_documents(loaded.documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    added = store.add_documents(
        chunks=chunks,
        file_hash=loaded.file_hash,
        filename=loaded.filename,
        file_path=str(loaded.file_path),
        page_count=loaded.page_count,
        file_size_bytes=loaded.file_size_bytes,
    )
    return file_hash, added


def test_vector_store_persistence_and_duplicate_detection(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )

    pages = [
        "LangChain connects large language models with vector stores like FAISS.",
        "xAI Grok models can be accessed through https://api.x.ai/v1.",
    ]
    file_hash, added_first = _ingest_pdf(store, tmp_settings.upload_dir, "guide.pdf", pages)
    assert added_first >= 2
    assert store.has_documents()

    # Attempt duplicate PDF upload (same content, even with a different filename)
    _, added_dup = _ingest_pdf(store, tmp_settings.upload_dir, "guide_copy.pdf", pages)
    assert added_dup == 0
    assert store.is_duplicate(file_hash)
    assert len(store.list_documents()) == 1

    # Reload VectorStoreManager from disk to verify FAISS persistence
    reloaded_store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    assert reloaded_store.has_documents()
    assert len(reloaded_store.list_documents()) == 1
    results = reloaded_store.similarity_search_with_scores("FAISS vector stores", k=2)
    assert len(results) > 0
    doc, score = results[0]
    assert doc.metadata["source"] == "guide.pdf"
    assert 0.0 <= score <= 1.0


def test_hybrid_search_metadata_filter_and_document_removal(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )

    hash_policy, _ = _ingest_pdf(
        store,
        tmp_settings.upload_dir,
        "hr_policy.pdf",
        ["Employees receive 20 days of annual paid vacation and remote work flexibility."],
    )
    _, _ = _ingest_pdf(
        store,
        tmp_settings.upload_dir,
        "tech_spec.pdf",
        ["The API gateway enforces TLS 1.3 and rate limiting at 120 requests per minute."],
    )

    retriever = HybridRetriever(vector_store=store)

    # Hybrid retrieval across all PDFs
    hits, warnings = retriever.retrieve(
        query="rate limiting requests per minute",
        top_k=2,
        search_type="hybrid",
        use_reranker=False,
    )
    assert not warnings
    assert len(hits) >= 1
    assert hits[0].source == "tech_spec.pdf"
    assert hits[0].retrieval_method == "hybrid"

    # Metadata filtering restricts strictly to hr_policy.pdf
    filtered_hits, _ = retriever.retrieve(
        query="API gateway rate limiting",
        top_k=2,
        search_type="hybrid",
        filter_sources=["hr_policy.pdf"],
    )
    assert all(chunk.source == "hr_policy.pdf" for chunk in filtered_hits)

    # Remove hr_policy.pdf and verify persistence
    assert store.remove_document(hash_policy, delete_uploaded_pdf=True) is True
    remaining_names = store.list_source_names()
    assert remaining_names == ["tech_spec.pdf"]

    reloaded = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    assert reloaded.list_source_names() == ["tech_spec.pdf"]


def test_bilingual_hindi_bm25_tokenization(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    hindi_doc = Document(
        page_content="भारत की राजधानी नई दिल्ली है और यह एक प्रमुख ऐतिहासिक शहर है।",
        metadata={
            "source": "india_hindi.pdf",
            "page": 0,
            "page_number": 1,
            "total_pages": 1,
            "file_hash": "hindi123",
            "chunk_id": "india_hindi.pdf:p1:c0:hindi123",
        },
    )
    store.add_documents(
        chunks=[hindi_doc],
        file_hash="hindi123",
        filename="india_hindi.pdf",
        file_path=str(tmp_settings.upload_dir / "india_hindi.pdf"),
        page_count=1,
        file_size_bytes=512,
    )

    retriever = HybridRetriever(vector_store=store)
    hits, _ = retriever.retrieve(query="भारत की राजधानी क्या है?", top_k=1, search_type="hybrid")
    assert len(hits) == 1
    assert hits[0].source == "india_hindi.pdf"
    assert hits[0].page_number == 1

