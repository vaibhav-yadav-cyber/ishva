"""Tests for end-to-end RAG pipeline, bilingual English/Hindi QA, follow-ups, citations, and Grok error handling."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from backend.llm import (
    GrokConnectionError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    RateLimitExceededError,
    UnsupportedModelError,
    classify_llm_error,
    get_grok_llm,
)
from backend.pdf_loader import load_pdf_file, save_pdf_bytes
from backend.rag_chain import RAGPipeline
from backend.retriever import HybridRetriever
from backend.text_splitter import split_documents
from backend.vector_store import VectorStoreManager
from config.settings import Settings
from tests.conftest import DeterministicTestEmbeddings, build_pdf_bytes
from utils.helpers import mask_api_key_status


def _setup_pipeline_with_docs(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> RAGPipeline:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    pdf_bytes = build_pdf_bytes(
        [
            "Project Apollo launched in 2026 with a budget of 5 million dollars.",
            "The primary lead engineer for Project Apollo is Dr. Meera Sharma in Bengaluru.",
        ]
    )
    saved_path, safe_name, file_hash = save_pdf_bytes(pdf_bytes, "apollo_report.pdf", tmp_settings.upload_dir)
    loaded = load_pdf_file(saved_path, safe_name, file_hash)
    chunks = split_documents(loaded.documents, chunk_size=300, chunk_overlap=40)
    store.add_documents(
        chunks=chunks,
        file_hash=loaded.file_hash,
        filename=loaded.filename,
        file_path=str(loaded.file_path),
        page_count=loaded.page_count,
        file_size_bytes=loaded.file_size_bytes,
    )
    retriever = HybridRetriever(vector_store=store)
    return RAGPipeline(settings=tmp_settings, retriever=retriever)


def test_rag_english_question_and_citations(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    pipeline = _setup_pipeline_with_docs(tmp_settings, fake_embeddings)
    fake_llm = FakeListChatModel(
        responses=["Project Apollo launched in 2026 with a budget of 5 million dollars [apollo_report.pdf, p. 1]."]
    )

    with patch("backend.rag_chain.get_grok_llm", return_value=fake_llm):
        resp = pipeline.answer("When did Project Apollo launch and what was its budget?")

    assert resp.language == "English"
    assert "2026" in resp.answer
    assert "apollo_report.pdf" in resp.answer
    assert len(resp.sources) >= 1
    assert resp.sources[0].source == "apollo_report.pdf"
    assert resp.sources[0].page_number in (1, 2)


def test_rag_hindi_question_support(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    pipeline = _setup_pipeline_with_docs(tmp_settings, fake_embeddings)
    hindi_reply = "प्रोजेक्ट अपोलो के प्रमुख इंजीनियर डॉ. मीरा शर्मा हैं [apollo_report.pdf, p. 2]।"
    fake_llm = FakeListChatModel(responses=[hindi_reply])

    with patch("backend.rag_chain.get_grok_llm", return_value=fake_llm):
        resp = pipeline.answer("प्रोजेक्ट अपोलो के प्रमुख इंजीनियर कौन हैं?")

    assert resp.language == "Hindi"
    assert "मीरा शर्मा" in resp.answer
    assert len(resp.sources) >= 1


def test_rag_followup_contextualization_and_streaming(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    pipeline = _setup_pipeline_with_docs(tmp_settings, fake_embeddings)
    # First call contextualizes the follow-up; second call streams the answer
    fake_contextualizer = FakeListChatModel(responses=["Where is Dr. Meera Sharma based for Project Apollo?"])
    fake_answer_llm = FakeListChatModel(responses=["Dr. Meera Sharma is based in Bengaluru [apollo_report.pdf, p. 2]."])

    history = [
        {"role": "user", "content": "Who is the lead engineer for Project Apollo?"},
        {"role": "assistant", "content": "Dr. Meera Sharma [apollo_report.pdf, p. 2]."},
    ]

    with patch("backend.rag_chain.get_grok_llm", side_effect=[fake_contextualizer, fake_answer_llm]):
        stream_iter, chunks, standalone_query, warnings = pipeline.stream_answer(
            question="Where is she based?",
            chat_history=history,
        )
        full_text = "".join(stream_iter)

    assert not warnings
    assert standalone_query == "Where is Dr. Meera Sharma based for Project Apollo?"
    assert "Bengaluru" in full_text
    assert len(chunks) >= 1


def test_rag_unrelated_question_and_no_docs(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    # No documents indexed yet
    empty_store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    empty_pipeline = RAGPipeline(settings=tmp_settings, retriever=HybridRetriever(empty_store))
    no_doc_resp = empty_pipeline.answer("What is the weather in Tokyo?")
    assert "No PDF documents" in no_doc_resp.answer
    assert no_doc_resp.sources == []

    # Unrelated question with docs indexed -> LLM explicitly states info unavailable
    pipeline = _setup_pipeline_with_docs(tmp_settings, fake_embeddings)
    fake_llm = FakeListChatModel(
        responses=["I could not find this information in the uploaded PDF documents."]
    )
    with patch("backend.rag_chain.get_grok_llm", return_value=fake_llm):
        resp = pipeline.answer("What is the recipe for chocolate cake?")
    assert "could not find" in resp.answer.lower()


def test_missing_api_key_and_grok_error_classification(tmp_settings: Settings) -> None:
    bad_settings = Settings(
        xai_api_key="",
        xai_model="grok-4.7",
        upload_dir=tmp_settings.upload_dir,
        vectorstore_dir=tmp_settings.vectorstore_dir,
    )
    with pytest.raises(MissingAPIKeyError, match="XAI_API_KEY"):
        get_grok_llm(bad_settings)

    assert mask_api_key_status("") == "Not configured"
    assert mask_api_key_status("xai-secret-123456") == "Configured (via .env / environment)"
    assert "xai-secret-123456" not in repr(tmp_settings)

    class _FakeHttpExc(Exception):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    err_401 = classify_llm_error(_FakeHttpExc("Unauthorized xai-secret-abc", 401))
    assert isinstance(err_401, InvalidAPIKeyError)
    assert "xai-secret-abc" not in str(err_401)

    err_429 = classify_llm_error(_FakeHttpExc("Rate limit reached", 429))
    assert isinstance(err_429, RateLimitExceededError)

    err_404 = classify_llm_error(_FakeHttpExc("Model not found", 404), model_name="grok-unknown")
    assert isinstance(err_404, UnsupportedModelError)
    assert "grok-unknown" in str(err_404)

    err_conn = classify_llm_error(Exception("APIConnectionError: connection timed out"))
    assert isinstance(err_conn, GrokConnectionError)


def test_grok_llm_config_uses_xai_endpoint(tmp_settings: Settings) -> None:
    llm = get_grok_llm(tmp_settings, streaming=False)
    assert llm.model_name == "grok-4.7"
    assert str(llm.openai_api_base).rstrip("/") == "https://api.x.ai/v1"
    assert llm.temperature == 0.2

