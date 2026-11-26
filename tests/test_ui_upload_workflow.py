"""Tests for app.py PDF staging, processing, removal, and status count helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import streamlit as st
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import app
from backend.rag_chain import RAGPipeline
from backend.retriever import HybridRetriever
from backend.vector_store import VectorStoreManager
from config.settings import Settings
from tests.conftest import DeterministicTestEmbeddings, build_pdf_bytes


@dataclass
class _FakeUploadedFile:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


def test_stage_process_and_counts_workflow(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )

    st.session_state.clear()
    app._init_session_state(tmp_settings)

    pdf1 = _FakeUploadedFile(
        name="company_handbook.pdf",
        data=build_pdf_bytes(["Employees get 25 days paid leave and health insurance."]),
    )
    pdf2 = _FakeUploadedFile(
        name="engineering_faq.pdf",
        data=build_pdf_bytes(["Use pytest -v to execute all unit and integration tests."]),
    )
    invalid_file = _FakeUploadedFile(name="not_a_pdf.txt", data=b"plain text")

    mock_progress = MagicMock()
    with patch.object(st, "progress", return_value=mock_progress):
        staged_count = app._stage_uploaded_files(
            uploaded_files=[pdf1, pdf2, invalid_file],
            settings=tmp_settings,
            vector_store=store,
            feedback_in_sidebar=False,
        )

    assert staged_count == 3
    uploaded_count, processed_count = app._get_pdf_counts(store)
    assert uploaded_count == 2
    assert processed_count == 0

    statuses = {v["filename"]: v["status"] for v in st.session_state.staged_pdfs.values()}
    assert statuses["company_handbook.pdf"] == "Uploaded · Ready to process"
    assert statuses["engineering_faq.pdf"] == "Uploaded · Ready to process"
    assert statuses["not_a_pdf.txt"] == "Invalid PDF"

    with patch.object(st, "progress", return_value=mock_progress):
        processed, skipped = app._process_staged_pdfs(
            settings=tmp_settings,
            vector_store=store,
            chunk_size=tmp_settings.chunk_size,
            chunk_overlap=tmp_settings.chunk_overlap,
            auto_rerun=False,
            feedback_in_sidebar=False,
        )

    assert processed == 2
    assert skipped == 0

    uploaded_count, processed_count = app._get_pdf_counts(store)
    assert uploaded_count == 2
    assert processed_count == 2

    # Only the invalid file remains in staged_pdfs so the user can see and remove it
    assert list(v["filename"] for v in st.session_state.staged_pdfs.values()) == ["not_a_pdf.txt"]

    # Re-uploading the same PDF should be flagged as duplicate
    with patch.object(st, "progress", return_value=mock_progress):
        app._stage_uploaded_files(
            uploaded_files=[pdf1],
            settings=tmp_settings,
            vector_store=store,
            feedback_in_sidebar=False,
        )
    dup_statuses = [v["status"] for v in st.session_state.staged_pdfs.values() if v["filename"] == "company_handbook.pdf"]
    assert dup_statuses == ["Duplicate (already indexed)"]

    # Confirm indexed chunks are immediately searchable
    hits = store.similarity_search_with_scores("paid leave health insurance", k=2)
    assert len(hits) >= 1
    assert hits[0][0].metadata["source"] == "company_handbook.pdf"


def test_chat_composer_upload_process_and_qa(
    tmp_settings: Settings,
    fake_embeddings: DeterministicTestEmbeddings,
) -> None:
    store = VectorStoreManager(
        vectorstore_dir=tmp_settings.vectorstore_dir,
        embedding_model_name=tmp_settings.embedding_model,
        embeddings=fake_embeddings,
    )
    st.session_state.clear()
    app._init_session_state(tmp_settings)

    attached_pdf = _FakeUploadedFile(
        name="release_notes.pdf",
        data=build_pdf_bytes(["Version 2.5 adds multi-PDF upload and FAISS persistence."]),
    )

    mock_progress = MagicMock()
    with patch.object(st, "progress", return_value=mock_progress):
        processed, skipped = app._process_uploaded_pdfs(
            uploaded_files=[attached_pdf],
            settings=tmp_settings,
            vector_store=store,
            chunk_size=tmp_settings.chunk_size,
            chunk_overlap=tmp_settings.chunk_overlap,
            auto_rerun=False,
            feedback_in_sidebar=False,
        )

    assert processed == 1
    assert skipped == 0

    retriever = HybridRetriever(vector_store=store)
    pipeline = RAGPipeline(settings=tmp_settings, retriever=retriever)
    fake_llm = FakeListChatModel(
        responses=["Version 2.5 adds multi-PDF upload and FAISS persistence [release_notes.pdf, p. 1]."]
    )
    with patch("backend.rag_chain.get_grok_llm", return_value=fake_llm):
        resp = pipeline.answer("What does Version 2.5 add?")

    assert "multi-PDF upload" in resp.answer
    assert len(resp.sources) >= 1
    assert resp.sources[0].source == "release_notes.pdf"


def test_persistent_chat_history_grouping_open_new_and_delete(tmp_settings: Settings) -> None:
    st.session_state.clear()
    app._init_session_state(tmp_settings)

    # Auto-title generation
    assert app._generate_conversation_title("  Summarize my admission PDF  ") == "Summarize my admission PDF"
    long_title = app._generate_conversation_title("Give me a very detailed summary of all important sections and dates in the handbook")
    assert long_title.endswith("...")
    assert len(long_title) <= 41

    # Date buckets
    ref_today = date(2026, 11, 26)
    assert app._classify_date_bucket("2026-11-26T10:00:00", ref_today) == "Today"
    assert app._classify_date_bucket("2026-11-25T10:00:00", ref_today) == "Yesterday"
    assert app._classify_date_bucket("2026-11-21T10:00:00", ref_today) == "Previous 7 Days"
    assert app._classify_date_bucket("2026-11-01T10:00:00", ref_today) == "Older"

    # Save first conversation
    conv1_id = st.session_state.active_conversation_id
    st.session_state.messages = [
        {"role": "user", "content": "Explain important findings", "ts": "2026-11-26T09:00:00"},
        {"role": "assistant", "content": "Here are the findings."},
    ]
    app._sync_active_conversation(tmp_settings)

    # Start new chat and save second conversation
    app._start_new_conversation()
    conv2_id = st.session_state.active_conversation_id
    assert conv2_id != conv1_id
    assert st.session_state.messages == []

    st.session_state.messages = [
        {"role": "user", "content": "Extract dates and action items", "ts": "2026-11-26T09:05:00"},
        {"role": "assistant", "content": "Action items listed."},
    ]
    app._sync_active_conversation(tmp_settings)

    # Verify persistence on disk
    reloaded = app._load_conversations(app._history_file_path(tmp_settings))
    assert set(reloaded.keys()) == {conv1_id, conv2_id}
    assert reloaded[conv1_id]["title"] == "Explain important findings"
    assert reloaded[conv2_id]["title"] == "Extract dates and action items"

    # Reopen first conversation
    app._open_conversation(conv1_id)
    assert st.session_state.active_conversation_id == conv1_id
    assert st.session_state.messages[0]["content"] == "Explain important findings"

    # Delete first conversation and verify active state resets cleanly
    app._delete_conversation(conv1_id, tmp_settings)
    reloaded_after_del = app._load_conversations(app._history_file_path(tmp_settings))
    assert set(reloaded_after_del.keys()) == {conv2_id}
    assert st.session_state.messages == []


