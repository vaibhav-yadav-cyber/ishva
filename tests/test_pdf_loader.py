"""Tests for PDF upload validation, loading, splitting, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.pdf_loader import (
    EmptyPDFError,
    PDFLoadError,
    ScannedPDFError,
    load_pdf_file,
    remove_uploaded_file,
    save_pdf_bytes,
)
from backend.text_splitter import TextSplittingError, split_documents
from tests.conftest import build_pdf_bytes
from utils.helpers import sanitize_filename, validate_pdf_bytes


def test_upload_and_load_single_pdf(tmp_path: Path) -> None:
    pdf_bytes = build_pdf_bytes(
        [
            "Grok is developed by xAI and supports OpenAI-compatible APIs.",
            "FAISS provides fast local similarity search over dense embeddings.",
        ]
    )
    saved_path, safe_name, file_hash = save_pdf_bytes(
        data=pdf_bytes,
        original_filename="intro_guide.pdf",
        upload_dir=tmp_path / "uploads",
    )

    assert saved_path.exists()
    assert safe_name == "intro_guide.pdf"
    assert len(file_hash) == 64

    result = load_pdf_file(saved_path, original_filename=safe_name, file_hash=file_hash)
    assert result.filename == "intro_guide.pdf"
    assert result.page_count == 2
    assert result.extracted_pages == 2
    assert len(result.documents) == 2
    assert result.documents[0].metadata["page_number"] == 1
    assert result.documents[1].metadata["page_number"] == 2
    assert result.documents[0].metadata["source"] == "intro_guide.pdf"
    assert "xAI" in result.documents[0].page_content


def test_upload_multiple_pdfs_and_split_chunks(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    pdf_a = build_pdf_bytes(["Alpha document explains solar energy storage systems in detail. " * 8])
    pdf_b = build_pdf_bytes(["Beta document covers Python virtual environments and pytest testing. " * 8])

    path_a, name_a, hash_a = save_pdf_bytes(pdf_a, "alpha.pdf", upload_dir)
    path_b, name_b, hash_b = save_pdf_bytes(pdf_b, "beta.pdf", upload_dir)

    res_a = load_pdf_file(path_a, name_a, hash_a)
    res_b = load_pdf_file(path_b, name_b, hash_b)

    chunks = split_documents(res_a.documents + res_b.documents, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 4
    sources = {chunk.metadata["source"] for chunk in chunks}
    assert sources == {"alpha.pdf", "beta.pdf"}
    assert all("chunk_id" in chunk.metadata for chunk in chunks)


def test_invalid_pdf_uploads_rejected(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"

    # Wrong extension
    ok, msg = validate_pdf_bytes(b"%PDF-1.4 dummy", "notes.txt")
    assert not ok
    assert "Only .pdf" in msg

    # 0-byte empty file
    with pytest.raises(PDFLoadError, match="empty"):
        save_pdf_bytes(b"", "empty.pdf", upload_dir)

    # Non-PDF content disguised with .pdf extension
    with pytest.raises(PDFLoadError, match="%PDF-"):
        save_pdf_bytes(b"<html>not a pdf</html>", "fake.pdf", upload_dir)

    # Corrupted PDF bytes after %PDF- header
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"%PDF-1.4\ncorrupted-binary-content-without-xref")
    with pytest.raises(PDFLoadError):
        load_pdf_file(corrupt_path, "corrupt.pdf")


def test_scanned_pdf_and_zero_page_pdf(tmp_path: Path) -> None:
    # Scanned image-only PDF (pages exist, but zero extractable text)
    scanned_bytes = build_pdf_bytes(["", ""])
    scanned_path, safe_name, file_hash = save_pdf_bytes(scanned_bytes, "scanned.pdf", tmp_path)
    with pytest.raises(ScannedPDFError, match="scanned image-only"):
        load_pdf_file(scanned_path, safe_name, file_hash)

    # Zero-page PDF structure
    zero_page_bytes = build_pdf_bytes([])
    zero_path, zero_name, zero_hash = save_pdf_bytes(zero_page_bytes, "zero.pdf", tmp_path)
    with pytest.raises((EmptyPDFError, PDFLoadError)):
        load_pdf_file(zero_path, zero_name, zero_hash)


def test_filename_sanitization_and_file_removal(tmp_path: Path) -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("my report?.pdf") == "my report_.pdf"

    pdf_bytes = build_pdf_bytes(["Temporary PDF content."])
    saved_path, _, _ = save_pdf_bytes(pdf_bytes, "temp.pdf", tmp_path)
    assert saved_path.exists()
    assert remove_uploaded_file(saved_path) is True
    assert not saved_path.exists()


def test_splitter_validation() -> None:
    with pytest.raises(TextSplittingError):
        split_documents([], chunk_size=50, chunk_overlap=10)
    with pytest.raises(TextSplittingError):
        split_documents([], chunk_size=300, chunk_overlap=300)

