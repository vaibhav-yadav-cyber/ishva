"""PDF validation, saving, text extraction, and metadata normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from utils.helpers import compute_file_hash, sanitize_filename, validate_pdf_bytes
from utils.logger import get_logger

logger = get_logger(__name__)


class PDFLoadError(Exception):
    """Base error raised when a PDF cannot be validated or loaded."""


class EmptyPDFError(PDFLoadError):
    """Raised when a PDF has zero pages or empty file content."""


class ScannedPDFError(PDFLoadError):
    """Raised when a PDF contains pages but no extractable text (e.g. scanned images)."""


@dataclass
class LoadedPDFResult:
    """Result returned after loading and validating a single PDF file."""

    filename: str
    file_path: Path
    file_hash: str
    file_size_bytes: int
    page_count: int
    extracted_pages: int
    documents: list[Document] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def save_pdf_bytes(
    data: bytes,
    original_filename: str,
    upload_dir: Path,
    max_size_mb: int = 50,
) -> tuple[Path, str, str]:
    """Validate and save uploaded PDF bytes safely into upload_dir.

    Returns:
        Tuple of (saved_path, sanitized_filename, sha256_hash).
    """
    is_valid, error_msg = validate_pdf_bytes(data, original_filename, max_size_mb=max_size_mb)
    if not is_valid:
        raise PDFLoadError(error_msg)

    safe_name = sanitize_filename(original_filename)
    file_hash = compute_file_hash(data)
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Prefix target path if a different file shares the same filename
    target_path = upload_dir / safe_name
    if target_path.exists():
        existing_hash = compute_file_hash(target_path.read_bytes())
        if existing_hash != file_hash:
            stem = Path(safe_name).stem
            target_path = upload_dir / f"{stem}_{file_hash[:8]}.pdf"

    target_path.write_bytes(data)
    logger.info("Saved uploaded PDF '%s' (%d bytes, hash=%s)", safe_name, len(data), file_hash[:12])
    return target_path, safe_name, file_hash


def load_pdf_file(
    file_path: Path,
    original_filename: str | None = None,
    file_hash: str | None = None,
) -> LoadedPDFResult:
    """Load a PDF using PyPDFLoader and normalize page/source metadata.

    Raises:
        PDFLoadError: On missing/corrupted/encrypted PDFs.
        EmptyPDFError: If the PDF contains zero pages.
        ScannedPDFError: If no extractable text is found across pages.
    """
    if not file_path.exists() or not file_path.is_file():
        raise PDFLoadError(f"PDF file not found: {file_path.name}")

    raw_bytes = file_path.read_bytes()
    display_name = sanitize_filename(original_filename or file_path.name)
    is_valid, error_msg = validate_pdf_bytes(raw_bytes, display_name)
    if not is_valid:
        raise PDFLoadError(error_msg)

    computed_hash = file_hash or compute_file_hash(raw_bytes)

    try:
        loader = PyPDFLoader(str(file_path))
        raw_pages = loader.load()
    except Exception as exc:
        err_text = str(exc).lower()
        if "password" in err_text or "encrypt" in err_text or "cryptography" in err_text:
            raise PDFLoadError(
                f"'{display_name}' is password-protected or encrypted. Please upload an unlocked PDF."
            ) from exc
        raise PDFLoadError(
            f"Could not read '{display_name}'. The PDF may be corrupted or use an unsupported structure."
        ) from exc

    total_pages = len(raw_pages)
    if total_pages == 0:
        raise EmptyPDFError(f"'{display_name}' contains 0 pages.")

    cleaned_docs: list[Document] = []
    warnings: list[str] = []
    blank_pages = 0

    for idx, page_doc in enumerate(raw_pages):
        text = (page_doc.page_content or "").strip()
        raw_meta: dict[str, Any] = dict(page_doc.metadata or {})
        zero_based_page = raw_meta.get("page", idx)
        try:
            page_number = int(zero_based_page) + 1
        except (TypeError, ValueError):
            page_number = idx + 1

        if not text:
            blank_pages += 1
            continue

        normalized_meta = {
            "source": display_name,
            "page": page_number - 1,
            "page_number": page_number,
            "total_pages": total_pages,
            "file_hash": computed_hash,
        }
        cleaned_docs.append(Document(page_content=text, metadata=normalized_meta))

    if not cleaned_docs:
        raise ScannedPDFError(
            f"No extractable text was found in '{display_name}' ({total_pages} page(s)). "
            "It appears to be a scanned image-only PDF. Please run OCR on the PDF before uploading."
        )

    if blank_pages > 0:
        warnings.append(
            f"{blank_pages} of {total_pages} page(s) in '{display_name}' had no extractable text and were skipped."
        )

    logger.info(
        "Loaded PDF '%s': %d/%d pages with text (hash=%s)",
        display_name,
        len(cleaned_docs),
        total_pages,
        computed_hash[:12],
    )

    return LoadedPDFResult(
        filename=display_name,
        file_path=file_path,
        file_hash=computed_hash,
        file_size_bytes=len(raw_bytes),
        page_count=total_pages,
        extracted_pages=len(cleaned_docs),
        documents=cleaned_docs,
        warnings=warnings,
    )


def remove_uploaded_file(file_path: Path) -> bool:
    """Safely remove a stored PDF file from disk if it exists."""
    try:
        if file_path.exists() and file_path.is_file():
            file_path.unlink()
            return True
    except OSError as exc:
        logger.warning("Failed to delete uploaded file '%s': %s", file_path.name, exc)
    return False

