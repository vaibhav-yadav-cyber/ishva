"""Security, validation, and formatting utilities."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    base = Path(filename or "document.pdf").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def compute_file_hash(data: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(
    data: bytes,
    filename: str,
    max_size_mb: int = 50,
) -> tuple[bool, str]:
    """Validate uploaded PDF bytes for extension, size, non-emptiness, and PDF magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        return False, f"Invalid file type for '{filename}'. Only .pdf files are supported."

    if not data:
        return False, f"The uploaded file '{filename}' is empty (0 bytes)."

    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        return (
            False,
            f"The file '{filename}' ({format_file_size(len(data))}) exceeds the {max_size_mb} MB limit.",
        )

    # Allow optional UTF-8 BOM or leading whitespace before %PDF-
    header = data[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
    if not header.startswith(b"%PDF-"):
        return (
            False,
            f"The file '{filename}' is not a valid PDF document (missing %PDF- signature).",
        )

    return True, ""


def detect_language(text: str) -> str:
    """Detect whether the input text is predominantly Hindi (Devanagari) or English."""
    if not text:
        return "English"
    devanagari_chars = len(_DEVANAGARI_RE.findall(text))
    if devanagari_chars >= 2:
        return "Hindi"
    return "English"


def format_file_size(num_bytes: int) -> str:
    """Format byte count into a human-readable string."""
    size = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{int(num_bytes)} B"


def mask_api_key_status(api_key: str | None) -> str:
    """Return a safe status string without revealing secret characters."""
    key = (api_key or "").strip()
    if not key or key.lower() in {"your_xai_api_key", "your_xai_api_key_here", "changeme"}:
        return "Not configured"
    return "Configured (via .env / environment)"

