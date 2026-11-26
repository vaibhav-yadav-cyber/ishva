"""Shared pytest fixtures, minimal PDF builders, and deterministic test doubles."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable

import pytest
from langchain_core.embeddings import Embeddings

from config.settings import Settings


def build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a valid minimal PDF 1.4 byte stream containing extractable text per page.

    If a page string is empty, that page contains no text operators (simulating a scanned page).
    """
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    num_pages = len(pages_text)
    page_obj_nums = [4 + i * 2 for i in range(num_pages)]
    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>\nendobj\n".encode("ascii"))
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(pages_text):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        escaped = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
            .replace("\r", " ")
            .replace("\n", " ")
        )
        stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n" if text.strip() else ""
        stream_bytes = stream_body.encode("latin-1", errors="replace")

        objects.append(
            (
                f"{page_num} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic bag-of-words hashed embeddings for fast offline tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.strip(".,!?:;()[]{}\"'").lower() for t in (text or "").split()]
        for token in tokens:
            if not token:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing to temporary upload and vectorstore directories."""
    return Settings(
        xai_api_key="xai-test-dummy-key-123456",
        xai_model="grok-4.7",
        xai_base_url="https://api.x.ai/v1",
        xai_temperature=0.2,
        embedding_model="test-deterministic-embeddings",
        chunk_size=300,
        chunk_overlap=50,
        top_k=3,
        max_upload_size_mb=10,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        vectorstore_dir=tmp_path / "vectorstore",
    )


@pytest.fixture
def fake_embeddings() -> DeterministicTestEmbeddings:
    return DeterministicTestEmbeddings(dim=64)

