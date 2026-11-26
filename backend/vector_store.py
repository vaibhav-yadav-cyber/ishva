"""Persistent local FAISS vector store and document manifest manager."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# Preload FAISS native extension at module import time to avoid Windows DLL init
# issues when stdout/stderr file descriptors are redirected (e.g. pytest fd capture).
try:
    import faiss as _faiss  # noqa: F401
except ImportError:
    _faiss = None

from backend.embeddings import EmbeddingError, get_embeddings
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreError(Exception):
    """Raised when FAISS storage, loading, or querying fails."""


class VectorStoreManager:
    """Manages local FAISS persistence, document deduplication, deletion, and search."""

    def __init__(
        self,
        vectorstore_dir: Path,
        embedding_model_name: str,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.vectorstore_dir = Path(vectorstore_dir)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model_name
        self._embeddings = embeddings
        self._store: FAISS | None = None
        self.manifest_path = self.vectorstore_dir / "manifest.json"
        self._manifest: dict[str, Any] = self._load_manifest()
        self._load_existing_store()

    @property
    def embeddings(self) -> Embeddings:
        """Lazily load and return the configured embedding model."""
        if self._embeddings is None:
            try:
                self._embeddings = get_embeddings(self.embedding_model_name)
            except EmbeddingError as exc:
                raise VectorStoreError(str(exc)) from exc
        return self._embeddings

    @property
    def index_file_path(self) -> Path:
        return self.vectorstore_dir / "index.faiss"

    @property
    def pkl_file_path(self) -> Path:
        return self.vectorstore_dir / "index.pkl"

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"embedding_model": self.embedding_model_name, "files": {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "files" not in data:
                return {"embedding_model": self.embedding_model_name, "files": {}}
            return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Manifest file unreadable, resetting metadata: %s", exc)
            return {"embedding_model": self.embedding_model_name, "files": {}}

    def _save_manifest(self) -> None:
        self._manifest["embedding_model"] = self.embedding_model_name
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _load_existing_store(self) -> None:
        if not (self.index_file_path.exists() and self.pkl_file_path.exists()):
            self._store = None
            return

        saved_model = self._manifest.get("embedding_model")
        if saved_model and saved_model != self.embedding_model_name:
            raise VectorStoreError(
                f"Persisted FAISS index uses embedding model '{saved_model}', "
                f"but current configuration specifies '{self.embedding_model_name}'. "
                "Please clear the vector store or restore the original EMBEDDING_MODEL."
            )

        try:
            self._store = FAISS.load_local(
                folder_path=str(self.vectorstore_dir),
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("Loaded persisted FAISS vector store from %s", self.vectorstore_dir)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to load the persisted FAISS index. The index files may be corrupted."
            ) from exc

    def has_documents(self) -> bool:
        """Return True if at least one document is indexed in FAISS."""
        return self._store is not None and len(self._manifest.get("files", {})) > 0

    def is_duplicate(self, file_hash: str) -> bool:
        """Return True if a PDF with the same SHA-256 hash is already indexed."""
        return file_hash in self._manifest.get("files", {})

    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        """Return manifest metadata for a given file hash, if present."""
        return self._manifest.get("files", {}).get(file_hash)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata dictionaries for all indexed PDFs."""
        files = list(self._manifest.get("files", {}).values())
        files.sort(key=lambda item: item.get("uploaded_at", ""), reverse=True)
        return files

    def list_source_names(self) -> list[str]:
        """Return sorted unique source PDF filenames currently indexed."""
        return sorted({doc["filename"] for doc in self.list_documents() if doc.get("filename")})

    def add_documents(
        self,
        chunks: list[Document],
        file_hash: str,
        filename: str,
        file_path: str,
        page_count: int,
        file_size_bytes: int,
    ) -> int:
        """Embed and persist document chunks into FAISS and update the manifest."""
        if not chunks:
            raise VectorStoreError(f"No text chunks were generated for '{filename}'.")
        if self.is_duplicate(file_hash):
            logger.info("Skipping duplicate document '%s' (hash=%s)", filename, file_hash[:12])
            return 0

        try:
            if self._store is None:
                self._store = FAISS.from_documents(chunks, self.embeddings)
            else:
                self._store.add_documents(chunks)
            self._store.save_local(str(self.vectorstore_dir))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to store embeddings in FAISS for '{filename}': {exc}"
            ) from exc

        self._manifest.setdefault("files", {})[file_hash] = {
            "file_hash": file_hash,
            "filename": filename,
            "file_path": str(file_path),
            "page_count": page_count,
            "chunk_count": len(chunks),
            "file_size_bytes": file_size_bytes,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_manifest()
        logger.info("Indexed '%s' (%d chunks) into FAISS", filename, len(chunks))
        return len(chunks)

    def get_all_chunks(self, filter_sources: list[str] | None = None) -> list[Document]:
        """Extract stored Document chunks from the FAISS docstore, optionally filtered by source."""
        if self._store is None:
            return []

        docstore_dict = getattr(self._store.docstore, "_dict", {})
        docs: list[Document] = []
        allowed = set(filter_sources) if filter_sources else None
        for doc in docstore_dict.values():
            if not isinstance(doc, Document):
                continue
            if allowed is not None and doc.metadata.get("source") not in allowed:
                continue
            docs.append(doc)
        return docs

    def remove_document(self, file_hash: str, delete_uploaded_pdf: bool = True) -> bool:
        """Remove all chunks belonging to file_hash from FAISS and update the manifest."""
        files = self._manifest.get("files", {})
        if file_hash not in files:
            return False

        meta = files.pop(file_hash)
        remaining_docs = [
            doc
            for doc in self.get_all_chunks()
            if doc.metadata.get("file_hash") != file_hash
        ]

        try:
            if remaining_docs:
                self._store = FAISS.from_documents(remaining_docs, self.embeddings)
                self._store.save_local(str(self.vectorstore_dir))
            else:
                self._store = None
                self._remove_index_files()
        except Exception as exc:
            # Restore manifest entry on failure
            files[file_hash] = meta
            raise VectorStoreError(f"Failed to remove document from FAISS: {exc}") from exc

        self._save_manifest()

        if delete_uploaded_pdf and meta.get("file_path"):
            pdf_path = Path(meta["file_path"])
            if pdf_path.exists() and pdf_path.is_file():
                try:
                    pdf_path.unlink()
                except OSError as exc:
                    logger.warning("Could not delete PDF file '%s': %s", pdf_path.name, exc)

        logger.info("Removed document '%s' (hash=%s) from FAISS", meta.get("filename"), file_hash[:12])
        return True

    def clear_all(self, delete_uploaded_pdfs: bool = True) -> None:
        """Delete all indexed documents, FAISS index files, and optionally uploaded PDFs."""
        if delete_uploaded_pdfs:
            for meta in self._manifest.get("files", {}).values():
                pdf_path = Path(meta.get("file_path", ""))
                if pdf_path.exists() and pdf_path.is_file():
                    try:
                        pdf_path.unlink()
                    except OSError:
                        pass

        self._store = None
        self._manifest = {"embedding_model": self.embedding_model_name, "files": {}}
        self._remove_index_files()
        if self.manifest_path.exists():
            self.manifest_path.unlink()
        logger.info("Cleared FAISS vector store and manifest")

    def _remove_index_files(self) -> None:
        for path in (self.index_file_path, self.pkl_file_path):
            if path.exists():
                path.unlink()

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 4,
        filter_sources: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Run FAISS similarity search and return (Document, normalized_similarity_0_to_1)."""
        if not query or not query.strip():
            return []
        if self._store is None:
            return []

        total_chunks = len(getattr(self._store.docstore, "_dict", {}))
        if total_chunks == 0:
            return []

        allowed = set(filter_sources) if filter_sources else None
        fetch_k = min(total_chunks, max(k * 4, k + 10) if allowed else k)

        try:
            raw_results = self._store.similarity_search_with_score(query, k=fetch_k)
        except Exception as exc:
            raise VectorStoreError(f"FAISS similarity search failed: {exc}") from exc

        results: list[tuple[Document, float]] = []
        for doc, l2_distance in raw_results:
            if allowed is not None and doc.metadata.get("source") not in allowed:
                continue
            # Convert L2 distance (0 = identical) into a bounded [0, 1] similarity score
            similarity = 1.0 / (1.0 + max(float(l2_distance), 0.0))
            results.append((doc, round(similarity, 4)))
            if len(results) >= k:
                break

        return results

