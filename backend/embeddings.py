"""Hugging Face sentence-transformers embedding loader with caching."""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import DEFAULT_EMBEDDING_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingError(Exception):
    """Raised when loading or running the embedding model fails."""


@lru_cache(maxsize=4)
def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Return a cached HuggingFaceEmbeddings instance for the specified model."""
    resolved_model = (model_name or DEFAULT_EMBEDDING_MODEL).strip()
    try:
        logger.info("Initializing HuggingFace embeddings model: %s", resolved_model)
        return HuggingFaceEmbeddings(
            model_name=resolved_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load Hugging Face embedding model '{resolved_model}'. "
            "Check your internet connection for first-time download or verify the model name."
        ) from exc

