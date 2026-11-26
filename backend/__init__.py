"""Backend RAG modules package."""

from backend.embeddings import EmbeddingError, get_embeddings
from backend.llm import (
    GrokAPIError,
    GrokBillingError,
    GrokConnectionError,
    InvalidAPIKeyError,
    InvalidRequestError,
    MissingAPIKeyError,
    RateLimitExceededError,
    UnsupportedModelError,
    classify_llm_error,
    get_grok_llm,
    get_groq_llm,
    list_available_grok_models,
    list_available_groq_models,
)
from backend.pdf_loader import (
    EmptyPDFError,
    LoadedPDFResult,
    PDFLoadError,
    ScannedPDFError,
    load_pdf_file,
    remove_uploaded_file,
    save_pdf_bytes,
)
from backend.rag_chain import RAGPipeline, RAGResponse
from backend.retriever import HybridRetriever, RetrievedChunk
from backend.text_splitter import TextSplittingError, split_documents
from backend.vector_store import VectorStoreError, VectorStoreManager

__all__ = [
    "EmbeddingError",
    "EmptyPDFError",
    "GrokAPIError",
    "GrokBillingError",
    "GrokConnectionError",
    "HybridRetriever",
    "InvalidAPIKeyError",
    "InvalidRequestError",
    "LoadedPDFResult",
    "MissingAPIKeyError",
    "PDFLoadError",
    "RAGPipeline",
    "RAGResponse",
    "RateLimitExceededError",
    "RetrievedChunk",
    "ScannedPDFError",
    "TextSplittingError",
    "UnsupportedModelError",
    "VectorStoreError",
    "VectorStoreManager",
    "classify_llm_error",
    "get_embeddings",
    "get_grok_llm",
    "get_groq_llm",
    "list_available_grok_models",
    "list_available_groq_models",
    "load_pdf_file",
    "remove_uploaded_file",
    "save_pdf_bytes",
    "split_documents",
]

