"""Hybrid retrieval (FAISS dense + BM25 lexical) with metadata filtering and optional reranking."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.vector_store import VectorStoreManager
from config.settings import DEFAULT_RERANKER_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0900-\u097F]+")


def _tokenize(text: str) -> list[str]:
    """Tokenize English and Hindi (Devanagari) text for BM25."""
    return _TOKEN_RE.findall((text or "").lower())


@dataclass
class RetrievedChunk:
    """A retrieved document chunk along with relevance score and retrieval metadata."""

    document: Document
    score: float
    retrieval_method: str = "faiss"
    rerank_score: float | None = None

    @property
    def source(self) -> str:
        return str(self.document.metadata.get("source", "Unknown PDF"))

    @property
    def page_number(self) -> int:
        try:
            return int(self.document.metadata.get("page_number", 1))
        except (TypeError, ValueError):
            return 1

    @property
    def snippet(self) -> str:
        return self.document.page_content


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> Any:
    """Lazily load and cache a sentence-transformers CrossEncoder for reranking."""
    from sentence_transformers import CrossEncoder

    logger.info("Loading cross-encoder reranker model: %s", model_name)
    return CrossEncoder(model_name, device="cpu")


class HybridRetriever:
    """Configurable retriever supporting FAISS similarity, Hybrid (FAISS + BM25), and reranking."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.vector_store = vector_store
        self.reranker_model_name = reranker_model_name

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        search_type: str = "hybrid",
        use_reranker: bool = False,
        filter_sources: list[str] | None = None,
        alpha: float = 0.6,
    ) -> tuple[list[RetrievedChunk], list[str]]:
        """Retrieve relevant document chunks.

        Args:
            query: Search query string.
            top_k: Number of final chunks to return.
            search_type: 'similarity' (FAISS only) or 'hybrid' (FAISS + BM25).
            use_reranker: Whether to apply cross-encoder reranking.
            filter_sources: Optional list of PDF filenames to restrict retrieval.
            alpha: Weight for dense FAISS vs BM25 in hybrid mode (0..1).

        Returns:
            Tuple of (retrieved_chunks, warnings).
        """
        warnings: list[str] = []
        if not query or not query.strip() or not self.vector_store.has_documents():
            return [], warnings

        candidate_k = max(top_k * 3, 10) if (use_reranker or search_type == "hybrid") else top_k

        if search_type == "hybrid":
            candidates = self._hybrid_search(
                query=query,
                k=candidate_k,
                filter_sources=filter_sources,
                alpha=alpha,
            )
        else:
            faiss_hits = self.vector_store.similarity_search_with_scores(
                query=query,
                k=candidate_k,
                filter_sources=filter_sources,
            )
            candidates = [
                RetrievedChunk(document=doc, score=score, retrieval_method="faiss")
                for doc, score in faiss_hits
            ]

        if not candidates:
            return [], warnings

        if use_reranker and len(candidates) > 1:
            candidates, rerank_warning = self._rerank(query, candidates)
            if rerank_warning:
                warnings.append(rerank_warning)

        return candidates[:top_k], warnings

    def _hybrid_search(
        self,
        query: str,
        k: int,
        filter_sources: list[str] | None,
        alpha: float,
    ) -> list[RetrievedChunk]:
        """Combine FAISS semantic search with BM25 keyword search using RRF + score blending."""
        faiss_hits = self.vector_store.similarity_search_with_scores(
            query=query,
            k=k,
            filter_sources=filter_sources,
        )

        corpus_docs = self.vector_store.get_all_chunks(filter_sources=filter_sources)
        if not corpus_docs:
            return [
                RetrievedChunk(document=doc, score=score, retrieval_method="faiss")
                for doc, score in faiss_hits
            ]

        tokenized_corpus = [_tokenize(doc.page_content) for doc in corpus_docs]
        tokenized_query = _tokenize(query)

        bm25_scores_by_id: dict[str, float] = {}
        bm25_ranks_by_id: dict[str, int] = {}

        if tokenized_query and any(tokenized_corpus):
            bm25 = BM25Okapi(tokenized_corpus)
            raw_bm25_scores = bm25.get_scores(tokenized_query)
            max_bm25 = max((float(s) for s in raw_bm25_scores), default=0.0)

            scored_indices = sorted(
                range(len(corpus_docs)),
                key=lambda i: raw_bm25_scores[i],
                reverse=True,
            )
            for rank, idx in enumerate(scored_indices[:k], start=1):
                raw_score = float(raw_bm25_scores[idx])
                if raw_score <= 0.0:
                    continue
                doc = corpus_docs[idx]
                key = self._doc_key(doc)
                bm25_scores_by_id[key] = raw_score / max_bm25 if max_bm25 > 0 else 0.0
                bm25_ranks_by_id[key] = rank

        faiss_scores_by_id: dict[str, float] = {}
        faiss_ranks_by_id: dict[str, int] = {}
        doc_by_id: dict[str, Document] = {}

        for rank, (doc, score) in enumerate(faiss_hits, start=1):
            key = self._doc_key(doc)
            doc_by_id[key] = doc
            faiss_scores_by_id[key] = score
            faiss_ranks_by_id[key] = rank

        for doc in corpus_docs:
            key = self._doc_key(doc)
            if key in bm25_scores_by_id and key not in doc_by_id:
                doc_by_id[key] = doc

        # Reciprocal Rank Fusion + weighted normalized similarity score
        rrf_k = 60
        fused: list[RetrievedChunk] = []
        for key, doc in doc_by_id.items():
            f_rank = faiss_ranks_by_id.get(key)
            b_rank = bm25_ranks_by_id.get(key)
            f_score = faiss_scores_by_id.get(key, 0.0)
            b_score = bm25_scores_by_id.get(key, 0.0)

            rrf_score = 0.0
            if f_rank is not None:
                rrf_score += alpha * (1.0 / (rrf_k + f_rank))
            if b_rank is not None:
                rrf_score += (1.0 - alpha) * (1.0 / (rrf_k + b_rank))

            blended_similarity = alpha * f_score + (1.0 - alpha) * b_score
            # Combine ordering power of RRF with bounded [0, 1] display score
            display_score = round(min(max(blended_similarity, 0.0), 1.0), 4)
            fused.append(
                RetrievedChunk(
                    document=doc,
                    score=display_score,
                    retrieval_method="hybrid",
                    rerank_score=rrf_score,
                )
            )

        fused.sort(key=lambda c: (c.rerank_score or 0.0, c.score), reverse=True)
        for item in fused:
            item.rerank_score = None
        return fused[:k]

    def _rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], str | None]:
        """Rerank retrieved candidates using a cross-encoder model."""
        try:
            cross_encoder = _load_cross_encoder(self.reranker_model_name)
            pairs = [(query, chunk.document.page_content) for chunk in candidates]
            logits = cross_encoder.predict(pairs)
        except Exception as exc:
            logger.warning("Cross-encoder reranking unavailable, using base order: %s", exc)
            return candidates, (
                "Cross-encoder reranker could not be loaded; falling back to standard retrieval order."
            )

        reranked: list[RetrievedChunk] = []
        for chunk, raw_logit in zip(candidates, logits):
            # Sigmoid maps raw cross-encoder logit into (0, 1)
            prob = 1.0 / (1.0 + math.exp(-max(min(float(raw_logit), 20.0), -20.0)))
            reranked.append(
                RetrievedChunk(
                    document=chunk.document,
                    score=round(prob, 4),
                    retrieval_method=f"{chunk.retrieval_method}+reranked",
                    rerank_score=round(float(raw_logit), 4),
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked, None

    @staticmethod
    def _doc_key(doc: Document) -> str:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)
        source = doc.metadata.get("source", "")
        page = doc.metadata.get("page_number", 0)
        return f"{source}:{page}:{hash(doc.page_content)}"

