"""End-to-end RAG pipeline orchestrating contextualization, retrieval, and Grok generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from backend.llm import GrokAPIError, classify_llm_error, get_grok_llm
from backend.prompt_templates import CONTEXTUALIZE_PROMPT, QA_PROMPT
from backend.retriever import HybridRetriever, RetrievedChunk
from config.settings import Settings
from utils.helpers import detect_language
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """Structured output returned by RAGPipeline.answer."""

    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    standalone_query: str = ""
    language: str = "English"
    model_used: str = ""
    warnings: list[str] = field(default_factory=list)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a citation-labeled context block."""
    if not chunks:
        return "No relevant excerpts were retrieved."
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Excerpt {idx} | File: {chunk.source} | Page: {chunk.page_number} | Score: {chunk.score:.2f}]\n"
            f"{chunk.snippet}"
        )
    return "\n\n---\n\n".join(sections)


def build_chat_history_messages(
    chat_history: list[dict[str, str]] | None,
    max_turns: int = 6,
) -> list[BaseMessage]:
    """Convert session chat history dicts into LangChain HumanMessage/AIMessage objects."""
    if not chat_history:
        return []

    recent = chat_history[-(max_turns * 2) :]
    messages: list[BaseMessage] = []
    for item in recent:
        role = item.get("role", "")
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _no_context_message(language: str, has_docs: bool) -> str:
    if not has_docs:
        if language == "Hindi":
            return (
                "अभी कोई PDF दस्तावेज़ अपलोड और प्रोसेस नहीं किया गया है। "
                "कृपया साइडबार से कम से कम एक PDF अपलोड करके 'Process Documents' पर क्लिक करें।"
            )
        return (
            "No PDF documents are currently indexed. "
            "Please upload one or more PDFs in the sidebar and click 'Process Documents' first."
        )

    if language == "Hindi":
        return "अपलोड किए गए PDF दस्तावेज़ों में इस प्रश्न से संबंधित जानकारी नहीं मिली।"
    return "I could not find relevant information for that question in the uploaded PDF documents."


class RAGPipeline:
    """Coordinates conversation-aware retrieval and Grok-powered response generation."""

    def __init__(self, settings: Settings, retriever: HybridRetriever) -> None:
        self.settings = settings
        self.retriever = retriever

    def contextualize_query(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> str:
        """Rewrite a follow-up question into a standalone search query using chat history."""
        history_messages = build_chat_history_messages(chat_history, max_turns=4)
        if not history_messages:
            return question.strip()

        model_name = model_override or self.settings.xai_model
        try:
            llm = get_grok_llm(
                self.settings,
                model_override=model_name,
                temperature_override=0.0,
                streaming=False,
            )
            chain = CONTEXTUALIZE_PROMPT | llm | StrOutputParser()
            rewritten = chain.invoke(
                {"chat_history": history_messages, "question": question.strip()}
            )
            cleaned = (rewritten or "").strip()
            return cleaned or question.strip()
        except GrokAPIError:
            raise
        except Exception as exc:
            # If contextualization fails transiently, surface API errors cleanly
            raise classify_llm_error(exc, model_name=model_name, settings=self.settings) from exc

    def retrieve_context(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        search_type: str = "hybrid",
        use_reranker: bool = False,
        filter_sources: list[str] | None = None,
        model_override: str | None = None,
    ) -> tuple[str, list[RetrievedChunk], list[str]]:
        """Contextualize the query if needed and retrieve relevant chunks."""
        standalone_query = self.contextualize_query(
            question=question,
            chat_history=chat_history,
            model_override=model_override,
        )
        resolved_k = top_k or self.settings.top_k
        chunks, warnings = self.retriever.retrieve(
            query=standalone_query,
            top_k=resolved_k,
            search_type=search_type,
            use_reranker=use_reranker,
            filter_sources=filter_sources,
        )
        return standalone_query, chunks, warnings

    def answer(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        search_type: str = "hybrid",
        use_reranker: bool = False,
        filter_sources: list[str] | None = None,
        model_override: str | None = None,
        temperature_override: float | None = None,
    ) -> RAGResponse:
        """Run the full synchronous RAG pipeline and return a RAGResponse."""
        clean_question = (question or "").strip()
        language = detect_language(clean_question)
        model_name = (model_override or self.settings.xai_model).strip()

        if not self.retriever.vector_store.has_documents():
            return RAGResponse(
                answer=_no_context_message(language, has_docs=False),
                sources=[],
                standalone_query=clean_question,
                language=language,
                model_used=model_name,
            )

        standalone_query, chunks, warnings = self.retrieve_context(
            question=clean_question,
            chat_history=chat_history,
            top_k=top_k,
            search_type=search_type,
            use_reranker=use_reranker,
            filter_sources=filter_sources,
            model_override=model_name,
        )

        if not chunks:
            return RAGResponse(
                answer=_no_context_message(language, has_docs=True),
                sources=[],
                standalone_query=standalone_query,
                language=language,
                model_used=model_name,
                warnings=warnings,
            )

        history_messages = build_chat_history_messages(chat_history)
        context_text = format_context(chunks)

        try:
            llm = get_grok_llm(
                self.settings,
                model_override=model_name,
                temperature_override=temperature_override,
                streaming=False,
            )
            chain = QA_PROMPT | llm | StrOutputParser()
            response_text = chain.invoke(
                {
                    "context": context_text,
                    "chat_history": history_messages,
                    "question": clean_question,
                }
            )
        except GrokAPIError:
            raise
        except Exception as exc:
            raise classify_llm_error(exc, model_name=model_name, settings=self.settings) from exc

        return RAGResponse(
            answer=(response_text or "").strip(),
            sources=chunks,
            standalone_query=standalone_query,
            language=language,
            model_used=model_name,
            warnings=warnings,
        )

    def stream_answer(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        search_type: str = "hybrid",
        use_reranker: bool = False,
        filter_sources: list[str] | None = None,
        model_override: str | None = None,
        temperature_override: float | None = None,
    ) -> tuple[Iterator[str], list[RetrievedChunk], str, list[str]]:
        """Prepare retrieval and return a streaming token iterator plus retrieved sources."""
        clean_question = (question or "").strip()
        language = detect_language(clean_question)
        model_name = (model_override or self.settings.xai_model).strip()

        if not self.retriever.vector_store.has_documents():
            msg = _no_context_message(language, has_docs=False)
            return iter([msg]), [], clean_question, []

        standalone_query, chunks, warnings = self.retrieve_context(
            question=clean_question,
            chat_history=chat_history,
            top_k=top_k,
            search_type=search_type,
            use_reranker=use_reranker,
            filter_sources=filter_sources,
            model_override=model_name,
        )

        if not chunks:
            msg = _no_context_message(language, has_docs=True)
            return iter([msg]), [], standalone_query, warnings

        history_messages = build_chat_history_messages(chat_history)
        context_text = format_context(chunks)

        llm = get_grok_llm(
            self.settings,
            model_override=model_name,
            temperature_override=temperature_override,
            streaming=True,
        )
        chain = QA_PROMPT | llm | StrOutputParser()

        def _token_generator() -> Iterator[str]:
            try:
                for token in chain.stream(
                    {
                        "context": context_text,
                        "chat_history": history_messages,
                        "question": clean_question,
                    }
                ):
                    if token:
                        yield token
            except GrokAPIError:
                raise
            except Exception as exc:
                raise classify_llm_error(exc, model_name=model_name, settings=self.settings) from exc

        return _token_generator(), chunks, standalone_query, warnings

    def get_suggested_questions(self) -> list[str]:
        """Generate helpful English and Hindi starter questions based on indexed PDFs."""
        docs = self.retriever.vector_store.list_documents()
        if not docs:
            return [
                "Summarize the main points of the uploaded documents.",
                "What are the key takeaways and conclusions?",
                "अपलोड किए गए दस्तावेज़ का मुख्य सारांश हिंदी में बताएं।",
                "दस्तावेज़ में कौन-कौन से मुख्य बिंदु शामिल हैं?",
            ]

        first_doc = docs[0]["filename"]
        return [
            f"Give me a concise summary of {first_doc}.",
            "What are the most important findings or rules mentioned across the documents?",
            f"{first_doc} के मुख्य बिंदुओं को हिंदी में समझाएं।",
            "List any dates, numbers, or action items mentioned in the PDFs.",
        ]

