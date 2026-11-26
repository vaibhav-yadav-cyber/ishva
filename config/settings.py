"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

# Load environment variables from .env without overriding already-set OS variables
load_dotenv(dotenv_path=ENV_PATH, override=False)

SUPPORTED_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)
SUPPORTED_GROK_MODELS = SUPPORTED_GROQ_MODELS

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_XAI_BASE_URL = DEFAULT_GROQ_BASE_URL
DEFAULT_XAI_MODEL = DEFAULT_GROQ_MODEL
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _parse_int(env_var: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        return default


def _parse_float(env_var: str, default: float, minimum: float = 0.0, maximum: float = 2.0) -> float:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        return min(max(value, minimum), maximum)
    except ValueError:
        return default


@dataclass
class Settings:
    """Central configuration dataclass for the RAG application."""

    xai_api_key: str = field(default="", repr=False)
    xai_model: str = DEFAULT_XAI_MODEL
    xai_base_url: str = DEFAULT_XAI_BASE_URL
    xai_temperature: float = 0.2

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    max_upload_size_mb: int = 50
    log_level: str = "INFO"

    base_dir: Path = BASE_DIR
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    vectorstore_dir: Path = BASE_DIR / "vectorstore"

    def __post_init__(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_api_key_configured(self) -> bool:
        """Return True if a non-placeholder Groq API key is present."""
        key = (self.xai_api_key or "").strip()
        if not key:
            return False
        placeholders = {
            "your_groq_api_key",
            "your_groq_api_key_here",
            "your_xai_api_key",
            "your_xai_api_key_here",
            "changeme",
        }
        return key.lower() not in placeholders

    @property
    def manifest_path(self) -> Path:
        """Path to the local JSON manifest tracking indexed PDFs."""
        return self.vectorstore_dir / "manifest.json"


def get_settings(reload_env: bool = False) -> Settings:
    """Create a Settings instance populated from environment variables."""
    if reload_env and ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)

    api_key = os.getenv("GROQ_API_KEY", "").strip() or os.getenv("XAI_API_KEY", "").strip()
    model_name = (
        os.getenv("GROQ_MODEL", "").strip()
        or os.getenv("XAI_MODEL", "").strip()
        or DEFAULT_GROQ_MODEL
    )
    base_url = (
        os.getenv("GROQ_BASE_URL", "").strip()
        or os.getenv("XAI_BASE_URL", "").strip()
        or DEFAULT_GROQ_BASE_URL
    )
    temp_env = "GROQ_TEMPERATURE" if os.getenv("GROQ_TEMPERATURE", "").strip() else "XAI_TEMPERATURE"

    return Settings(
        xai_api_key=api_key,
        xai_model=model_name,
        xai_base_url=base_url,
        xai_temperature=_parse_float(temp_env, 0.2, 0.0, 2.0),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL,
        reranker_model=os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip()
        or DEFAULT_RERANKER_MODEL,
        chunk_size=_parse_int("CHUNK_SIZE", 1000, minimum=100),
        chunk_overlap=_parse_int("CHUNK_OVERLAP", 200, minimum=0),
        top_k=_parse_int("TOP_K", 4, minimum=1),
        max_upload_size_mb=_parse_int("MAX_UPLOAD_SIZE_MB", 50, minimum=1),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )

