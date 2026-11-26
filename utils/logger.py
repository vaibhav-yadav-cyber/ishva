"""Structured application logger with credential redaction."""

from __future__ import annotations

import logging
import os
import re
import sys


_SENSITIVE_PATTERNS = (
    re.compile(r"(xai-[A-Za-z0-9_\-]{6,})"),
    re.compile(r"(gsk_[A-Za-z0-9_\-]{6,})"),
    re.compile(r"(sk-[A-Za-z0-9_\-]{6,})"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9_\-\.]+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*['\"]?)[^'\"\s]+", re.IGNORECASE),
)


class SensitiveDataFilter(logging.Filter):
    """Redact API keys and bearer tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            msg = record.msg
            for pattern in _SENSITIVE_PATTERNS:
                if pattern.groups:
                    msg = pattern.sub(r"\1[REDACTED]", msg)
                else:
                    msg = pattern.sub("[REDACTED]", msg)
            record.msg = msg
        return True


def get_logger(name: str = "rag_chatbot") -> logging.Logger:
    """Return a configured logger that never exposes secrets."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        level_name = os.getenv("LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        logger.setLevel(level)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SensitiveDataFilter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger

