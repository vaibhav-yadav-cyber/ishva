"""Groq API LangChain LLM factory and error handling."""

from __future__ import annotations

import re
from typing import Any

from langchain_openai import ChatOpenAI

from config.settings import (
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MODEL,
    SUPPORTED_GROQ_MODELS,
    Settings,
    get_settings,
)
from utils.logger import get_logger

logger = get_logger(__name__)

_SECRET_REDACT_RE = re.compile(
    r"(xai-[A-Za-z0-9_\-]{6,}|gsk_[A-Za-z0-9_\-]{6,}|sk-[A-Za-z0-9_\-]{6,}|Bearer\s+[A-Za-z0-9_\-\.]+)",
    re.IGNORECASE,
)


class GrokAPIError(Exception):
    """Base user-friendly exception for Groq API failures."""


class MissingAPIKeyError(GrokAPIError):
    """Raised when GROQ_API_KEY is missing or left as a placeholder."""


class InvalidAPIKeyError(GrokAPIError):
    """Raised when Groq API rejects the API key (HTTP 401/403)."""


class GrokBillingError(GrokAPIError):
    """Raised when Groq account billing/organization permissions block a request."""


class RateLimitExceededError(GrokAPIError):
    """Raised when Groq API rate limit or quota is exceeded (HTTP 429)."""


class UnsupportedModelError(GrokAPIError):
    """Raised when the configured Groq model ID is invalid or unavailable."""


class InvalidRequestError(GrokAPIError):
    """Raised when the Groq API rejects the request parameters or payload (HTTP 400/422)."""


class GrokConnectionError(GrokAPIError):
    """Raised when the Groq API endpoint cannot be reached or times out."""


def get_grok_llm(
    settings: Settings | None = None,
    model_override: str | None = None,
    temperature_override: float | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """Create a configured ChatOpenAI instance pointing to the Groq OpenAI-compatible API."""
    resolved_settings = settings if settings is not None else get_settings(reload_env=True)

    if not resolved_settings.is_api_key_configured:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not configured. Please add your Groq API key to the .env file "
            "and restart or reload the application."
        )

    model_name = (model_override or resolved_settings.xai_model or DEFAULT_GROQ_MODEL).strip()
    if not model_name:
        raise UnsupportedModelError(
            f"GROQ_MODEL is empty. Please set a supported Groq model (e.g., {DEFAULT_GROQ_MODEL})."
        )

    base_url = (resolved_settings.xai_base_url or DEFAULT_GROQ_BASE_URL).strip().rstrip("/")
    if "api.groq.com" in base_url.lower() and model_name.lower().startswith("grok-"):
        raise UnsupportedModelError(
            f"Model '{model_name}' is not supported on the Groq API ({base_url}). "
            f"Set GROQ_MODEL in .env to a supported Groq model such as '{DEFAULT_GROQ_MODEL}' "
            f"(available defaults: {', '.join(SUPPORTED_GROQ_MODELS)})."
        )

    temperature = (
        resolved_settings.xai_temperature
        if temperature_override is None
        else float(temperature_override)
    )

    logger.info(
        "Initializing Groq ChatOpenAI client (model=%s, base_url=%s, streaming=%s)",
        model_name,
        base_url,
        streaming,
    )
    return ChatOpenAI(
        model=model_name,
        api_key=resolved_settings.xai_api_key,
        base_url=base_url,
        temperature=temperature,
        streaming=streaming,
        stream_usage=False,
        max_retries=2,
        timeout=60,
    )


get_groq_llm = get_grok_llm


def _extract_sanitized_error_detail(exc: Exception) -> str:
    """Extract a clean, readable API error message with any secret tokens redacted."""
    detail = ""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict):
            detail = str(err_obj.get("message") or "").strip()
        elif isinstance(err_obj, str):
            detail = err_obj.strip()
        elif body.get("message"):
            detail = str(body.get("message")).strip()

    if not detail:
        detail = str(exc).strip()

    detail = _SECRET_REDACT_RE.sub("[REDACTED]", detail)
    if len(detail) > 320:
        detail = f"{detail[:317]}..."
    return detail


def classify_llm_error(
    exc: Exception,
    model_name: str = "",
    settings: Settings | None = None,
) -> GrokAPIError:
    """Translate raw OpenAI/HTTP exceptions into safe, actionable Groq error messages.

    Surfaces the sanitized API reason while never exposing API keys or secret headers.
    """
    if isinstance(exc, GrokAPIError):
        return exc

    status_code = getattr(exc, "status_code", None)
    detail = _extract_sanitized_error_detail(exc)
    err_str = detail.lower()
    raw_str = str(exc).lower()
    combined = f"{err_str} {raw_str}"

    key_hint = ""
    if settings is not None:
        api_key = (settings.xai_api_key or "").strip()
        base_url = (settings.xai_base_url or DEFAULT_GROQ_BASE_URL).lower()
        if api_key.startswith("xai-") and "api.groq.com" in base_url:
            key_hint = (
                " Note: Your API key starts with 'xai-', which is an xAI key rather than a Groq key "
                "('gsk_...'). Create a Groq key at https://console.groq.com/keys."
            )
        elif api_key.startswith("gsk_") and "api.x.ai" in base_url:
            key_hint = (
                " Note: Your API key starts with 'gsk_' (Groq) while the endpoint is set to api.x.ai. "
                f"Set GROQ_BASE_URL={DEFAULT_GROQ_BASE_URL} in .env."
            )

    if any(
        term in combined
        for term in (
            "insufficient credits",
            "does not have any credits",
            "no credits",
            "billing",
            "credit balance",
            "spending limit",
            "payment required",
            "monthly limit",
        )
    ) or status_code == 402:
        return GrokBillingError(
            f"Groq API billing/credits error: {detail or 'Insufficient credits or inactive billing.'} "
            "Check your account limits and billing at https://console.groq.com/."
        )

    if (
        status_code in (401, 403)
        or "401" in combined
        or "invalid api key" in combined
        or "incorrect api key" in combined
        or "authentication" in combined
        or "unauthorized" in combined
    ):
        suffix = f" ({detail})" if detail else ""
        return InvalidAPIKeyError(
            "Authentication failed with the Groq API. Please verify that GROQ_API_KEY in your .env file "
            f"is valid and active at https://console.groq.com/keys.{suffix}{key_hint}"
        )

    if status_code == 429 or "429" in combined or "rate limit" in combined or "quota" in combined:
        suffix = f" ({detail})" if detail else ""
        return RateLimitExceededError(
            "Groq API rate limit or quota exceeded. Please wait a moment and try again, "
            f"or check your Groq usage limits at https://console.groq.com/.{suffix}"
        )

    if (
        status_code == 404
        or "model_not_found" in combined
        or "model_decommissioned" in combined
        or "does not exist" in combined
        or "unsupported model" in combined
        or "decommissioned" in combined
        or ("model" in combined and "not found" in combined)
    ):
        model_label = f" '{model_name}'" if model_name else ""
        suffix = f" ({detail})" if detail else ""
        suggestion = (
            f"Try setting GROQ_MODEL='{DEFAULT_GROQ_MODEL}' in .env"
            if model_name != DEFAULT_GROQ_MODEL
            else "Use 'Fetch Models' in the sidebar to see models enabled for your Groq project"
        )
        return UnsupportedModelError(
            f"The Groq model{model_label} is unavailable, decommissioned, or unsupported for your API key.{suffix} "
            f"{suggestion}, or check https://console.groq.com/docs/models for supported model IDs."
        )

    if status_code in (400, 422) or "bad request" in combined or "invalid_request_error" in combined:
        return InvalidRequestError(
            f"Groq API rejected the request: {detail or 'Invalid request parameters.'}{key_hint}"
        )

    if (
        "connection" in combined
        or "timeout" in combined
        or "timed out" in combined
        or "name resolution" in combined
        or "network" in combined
        or "apiconnectionerror" in type(exc).__name__.lower()
    ):
        return GrokConnectionError(
            f"Could not connect to the Groq API ({DEFAULT_GROQ_BASE_URL}). "
            f"Please check your internet connection and try again.{f' ({detail})' if detail else ''}"
        )

    status_note = f" (HTTP {status_code})" if status_code else ""
    fallback_detail = detail or f"{type(exc).__name__}: Unexpected error while generating a response."
    return GrokAPIError(
        f"Groq API error{status_note}: {fallback_detail}{key_hint}"
    )


def list_available_grok_models(settings: Settings) -> list[str]:
    """Query the Groq /models endpoint to discover live model IDs."""
    if not settings.is_api_key_configured:
        raise MissingAPIKeyError("Configure GROQ_API_KEY in .env before fetching available models.")

    try:
        from openai import OpenAI

        client: Any = OpenAI(
            api_key=settings.xai_api_key,
            base_url=(settings.xai_base_url or DEFAULT_GROQ_BASE_URL).strip().rstrip("/"),
            timeout=15.0,
        )
        models_page = client.models.list()
        ids = sorted({m.id for m in getattr(models_page, "data", []) if getattr(m, "id", None)})
        return ids
    except Exception as exc:
        raise classify_llm_error(exc, settings=settings) from exc


list_available_groq_models = list_available_grok_models

