"""Resilient LLM factory with automatic provider fallback and circuit breaking.

Requires (add to requirements.txt as needed):
    langchain-openai
    langchain-google-genai
    langchain-ollama
    pybreaker  # optional; falls back to a built-in no-op if not installed
"""
from __future__ import annotations

import logging
import os
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

try:
    import pybreaker
except ImportError:  # pragma: no cover
    pybreaker = None


def _build_breaker(name: str, fail_max: int = 3, reset_timeout: int = 60):
    """Create a pybreaker CircuitBreaker if installed, else return None."""
    if pybreaker is None:
        return None
    return pybreaker.CircuitBreaker(
        fail_max=fail_max,
        reset_timeout=reset_timeout,
        name=name,
    )


# Shared circuit breakers for external boundaries
primary_llm_breaker = _build_breaker("primary_llm", fail_max=3, reset_timeout=60)
jira_api_breaker = _build_breaker("jira_cloud_api", fail_max=3, reset_timeout=60)


def _create_openai_llm(model: str, temperature: float, timeout: int):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        timeout=timeout,
        max_retries=1,  # Fail fast so fallback triggers quickly
    )


def _create_gemini_llm(model: str, temperature: float, timeout: int):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        timeout=timeout,
        max_retries=1,
    )


def _create_ollama_llm(model: str, temperature: float):
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        temperature=temperature,
    )


def get_resilient_llm(
    temperature: float = 0.0,
    timeout: int = 20,
    openai_model: Optional[str] = None,
    gemini_model: Optional[str] = None,
    ollama_model: Optional[str] = None,
) -> Any:
    """Build a LangChain chat model with automatic .with_fallbacks() failover.

    Order of preference (only providers with credentials/config enabled are added):
      1. OpenAI (OPENAI_API_KEY)
      2. Google Gemini (GOOGLE_API_KEY)
      3. Local Ollama (ENABLE_OLLAMA_FALLBACK=true, default model: llama3.2)
    """
    candidates: List[Any] = []

    if os.getenv("OPENAI_API_KEY"):
        model_name = openai_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        try:
            candidates.append(_create_openai_llm(model_name, temperature, timeout))
            logger.info("Registered OpenAI LLM candidate: %s", model_name)
        except Exception as exc:
            logger.warning("Could not initialize OpenAI LLM: %s", exc)

    if os.getenv("GOOGLE_API_KEY"):
        model_name = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        try:
            candidates.append(_create_gemini_llm(model_name, temperature, timeout))
            logger.info("Registered Gemini LLM candidate: %s", model_name)
        except Exception as exc:
            logger.warning("Could not initialize Gemini LLM: %s", exc)

    if os.getenv("ENABLE_OLLAMA_FALLBACK", "false").lower() == "true":
        model_name = ollama_model or os.getenv("OLLAMA_MODEL", "llama3.2")
        try:
            candidates.append(_create_ollama_llm(model_name, temperature))
            logger.info("Registered Ollama fallback candidate: %s", model_name)
        except Exception as exc:
            logger.warning("Could not initialize Ollama LLM: %s", exc)

    if not candidates:
        raise RuntimeError(
            "No LLM providers could be initialized. "
            "Set OPENAI_API_KEY, GOOGLE_API_KEY, or ENABLE_OLLAMA_FALLBACK=true."
        )

    primary = candidates[0]
    fallbacks = candidates[1:]
    if fallbacks:
        return primary.with_fallbacks(fallbacks)
    return primary


def call_with_breaker(breaker: Any, fn, *args, **kwargs):
    """Execute an external call (e.g., Jira API or LLM) through a circuit breaker."""
    if breaker is None:
        return fn(*args, **kwargs)
    return breaker.call(fn, *args, **kwargs)
