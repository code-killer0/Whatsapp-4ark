"""Cached Gemini 3.5 Flash Lite wrapper with thinking_budget=0, fast timeout, and single retry."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import (
    GEMINI_API_KEY,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_MODEL,
    GEMINI_THINKING_BUDGET,
    GEMINI_TIMEOUT_SECONDS,
)
from app.schemas import StructuredLLMOutput, UsageInfo

logger = logging.getLogger(__name__)


def _extract_usage(raw_message: Any) -> UsageInfo:
    """Extract input and output token counts from a LangChain AIMessage."""
    if raw_message is None:
        return UsageInfo()

    usage_meta = getattr(raw_message, "usage_metadata", None) or {}
    if isinstance(usage_meta, dict) and (
        "input_tokens" in usage_meta or "output_tokens" in usage_meta
    ):
        return UsageInfo(
            input_tokens=int(usage_meta.get("input_tokens") or 0),
            output_tokens=int(usage_meta.get("output_tokens") or 0),
        )

    resp_meta = getattr(raw_message, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage_metadata") or {}
    return UsageInfo(
        input_tokens=int(
            token_usage.get("prompt_token_count")
            or token_usage.get("input_tokens")
            or 0
        ),
        output_tokens=int(
            token_usage.get("candidates_token_count")
            or token_usage.get("output_tokens")
            or 0
        ),
    )


@lru_cache(maxsize=4)
def _get_cached_chat_model(
    api_key: str,
    thinking_budget: int,
    max_output_tokens: int,
    timeout_seconds: float,
) -> ChatGoogleGenerativeAI:
    """Instantiate and cache the single Gemini 3.5 Flash Lite client for connection reuse."""
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        max_retries=0,  # Outer retry handles backoff cleanly without hidden 6-retry stalls
        timeout=timeout_seconds,
    )


@lru_cache(maxsize=4)
def _get_cached_structured_llm(
    api_key: str,
    thinking_budget: int,
    max_output_tokens: int,
    timeout_seconds: float,
) -> Any:
    """Cache the structured-output runnable wrapping Gemini 3.5 Flash Lite."""
    chat_model = _get_cached_chat_model(
        api_key=api_key,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )
    return chat_model.with_structured_output(StructuredLLMOutput, include_raw=True)


def warm_llm_client() -> None:
    """Pre-build the cached Gemini structured-output client at server startup."""
    if not GEMINI_API_KEY:
        return
    _get_cached_structured_llm(
        api_key=GEMINI_API_KEY,
        thinking_budget=GEMINI_THINKING_BUDGET,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        timeout_seconds=GEMINI_TIMEOUT_SECONDS,
    )


def create_gemini_chat_model(
    model_name: str | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Return the cached ChatGoogleGenerativeAI client for Gemini 3.5 Flash Lite."""
    _ = model_name, temperature  # Single model enforced with fixed sampling defaults
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file before calling Gemini."
        )
    return _get_cached_chat_model(
        api_key=GEMINI_API_KEY,
        thinking_budget=GEMINI_THINKING_BUDGET,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        timeout_seconds=GEMINI_TIMEOUT_SECONDS,
    )


def invoke_structured_llm(
    system_prompt: str,
    user_prompt: str,
    model_name: str | None = None,
    llm_callable: Callable[[str, str], tuple[StructuredLLMOutput, UsageInfo]] | None = None,
    retry_backoff_seconds: float = 0.25,
) -> tuple[StructuredLLMOutput, UsageInfo]:
    """Call Gemini 3.5 Flash Lite with structured output, retrying once quickly on failure."""
    _ = model_name  # Single model enforced: gemini-3.5-flash-lite
    if llm_callable is not None:
        return llm_callable(system_prompt, user_prompt)

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file before calling Gemini."
        )

    structured_llm = _get_cached_structured_llm(
        api_key=GEMINI_API_KEY,
        thinking_budget=GEMINI_THINKING_BUDGET,
        max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        timeout_seconds=GEMINI_TIMEOUT_SECONDS,
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            result = structured_llm.invoke(messages)
            if isinstance(result, dict):
                parsed = result.get("parsed")
                raw = result.get("raw")
                if parsed is None:
                    parsing_error = result.get("parsing_error")
                    raise ValueError(f"Structured output parsing failed: {parsing_error}")
                return parsed, _extract_usage(raw)
            return result, UsageInfo()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning(
                "Gemini structured call attempt %d failed: %s", attempt + 1, exc
            )
            if attempt == 0:
                err_str = str(exc)
                # Give transient 503/429 server spikes slightly more breathing room
                delay = 1.5 if ("503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str) else retry_backoff_seconds
                time.sleep(delay)

    assert last_exc is not None
    raise last_exc
