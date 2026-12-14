"""Application configuration, pricing table, and business info loader."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env from project root if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Single-model configuration: Gemini 3.5 Flash Lite only
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_JUDGE_MODEL: str = GEMINI_MODEL
# gemini-3.5-flash-lite rejects thinking_budget=0 (400 INVALID_ARGUMENT); 64 is fast & reliable
GEMINI_THINKING_BUDGET: int = max(1, int(os.getenv("GEMINI_THINKING_BUDGET", "64")))
GEMINI_TIMEOUT_SECONDS: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "25.0"))
GEMINI_MAX_OUTPUT_TOKENS: int = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "450"))

# Pipeline behaviour
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "6"))
MAX_MESSAGE_LENGTH: int = 1000

# Data & Eval paths
BUSINESS_INFO_PATH: Path = Path(
    os.getenv("BUSINESS_INFO_PATH", str(PROJECT_ROOT / "data" / "business.json"))
)
TEST_CASES_PATH: Path = PROJECT_ROOT / "eval" / "test_cases.json"

# LangSmith settings
LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
LANGSMITH_API_KEY: str = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "whatsapp-assistant-4arks")

# Paid Gemini API pricing in USD per 1,000,000 tokens (used for cost estimation
# even when running on the free tier). Easily editable.
PRICING: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input_per_1m": 0.10, "output_per_1m": 0.40},
}


def get_model_pricing(model_name: str | None = None) -> dict[str, float]:
    """Return per-1M-token pricing dict for Gemini 3.5 Flash Lite."""
    _ = model_name
    return PRICING["gemini-3.5-flash-lite"]


def estimate_cost_usd(
    avg_input_tokens: float,
    avg_output_tokens: float,
    num_requests: int = 100,
    model_name: str | None = None,
) -> float:
    """Compute estimated USD cost for `num_requests` using configured paid pricing."""
    pricing = get_model_pricing(model_name)
    input_cost = (avg_input_tokens / 1_000_000) * pricing["input_per_1m"]
    output_cost = (avg_output_tokens / 1_000_000) * pricing["output_per_1m"]
    return (input_cost + output_cost) * num_requests


@lru_cache(maxsize=1)
def load_business_info() -> dict[str, Any]:
    """Load and cache the café business info JSON from disk."""
    with BUSINESS_INFO_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
