"""Custom DeepEvalBaseLLM wrapper around Gemini 3.5 Flash Lite for LLM-as-a-judge evaluation."""

from __future__ import annotations

from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_THINKING_BUDGET,
    GEMINI_TIMEOUT_SECONDS,
)


class GeminiDeepEvalJudge(DeepEvalBaseLLM):
    """DeepEval judge model backed by Gemini 3.5 Flash Lite, tracking judge tokens separately."""

    def __init__(self, model_name: str | None = None):
        _ = model_name  # Single model enforced: gemini-3.5-flash-lite
        self.model_name = GEMINI_MODEL
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.calls = 0
        super().__init__(model=self.model_name)

    def load_model(self) -> ChatGoogleGenerativeAI:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required to run the DeepEval Gemini judge.")
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            thinking_budget=GEMINI_THINKING_BUDGET,
            max_retries=1,
            timeout=GEMINI_TIMEOUT_SECONDS,
        )

    def _record_usage(self, response: Any) -> None:
        self.calls += 1
        usage_meta = getattr(response, "usage_metadata", None) or {}
        if isinstance(usage_meta, dict):
            self.total_input_tokens += int(usage_meta.get("input_tokens") or 0)
            self.total_output_tokens += int(usage_meta.get("output_tokens") or 0)

    def generate(self, prompt: str, schema: Any = None) -> Any:
        client = self.model or self.load_model()
        if schema is not None:
            structured = client.with_structured_output(schema, include_raw=True)
            res = structured.invoke(prompt)
            if isinstance(res, dict):
                self._record_usage(res.get("raw"))
                return res.get("parsed")
            return res
        response = client.invoke(prompt)
        self._record_usage(response)
        return str(response.content)

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        client = self.model or self.load_model()
        if schema is not None:
            structured = client.with_structured_output(schema, include_raw=True)
            res = await structured.ainvoke(prompt)
            if isinstance(res, dict):
                self._record_usage(res.get("raw"))
                return res.get("parsed")
            return res
        response = await client.ainvoke(prompt)
        self._record_usage(response)
        return str(response.content)

    def get_model_name(self) -> str:
        return self.model_name
