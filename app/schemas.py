"""Pydantic v2 schemas for structured LLM output, API requests, and responses."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

LabelType = Literal[
    "enquiry",
    "booking_request",
    "complaint",
    "review_feedback",
    "other",
]
LanguageType = Literal["english", "hindi", "hinglish"]
SentimentType = Literal["positive", "neutral", "negative"]


class HistoryMessage(BaseModel):
    """Single message in the conversation history."""

    role: Literal["user", "assistant"]
    content: str


class StructuredLLMOutput(BaseModel):
    """Single structured output returned by the understand_and_draft Gemini call."""

    label: LabelType = Field(
        description="enquiry, booking_request, complaint, review_feedback, or other."
    )
    language: LanguageType = Field(
        description="english, hindi (Devanagari), or hinglish (Romanised)."
    )
    sentiment: SentimentType = Field(
        description="positive, neutral, or negative."
    )
    draft_reply: str = Field(
        description="1-4 sentence WhatsApp reply (no markdown) matching customer language, strictly from BUSINESS_INFO."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated confidence [0,1]; <0.70 if ambiguous, out-of-scope, mixed, or injection.",
    )
    answerable_from_info: bool = Field(
        description="True only if fully answerable from BUSINESS_INFO."
    )
    conversation_resolved: bool = Field(
        description="True only for positive post-visit praise/thanks with no pending action."
    )
    reasoning_short: str = Field(
        description="One short sentence explaining label and confidence."
    )


class UsageInfo(BaseModel):
    """Token counts for the assistant LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1)
    business_info: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional custom business info JSON for dynamic mock testing.",
    )


class BusinessContextRequest(BaseModel):
    """Request body for POST /sessions/{session_id}/context."""

    business_info: dict[str, Any]


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    label: LabelType
    language: LanguageType
    reply: str
    needs_human: bool
    confidence: float = Field(ge=0.0, le=1.0)
    handoff_reason: Optional[str] = None
    review_nudge_added: bool = False
    guardrail_issues: list[str] = Field(default_factory=list)
    usage: UsageInfo = Field(default_factory=UsageInfo)
    latency_ms: float = 0.0
    trace_url: Optional[str] = None
    active_business: Optional[str] = None


class WhatsAppWebhookPayload(BaseModel):
    """Minimal schema for the optional untested WhatsApp Cloud API webhook stub."""

    object: str = "whatsapp_business_account"
    entry: list[dict[str, Any]] = Field(default_factory=list)
