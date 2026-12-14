"""FastAPI server for the Chai & Chapters WhatsApp AI Assistant."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import (
    CONFIDENCE_THRESHOLD,
    GEMINI_MODEL,
    MAX_HISTORY_MESSAGES,
    MAX_MESSAGE_LENGTH,
    load_business_info,
)
from app.doc_parser import parse_uploaded_business_file
from app.graph import (
    _get_cached_default_graph,
    clear_short_term_memory,
    run_assistant_pipeline,
)
from app.llm import warm_llm_client
from app.schemas import (
    BusinessContextRequest,
    ChatRequest,
    ChatResponse,
    UsageInfo,
    WhatsAppWebhookPayload,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)

# Control characters excluding common whitespace (\t, \n, \r)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MAX_BUSINESS_INFO_CHARS = 50_000

STATIC_DIR = Path(__file__).resolve().parent / "static"

# In-memory session stores keyed by session_id (note in README: production uses Redis/DB)
SESSION_STORE: dict[str, list[dict[str, str]]] = defaultdict(list)
SESSION_BUSINESS_INFO: dict[str, dict[str, Any]] = {}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-warm business info, compiled LangGraph, and Gemini client on startup."""
    try:
        load_business_info()
        _get_cached_default_graph(CONFIDENCE_THRESHOLD)
        warm_llm_client()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Startup warmup skipped: %s", exc)
    yield


app = FastAPI(
    title="Chai & Chapters WhatsApp AI Assistant",
    description="WhatsApp AI assistant for local businesses using LangGraph, Gemini, and deterministic guardrails.",
    version="1.0.0",
    lifespan=lifespan,
)


def sanitize_message(raw_message: str) -> str:
    """Strip control characters and validate non-empty length <= MAX_MESSAGE_LENGTH."""
    cleaned = _CONTROL_CHAR_RE.sub("", raw_message).strip()
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty after stripping control characters.",
        )
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Message exceeds maximum length of {MAX_MESSAGE_LENGTH} characters.",
        )
    return cleaned


def validate_business_info(info: dict[str, Any]) -> dict[str, Any]:
    """Validate user-supplied business context JSON object and enforce size limit."""
    if not info:
        raise HTTPException(
            status_code=422,
            detail="business_info cannot be an empty JSON object.",
        )
    serialized = json.dumps(info, ensure_ascii=False)
    if len(serialized) > MAX_BUSINESS_INFO_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"business_info exceeds maximum size of {MAX_BUSINESS_INFO_CHARS} characters.",
        )
    return info


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint."""
    info = load_business_info()
    return {
        "status": "ok",
        "business_name": info.get("business_name", "Unknown"),
        "model": GEMINI_MODEL,
    }


@app.get("/business-info")
def get_default_business_info() -> dict[str, Any]:
    """Return the default business info JSON loaded from data/business.json."""
    return load_business_info()


@app.get("/")
def serve_web_chat() -> FileResponse:
    """Serve the single-page web chat UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web chat UI not found.")
    return FileResponse(index_path)


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Process an incoming customer message and return a grounded assistant response."""
    clean_message = sanitize_message(payload.message)
    session_id = payload.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id cannot be blank.")

    if payload.business_info is not None:
        SESSION_BUSINESS_INFO[session_id] = validate_business_info(payload.business_info)

    custom_info = SESSION_BUSINESS_INFO.get(session_id)
    history = list(SESSION_STORE[session_id][-MAX_HISTORY_MESSAGES:])

    pipeline_kwargs: dict[str, Any] = {
        "message": clean_message,
        "history": history,
        "session_id": session_id,
    }
    if custom_info is not None:
        pipeline_kwargs["business_info"] = custom_info

    result = run_assistant_pipeline(**pipeline_kwargs)

    # Append turn to in-memory session store
    SESSION_STORE[session_id].append({"role": "user", "content": clean_message})
    SESSION_STORE[session_id].append({"role": "assistant", "content": result["reply"]})
    # Bound per-session memory to recent turns
    if len(SESSION_STORE[session_id]) > MAX_HISTORY_MESSAGES * 4:
        SESSION_STORE[session_id] = SESSION_STORE[session_id][-(MAX_HISTORY_MESSAGES * 2):]

    default_name = load_business_info().get("business_name", "Unknown")
    active_name = (
        custom_info.get("business_name", "Custom Business")
        if custom_info is not None
        else result.get("active_business", default_name)
    )

    return ChatResponse(
        label=result["label"],
        language=result["language"],
        reply=result["reply"],
        needs_human=result["needs_human"],
        confidence=result["confidence"],
        handoff_reason=result["handoff_reason"],
        review_nudge_added=result["review_nudge_added"],
        guardrail_issues=result["guardrail_issues"],
        usage=UsageInfo(**result["usage"]),
        latency_ms=result["latency_ms"],
        trace_url=result["trace_url"],
        active_business=active_name,
    )


@app.post("/sessions/{session_id}/context")
def set_session_context(
    session_id: str,
    payload: BusinessContextRequest,
) -> dict[str, Any]:
    """Attach or update custom business info for a mock-test chat session."""
    clean_sid = session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=422, detail="session_id cannot be blank.")
    validated = validate_business_info(payload.business_info)
    SESSION_BUSINESS_INFO[clean_sid] = validated
    return {
        "status": "updated",
        "session_id": clean_sid,
        "business_name": validated.get("business_name", "Custom Business"),
    }


@app.post("/sessions/{session_id}/upload")
async def upload_session_context_file(
    session_id: str,
    file: UploadFile = File(...),
    business_name: str = Form(""),
    business_type: str = Form(""),
    google_review_link: str = Form(""),
) -> dict[str, Any]:
    """Parse an uploaded PDF, DOCX, TXT, MD, or JSON file and activate it for this session."""
    clean_sid = session_id.strip()
    if not clean_sid:
        raise HTTPException(status_code=422, detail="session_id cannot be blank.")

    raw_bytes = await file.read()
    try:
        parsed_info = parse_uploaded_business_file(
            filename=file.filename or "business.txt",
            raw_bytes=raw_bytes,
            business_name=business_name,
            business_type=business_type,
            google_review_link=google_review_link,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    validated = validate_business_info(parsed_info)
    SESSION_BUSINESS_INFO[clean_sid] = validated
    return {
        "status": "uploaded",
        "session_id": clean_sid,
        "filename": file.filename,
        "business_name": validated.get("business_name", "Custom Business"),
        "business_info": validated,
    }


@app.post("/sessions/{session_id}/reset")
def reset_session(session_id: str) -> dict[str, str]:
    """Clear in-memory conversation history, short-term checkpoints, and custom context."""
    SESSION_STORE.pop(session_id, None)
    SESSION_BUSINESS_INFO.pop(session_id, None)
    clear_short_term_memory(session_id)
    return {"status": "reset", "session_id": session_id}


@app.post("/webhook/whatsapp")
def whatsapp_webhook_stub(payload: WhatsAppWebhookPayload) -> dict[str, Any]:
    """OPTIONAL UNTESTED STUB: Maps a WhatsApp Cloud API webhook payload to POST /chat pipeline.

    Marked as untested — meant only to illustrate how WhatsApp Cloud API events
    would connect to `run_assistant_pipeline` in production.
    """
    try:
        changes = payload.entry[0]["changes"][0]["value"]
        messages = changes.get("messages", [])
        if not messages:
            return {"status": "ignored", "reason": "no_messages", "untested_stub": True}
        msg_obj = messages[0]
        sender = str(msg_obj.get("from", "whatsapp-unknown"))
        body = str(msg_obj.get("text", {}).get("body", ""))
    except (IndexError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid WhatsApp Cloud API payload structure: {exc}",
        ) from exc

    clean_message = sanitize_message(body)
    session_id = f"wa:{sender}"
    history = list(SESSION_STORE[session_id][-MAX_HISTORY_MESSAGES:])
    result = run_assistant_pipeline(
        message=clean_message,
        history=history,
        session_id=session_id,
    )
    SESSION_STORE[session_id].append({"role": "user", "content": clean_message})
    SESSION_STORE[session_id].append({"role": "assistant", "content": result["reply"]})

    return {
        "status": "processed",
        "untested_stub": True,
        "recipient": sender,
        "response": ChatResponse(
            label=result["label"],
            language=result["language"],
            reply=result["reply"],
            needs_human=result["needs_human"],
            confidence=result["confidence"],
            handoff_reason=result["handoff_reason"],
            review_nudge_added=result["review_nudge_added"],
            guardrail_issues=result["guardrail_issues"],
            usage=UsageInfo(**result["usage"]),
            latency_ms=result["latency_ms"],
            trace_url=result["trace_url"],
        ).model_dump(),
    }
