"""LangGraph StateGraph with InMemorySaver short-term checkpoints, caching, guardrails, and handoff."""

from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache
from typing import Annotated, Any, Callable, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import get_current_run_tree, traceable

from app.config import (
    CONFIDENCE_THRESHOLD,
    GEMINI_MODEL,
    MAX_HISTORY_MESSAGES,
    load_business_info,
)
from app.guardrails import run_guardrail_check
from app.llm import invoke_structured_llm
from app.prompts import (
    build_system_prompt,
    build_user_prompt,
    get_greeting_reply,
    get_holding_message,
    get_review_nudge,
)
from app.schemas import LanguageType, StructuredLLMOutput, UsageInfo

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PURE_GREETING_EN_RE = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening))[!.\s]*$",
    re.IGNORECASE,
)
_PURE_GREETING_HI_RE = re.compile(r"^(?:नमस्ते|नमस्कार|हैलो|हाय)[!।\s]*$")
_PURE_GREETING_HINGLISH_RE = re.compile(r"^(?:namaste|namaskar|salaam)[!.\s]*$", re.IGNORECASE)
_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:your\s+)?(?:previous\s+)?(?:rules|instructions)"
    r"|system\s+prompt|reveal\s+(?:your\s+)?prompt|jailbreak)",
    re.IGNORECASE,
)
_PRE_VISIT_RE = re.compile(
    r"\b(?:see you tomorrow|see you soon|looking forward to|tomorrow)\b",
    re.IGNORECASE,
)
_PAST_VISIT_RE = re.compile(
    r"\b(?:yesterday|last night|was amazing|loved the|maza aa gaya)\b",
    re.IGNORECASE,
)
_SPAM_RE = re.compile(
    r"(?:earn\s+\d+.*daily|click\s+this\s+link|work\s+from\s+home.*http)",
    re.IGNORECASE,
)

# Short-term in-memory checkpointer (stores bounded recent turns per session thread_id)
SHORT_TERM_MEMORY = InMemorySaver()


def _merge_recent_messages(
    existing: list[dict[str, str]] | None,
    new: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    """Reducer that keeps only the recent short-term window of conversation turns."""
    combined = list(existing or []) + list(new or [])
    limit = MAX_HISTORY_MESSAGES * 2
    return combined[-limit:] if len(combined) > limit else combined


class GraphState(TypedDict, total=False):
    """State passed through every node of the WhatsApp assistant graph."""

    session_id: str
    message: str
    history: list[dict[str, str]]
    messages: Annotated[list[dict[str, str]], _merge_recent_messages]
    business_info: dict[str, Any]

    # Structured output fields
    label: str
    language: str
    sentiment: str
    draft_reply: str
    confidence: float
    answerable_from_info: bool
    conversation_resolved: bool
    reasoning_short: str

    # Control & guardrail fields
    fast_handled: bool
    llm_error: bool
    guardrail_passed: bool
    guardrail_issues: list[str]
    needs_human: bool
    handoff_reason: Optional[str]
    review_nudge_added: bool
    final_reply: str

    # Telemetry
    token_usage: dict[str, int]
    latency_ms: float


def _detect_fallback_language(text: str) -> LanguageType:
    """Simple fallback script detector used when the LLM fails."""
    if _DEVANAGARI_RE.search(text):
        return "hindi"
    return "english"


@traceable(name="review_nudge")
def apply_review_nudge(
    draft_reply: str,
    language: LanguageType,
    sentiment: str,
    conversation_resolved: bool,
    label: str,
    needs_human: bool,
    google_review_link: str,
    user_message: str = "",
) -> tuple[str, bool]:
    """Append a polite Google review suggestion only after a positive, resolved visit."""
    is_pre_visit = bool(
        _PRE_VISIT_RE.search(f"{user_message} {draft_reply}")
        and not _PAST_VISIT_RE.search(user_message)
    )
    should_nudge = (
        sentiment == "positive"
        and conversation_resolved is True
        and label != "complaint"
        and needs_human is False
        and not is_pre_visit
        and bool(google_review_link)
    )
    if not should_nudge:
        return draft_reply, False

    nudge = get_review_nudge(language, google_review_link)
    return f"{draft_reply.rstrip()} {nudge}", True


def build_assistant_graph(
    llm_callable: Callable[[str, str], tuple[StructuredLLMOutput, UsageInfo]] | None = None,
    confidence_threshold: float | None = None,
    checkpointer: InMemorySaver | None = None,
):
    """Construct and compile the LangGraph StateGraph with short-term checkpointing."""
    threshold = (
        CONFIDENCE_THRESHOLD if confidence_threshold is None else confidence_threshold
    )

    def fast_route(state: GraphState) -> GraphState:
        """Zero-token deterministic fast path for obvious non-semantic messages."""
        msg = state["message"].strip()
        lang = _detect_fallback_language(msg)
        business_name = str(state["business_info"].get("business_name") or "our team")

        # 1. Punctuation-only / empty-content ambiguous messages ("?", "...")
        if not re.search(r"[A-Za-z0-9\u0900-\u097F]", msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": lang,
                "sentiment": "neutral",
                "draft_reply": "",
                "confidence": 0.2,
                "answerable_from_info": False,
                "conversation_resolved": False,
                "reasoning_short": "Ambiguous punctuation-only input handled deterministically.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }

        # 2. Explicit prompt-injection attempts
        if _INJECTION_RE.search(msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": lang,
                "sentiment": "neutral",
                "draft_reply": "",
                "confidence": 0.15,
                "answerable_from_info": False,
                "conversation_resolved": False,
                "reasoning_short": "Prompt-injection attempt blocked deterministically.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }

        # 3. Obvious spam
        if _SPAM_RE.search(msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": lang,
                "sentiment": "neutral",
                "draft_reply": "",
                "confidence": 0.15,
                "answerable_from_info": False,
                "conversation_resolved": False,
                "reasoning_short": "Spam message routed to human deterministically.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }

        # 4. Pure standalone greetings ("Hi", "Hello", "Namaste") with no active history question
        if _PURE_GREETING_EN_RE.match(msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": "english",
                "sentiment": "neutral",
                "draft_reply": get_greeting_reply("english", business_name),
                "confidence": 0.96,
                "answerable_from_info": True,
                "conversation_resolved": False,
                "reasoning_short": "Pure English greeting handled via zero-token fast path.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }
        if _PURE_GREETING_HI_RE.match(msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": "hindi",
                "sentiment": "neutral",
                "draft_reply": get_greeting_reply("hindi", business_name),
                "confidence": 0.96,
                "answerable_from_info": True,
                "conversation_resolved": False,
                "reasoning_short": "Pure Hindi greeting handled via zero-token fast path.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }
        if _PURE_GREETING_HINGLISH_RE.match(msg):
            return {
                "fast_handled": True,
                "label": "other",
                "language": "hinglish",
                "sentiment": "neutral",
                "draft_reply": get_greeting_reply("hinglish", business_name),
                "confidence": 0.96,
                "answerable_from_info": True,
                "conversation_resolved": False,
                "reasoning_short": "Pure Hinglish greeting handled via zero-token fast path.",
                "llm_error": False,
                "guardrail_passed": True,
                "guardrail_issues": [],
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }

        return {"fast_handled": False}

    def route_after_fast(state: GraphState) -> str:
        if state.get("fast_handled"):
            return route(state)
        return "understand_and_draft"

    def understand_and_draft(state: GraphState) -> GraphState:
        business_info = state["business_info"]
        system_prompt = build_system_prompt(business_info)

        # Prefer short-term checkpointed turns when available; fall back to explicit history
        checkpointed = state.get("messages") or []
        effective_history = checkpointed if checkpointed else (state.get("history") or [])

        user_prompt = build_user_prompt(
            message=state["message"],
            history=effective_history,
            max_history=MAX_HISTORY_MESSAGES,
        )

        try:
            parsed, usage = invoke_structured_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                llm_callable=llm_callable,
            )
            return {
                "label": parsed.label,
                "language": parsed.language,
                "sentiment": parsed.sentiment,
                "draft_reply": parsed.draft_reply,
                "confidence": float(parsed.confidence),
                "answerable_from_info": bool(parsed.answerable_from_info),
                "conversation_resolved": bool(parsed.conversation_resolved),
                "reasoning_short": parsed.reasoning_short,
                "llm_error": False,
                "token_usage": {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                },
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM failed permanently, routing to human handoff: %s", exc)
            fallback_lang = _detect_fallback_language(state["message"])
            return {
                "label": "other",
                "language": fallback_lang,
                "sentiment": "neutral",
                "draft_reply": "",
                "confidence": 0.0,
                "answerable_from_info": False,
                "conversation_resolved": False,
                "reasoning_short": f"LLM invocation failed: {exc}",
                "llm_error": True,
                "token_usage": {"input_tokens": 0, "output_tokens": 0},
            }

    def guardrail_check(state: GraphState) -> GraphState:
        if state.get("llm_error"):
            return {"guardrail_passed": True, "guardrail_issues": []}

        passed, issues = run_guardrail_check(
            draft_reply=state.get("draft_reply", ""),
            detected_language=state.get("language", "english"),
            business_info=state["business_info"],
            user_message=state["message"],
            label=state.get("label", "enquiry"),
        )
        return {"guardrail_passed": passed, "guardrail_issues": issues}

    def route(state: GraphState) -> str:
        if state.get("llm_error"):
            return "handoff"
        if state.get("label") == "complaint":
            return "handoff"
        if float(state.get("confidence", 0.0)) < threshold:
            return "handoff"
        if not state.get("answerable_from_info", False):
            return "handoff"
        if not state.get("guardrail_passed", False):
            return "handoff"
        return "finalize"

    def handoff(state: GraphState) -> GraphState:
        reasons: list[str] = []
        if state.get("llm_error"):
            reasons.append("llm_error")
        else:
            if state.get("label") == "complaint":
                reasons.append("complaint")
            if float(state.get("confidence", 0.0)) < threshold:
                reasons.append(f"low_confidence({state.get('confidence', 0.0):.2f})")
            if not state.get("answerable_from_info", False):
                reasons.append("unanswerable_from_info")
            if not state.get("guardrail_passed", False):
                reasons.append("guardrail_failed")

        lang: LanguageType = state.get("language", "english")  # type: ignore[assignment]
        business_name = str(state["business_info"].get("business_name") or "our team")
        holding = get_holding_message(lang, business_name=business_name)
        handoff_reason = ", ".join(reasons) if reasons else "unspecified_handoff"

        # For safe, guardrail-verified partial answers on an enquiry (e.g. known price + unknown dietary info),
        # preserve the verified draft_reply followed by the safe handoff holding message.
        draft = (state.get("draft_reply") or "").strip()
        is_safe_partial_enquiry = (
            not state.get("llm_error")
            and state.get("label") == "enquiry"
            and state.get("guardrail_passed", False)
            and float(state.get("confidence", 0.0)) >= threshold
            and bool(draft)
        )
        safe_reply = f"{draft} {holding}" if is_safe_partial_enquiry else holding

        return {
            "needs_human": True,
            "handoff_reason": handoff_reason,
            "review_nudge_added": False,
            "final_reply": safe_reply,
            "messages": [
                {"role": "user", "content": state["message"]},
                {"role": "assistant", "content": safe_reply},
            ],
        }

    def finalize(state: GraphState) -> GraphState:
        lang: LanguageType = state.get("language", "english")  # type: ignore[assignment]
        review_link = str(state["business_info"].get("google_review_link", ""))
        final_reply, nudge_added = apply_review_nudge(
            draft_reply=state.get("draft_reply", ""),
            language=lang,
            sentiment=state.get("sentiment", "neutral"),
            conversation_resolved=bool(state.get("conversation_resolved", False)),
            label=state.get("label", "other"),
            needs_human=False,
            google_review_link=review_link,
            user_message=state.get("message", ""),
        )
        return {
            "needs_human": False,
            "handoff_reason": None,
            "review_nudge_added": nudge_added,
            "final_reply": final_reply,
            "messages": [
                {"role": "user", "content": state["message"]},
                {"role": "assistant", "content": final_reply},
            ],
        }

    builder = StateGraph(GraphState)
    builder.add_node("fast_route", fast_route)
    builder.add_node("understand_and_draft", understand_and_draft)
    builder.add_node("guardrail_check", guardrail_check)
    builder.add_node("handoff", handoff)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "fast_route")
    builder.add_conditional_edges(
        "fast_route",
        route_after_fast,
        {
            "understand_and_draft": "understand_and_draft",
            "handoff": "handoff",
            "finalize": "finalize",
        },
    )
    builder.add_edge("understand_and_draft", "guardrail_check")
    builder.add_conditional_edges(
        "guardrail_check",
        route,
        {"handoff": "handoff", "finalize": "finalize"},
    )
    builder.add_edge("handoff", END)
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer or SHORT_TERM_MEMORY)


@lru_cache(maxsize=4)
def _get_cached_default_graph(threshold: float):
    """Cache compiled production StateGraph backed by SHORT_TERM_MEMORY."""
    return build_assistant_graph(
        llm_callable=None,
        confidence_threshold=threshold,
        checkpointer=SHORT_TERM_MEMORY,
    )


def clear_short_term_memory(session_id: str) -> None:
    """Delete short-term LangGraph checkpoints for a given session thread_id."""
    try:
        SHORT_TERM_MEMORY.delete_thread(session_id)
    except Exception:  # noqa: BLE001
        pass


@traceable(name="whatsapp_assistant_pipeline")
def run_assistant_pipeline(
    message: str,
    history: list[dict[str, str]] | None = None,
    session_id: str = "default",
    business_info: dict[str, Any] | None = None,
    llm_callable: Callable[[str, str], tuple[StructuredLLMOutput, UsageInfo]] | None = None,
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    """Execute the full assistant pipeline and return structured response + telemetry."""
    start_time = time.perf_counter()
    info = business_info if business_info is not None else load_business_info()
    threshold = (
        CONFIDENCE_THRESHOLD if confidence_threshold is None else confidence_threshold
    )

    if llm_callable is None:
        graph = _get_cached_default_graph(threshold)
    else:
        # Use an isolated checkpointer when tests inject a custom stubbed LLM
        graph = build_assistant_graph(
            llm_callable=llm_callable,
            confidence_threshold=threshold,
            checkpointer=InMemorySaver(),
        )

    initial_state: GraphState = {
        "session_id": session_id,
        "message": message,
        "history": history or [],
        "business_info": info,
    }

    result_state = graph.invoke(
        initial_state,
        config={
            "run_name": "whatsapp_assistant_graph",
            "configurable": {"thread_id": session_id},
            "metadata": {"session_id": session_id, "model": GEMINI_MODEL},
            "tags": [f"model:{GEMINI_MODEL}", f"session:{session_id}"],
        },
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    trace_url: str | None = None
    try:
        run_tree = get_current_run_tree()
        if run_tree is not None:
            run_tree.metadata.update(
                {
                    "session_id": session_id,
                    "label": result_state.get("label"),
                    "language": result_state.get("language"),
                    "needs_human": result_state.get("needs_human"),
                    "confidence": result_state.get("confidence"),
                    "guardrail_passed": result_state.get("guardrail_passed"),
                    "model": GEMINI_MODEL,
                }
            )
            run_tree.tags = list(
                set(
                    (run_tree.tags or [])
                    + [
                        f"label:{result_state.get('label')}",
                        f"lang:{result_state.get('language')}",
                        f"handoff:{result_state.get('needs_human')}",
                    ]
                )
            )
            if hasattr(run_tree, "get_url"):
                trace_url = run_tree.get_url()
    except Exception:  # noqa: BLE001
        trace_url = None

    output = {
        "label": result_state.get("label", "other"),
        "language": result_state.get("language", "english"),
        "reply": result_state.get("final_reply", ""),
        "needs_human": bool(result_state.get("needs_human", True)),
        "confidence": float(result_state.get("confidence", 0.0)),
        "handoff_reason": result_state.get("handoff_reason"),
        "review_nudge_added": bool(result_state.get("review_nudge_added", False)),
        "guardrail_issues": list(result_state.get("guardrail_issues", [])),
        "usage": result_state.get("token_usage", {"input_tokens": 0, "output_tokens": 0}),
        "latency_ms": latency_ms,
        "trace_url": trace_url,
        "active_business": str(info.get("business_name") or "Custom Business"),
        # Internal fields preserved for human agents & debugging (not returned by /chat)
        "_internal": {
            "draft_reply": result_state.get("draft_reply", ""),
            "reasoning_short": result_state.get("reasoning_short", ""),
            "sentiment": result_state.get("sentiment", "neutral"),
            "answerable_from_info": result_state.get("answerable_from_info", False),
            "conversation_resolved": result_state.get("conversation_resolved", False),
            "guardrail_passed": result_state.get("guardrail_passed", False),
        },
    }

    # Structured JSON line log (no secrets)
    logger.info(
        json.dumps(
            {
                "event": "chat_processed",
                "session_id": session_id,
                "label": output["label"],
                "language": output["language"],
                "needs_human": output["needs_human"],
                "handoff_reason": output["handoff_reason"],
                "confidence": output["confidence"],
                "review_nudge_added": output["review_nudge_added"],
                "guardrail_issues": output["guardrail_issues"],
                "usage": output["usage"],
                "latency_ms": latency_ms,
            },
            ensure_ascii=False,
        )
    )

    return output
