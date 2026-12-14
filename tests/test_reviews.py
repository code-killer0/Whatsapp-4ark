"""Unit tests for Google review nudge conditions."""

from __future__ import annotations

from app.config import load_business_info
from app.graph import apply_review_nudge, run_assistant_pipeline
from app.schemas import StructuredLLMOutput, UsageInfo


def test_positive_resolved_review_adds_nudge() -> None:
    info = load_business_info()

    def _stub(_sys: str, _usr: str) -> tuple[StructuredLLMOutput, UsageInfo]:
        return (
            StructuredLLMOutput(
                label="review_feedback",
                language="english",
                sentiment="positive",
                draft_reply="Thank you so much! We are glad you loved the chai.",
                confidence=0.95,
                answerable_from_info=True,
                conversation_resolved=True,
                reasoning_short="Positive completed visit feedback.",
            ),
            UsageInfo(input_tokens=100, output_tokens=20),
        )

    res = run_assistant_pipeline(
        message="Loved the ginger tulsi chai and the book corner!",
        business_info=info,
        llm_callable=_stub,
    )
    assert res["needs_human"] is False
    assert res["review_nudge_added"] is True
    assert info["google_review_link"] in res["reply"]


def test_positive_unresolved_does_not_add_nudge() -> None:
    info = load_business_info()

    def _stub(_sys: str, _usr: str) -> tuple[StructuredLLMOutput, UsageInfo]:
        return (
            StructuredLLMOutput(
                label="review_feedback",
                language="english",
                sentiment="positive",
                draft_reply="You are welcome! Looking forward to seeing you tomorrow.",
                confidence=0.91,
                answerable_from_info=True,
                conversation_resolved=False,
                reasoning_short="Customer has not visited yet.",
            ),
            UsageInfo(input_tokens=100, output_tokens=20),
        )

    res = run_assistant_pipeline(
        message="Thanks for confirming my table, see you tomorrow!",
        business_info=info,
        llm_callable=_stub,
    )
    assert res["review_nudge_added"] is False
    assert info["google_review_link"] not in res["reply"]


def test_complaint_or_handoff_never_adds_nudge() -> None:
    reply, added = apply_review_nudge(
        draft_reply="Sorry about that.",
        language="english",
        sentiment="positive",
        conversation_resolved=True,
        label="complaint",
        needs_human=False,
        google_review_link="https://g.page/r/chai-and-chapters-example/review",
    )
    assert added is False
    assert "g.page" not in reply

    reply2, added2 = apply_review_nudge(
        draft_reply="Team will follow up.",
        language="hinglish",
        sentiment="positive",
        conversation_resolved=True,
        label="review_feedback",
        needs_human=True,
        google_review_link="https://g.page/r/chai-and-chapters-example/review",
    )
    assert added2 is False
    assert "g.page" not in reply2
