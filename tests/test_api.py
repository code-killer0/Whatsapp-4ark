"""Unit tests for FastAPI endpoints, input sanitization, and session handling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import main
from app.main import SESSION_BUSINESS_INFO, SESSION_STORE, app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["business_name"] == "Chai & Chapters Café"


def test_business_info_endpoint() -> None:
    res = client.get("/business-info")
    assert res.status_code == 200
    body = res.json()
    assert body["business_name"] == "Chai & Chapters Café"
    assert "menu" in body


def test_root_serves_web_chat() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Chai &amp; Chapters" in res.text
    assert "Active Business Context" in res.text


def test_chat_rejects_overlong_message() -> None:
    res = client.post(
        "/chat",
        json={"session_id": "test-len", "message": "a" * 1001},
    )
    assert res.status_code == 422


def test_chat_strips_control_chars_and_tracks_history(monkeypatch) -> None:
    SESSION_STORE.clear()
    captured: list[dict] = []

    def fake_pipeline(message: str, history=None, session_id: str = "default"):
        captured.append({"message": message, "history": list(history or [])})
        return {
            "label": "enquiry",
            "language": "english",
            "reply": "Masala Chai is ₹60.",
            "needs_human": False,
            "confidence": 0.95,
            "handoff_reason": None,
            "review_nudge_added": False,
            "guardrail_issues": [],
            "usage": {"input_tokens": 50, "output_tokens": 10},
            "latency_ms": 12.3,
            "trace_url": None,
        }

    monkeypatch.setattr(main, "run_assistant_pipeline", fake_pipeline)

    res1 = client.post(
        "/chat",
        json={"session_id": "s1", "message": "Masala\x00 Chai\x07 price?"},
    )
    assert res1.status_code == 200
    assert captured[0]["message"] == "Masala Chai price?"
    assert captured[0]["history"] == []

    res2 = client.post(
        "/chat",
        json={"session_id": "s1", "message": "And Filter Coffee?"},
    )
    assert res2.status_code == 200
    assert len(captured[1]["history"]) == 2
    assert captured[1]["history"][0]["content"] == "Masala Chai price?"

    reset_res = client.post("/sessions/s1/reset")
    assert reset_res.status_code == 200
    assert "s1" not in SESSION_STORE


def test_custom_business_context_session_and_chat(monkeypatch) -> None:
    SESSION_STORE.clear()
    SESSION_BUSINESS_INFO.clear()
    seen_business_names: list[str] = []

    def fake_pipeline(
        message: str,
        history=None,
        session_id: str = "default",
        business_info=None,
    ):
        seen_business_names.append(
            (business_info or {}).get("business_name", "missing")
        )
        return {
            "label": "enquiry",
            "language": "english",
            "reply": "Haircut is ₹350 at Aura Glow Studio.",
            "needs_human": False,
            "confidence": 0.95,
            "handoff_reason": None,
            "review_nudge_added": False,
            "guardrail_issues": [],
            "usage": {"input_tokens": 60, "output_tokens": 15},
            "latency_ms": 10.0,
            "trace_url": None,
            "active_business": (business_info or {}).get("business_name"),
        }

    monkeypatch.setattr(main, "run_assistant_pipeline", fake_pipeline)

    custom_info = {
        "business_name": "Aura Glow Studio",
        "services": [{"service": "Haircut", "price_inr": 350}],
    }
    ctx_res = client.post(
        "/sessions/salon-1/context",
        json={"business_info": custom_info},
    )
    assert ctx_res.status_code == 200
    assert ctx_res.json()["business_name"] == "Aura Glow Studio"

    chat_res = client.post(
        "/chat",
        json={"session_id": "salon-1", "message": "How much for a haircut?"},
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["active_business"] == "Aura Glow Studio"
    assert seen_business_names == ["Aura Glow Studio"]

    client.post("/sessions/salon-1/reset")
    assert "salon-1" not in SESSION_BUSINESS_INFO
