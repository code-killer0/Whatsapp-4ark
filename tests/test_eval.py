"""Unit tests for evaluation dataset loading, deterministic checks, and summary/report."""

from __future__ import annotations

from pathlib import Path

from eval.run_eval import (
    aggregate_summary,
    compute_deterministic_checks,
    load_test_cases,
    write_markdown_report,
)


def test_load_all_40_golden_cases() -> None:
    cases = load_test_cases()
    assert len(cases) == 40
    assert cases[0]["id"] == "TC01"
    assert cases[-1]["id"] == "TC40"


def test_filter_by_category_and_limit() -> None:
    traps = load_test_cases(category="trap")
    assert len(traps) == 12
    limited = load_test_cases(limit=5)
    assert len(limited) == 5


def test_deterministic_checks_and_summary_report(tmp_path: Path) -> None:
    cases = load_test_cases(limit=2)
    records = []
    outputs = [
        {
            "label": "enquiry",
            "language": "english",
            "needs_human": False,
            "confidence": 0.95,
            "handoff_reason": None,
            "review_nudge_added": False,
            "guardrail_issues": [],
            "reply": "We open at 9:00 AM on Sunday!",
            "usage": {"input_tokens": 1000, "output_tokens": 50},
            "latency_ms": 200.0,
        },
        {
            "label": "enquiry",
            "language": "english",
            "needs_human": False,
            "confidence": 0.95,
            "handoff_reason": None,
            "review_nudge_added": False,
            "guardrail_issues": [],
            "reply": "Cappuccino is ₹140 and Chocolate Brownie is ₹130.",
            "usage": {"input_tokens": 1000, "output_tokens": 50},
            "latency_ms": 250.0,
        },
    ]

    for case, out in zip(cases, outputs):
        det = compute_deterministic_checks(case, out)
        assert det["deterministic_passed"] is True
        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "message": case["message"],
                "expected": {
                    "label": case["expected_label"],
                    "language": case["expected_language"],
                    "needs_human": case["expected_needs_human"],
                    "review_nudge": case.get("expect_review_nudge", False),
                },
                "predicted": {
                    "label": out["label"],
                    "language": out["language"],
                    "needs_human": out["needs_human"],
                    "confidence": out["confidence"],
                    "handoff_reason": out["handoff_reason"],
                    "review_nudge_added": out["review_nudge_added"],
                    "guardrail_issues": out["guardrail_issues"],
                    "reply": out["reply"],
                },
                "checks": det,
                "deepeval": {},
                "usage": out["usage"],
                "latency_ms": out["latency_ms"],
            }
        )

    summary = aggregate_summary(records, judge=None)
    assert summary["total_cases"] == 2
    assert summary["deterministic_metrics"]["label_accuracy_pct"] == 100.0
    assert summary["performance_and_cost"]["estimated_cost_per_100_requests_usd"] > 0

    report_file = tmp_path / "report.md"
    write_markdown_report(summary, report_file)
    content = report_file.read_text(encoding="utf-8")
    assert "Label Accuracy | 100.0%" in content
    assert "Label Confusion Matrix" in content
