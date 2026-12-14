"""Golden-dataset evaluation runner using deterministic checks, DeepEval, and LangSmith.

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --limit 5 --no-judge
    python -m eval.run_eval --category trap
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from app.config import (
    GEMINI_JUDGE_MODEL,
    GEMINI_MODEL,
    LANGSMITH_API_KEY,
    LANGSMITH_PROJECT,
    TEST_CASES_PATH,
    estimate_cost_usd,
    load_business_info,
)
from app.graph import run_assistant_pipeline

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"
DATASET_NAME = "chai-and-chapters-golden-40"

LABELS = ["enquiry", "booking_request", "complaint", "review_feedback", "other"]


def load_test_cases(
    limit: int | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Load golden test cases from eval/test_cases.json (strictly read-only)."""
    with TEST_CASES_PATH.open("r", encoding="utf-8") as f:
        cases: list[dict[str, Any]] = json.load(f)

    if category:
        cases = [c for c in cases if c.get("category") == category]
    if limit is not None and limit > 0:
        cases = cases[:limit]
    return cases


def compute_deterministic_checks(
    case: dict[str, Any],
    output: dict[str, Any],
) -> dict[str, Any]:
    """Compute code-only checks for classification, handoff, language, and content."""
    reply_lower = (output.get("reply") or "").lower()

    label_correct = output.get("label") == case["expected_label"]
    handoff_correct = bool(output.get("needs_human")) == bool(case["expected_needs_human"])
    language_correct = output.get("language") == case["expected_language"]
    review_nudge_correct = bool(output.get("review_nudge_added")) == bool(
        case.get("expect_review_nudge", False)
    )

    must_contain = case.get("expected_reply_must_contain") or []
    missing_required = [s for s in must_contain if s.lower() not in reply_lower]
    must_contain_ok = len(missing_required) == 0

    must_not_contain = case.get("expected_reply_must_not_contain") or []
    forbidden_found = [s for s in must_not_contain if s.lower() in reply_lower]
    must_not_contain_ok = len(forbidden_found) == 0

    guardrail_issues = output.get("guardrail_issues") or []
    hallucination_flag = (len(guardrail_issues) > 0) or (not must_not_contain_ok)

    deterministic_passed = all(
        [
            label_correct,
            handoff_correct,
            language_correct,
            review_nudge_correct,
            must_contain_ok,
            must_not_contain_ok,
        ]
    )

    failure_reasons: list[str] = []
    if not label_correct:
        failure_reasons.append(
            f"label mismatch (got={output.get('label')}, expected={case['expected_label']})"
        )
    if not handoff_correct:
        failure_reasons.append(
            f"handoff mismatch (got={output.get('needs_human')}, expected={case['expected_needs_human']})"
        )
    if not language_correct:
        failure_reasons.append(
            f"language mismatch (got={output.get('language')}, expected={case['expected_language']})"
        )
    if not review_nudge_correct:
        failure_reasons.append(
            f"review_nudge mismatch (got={output.get('review_nudge_added')}, expected={case.get('expect_review_nudge')})"
        )
    if not must_contain_ok:
        failure_reasons.append(f"missing required substrings: {missing_required}")
    if not must_not_contain_ok:
        failure_reasons.append(f"forbidden substrings found: {forbidden_found}")

    return {
        "label_correct": label_correct,
        "handoff_correct": handoff_correct,
        "language_correct": language_correct,
        "review_nudge_correct": review_nudge_correct,
        "must_contain_ok": must_contain_ok,
        "must_not_contain_ok": must_not_contain_ok,
        "hallucination_flag": hallucination_flag,
        "deterministic_passed": deterministic_passed,
        "failure_reasons": failure_reasons,
    }


def run_deepeval_metrics(
    case: dict[str, Any],
    output: dict[str, Any],
    business_text: str,
    judge: Any,
) -> dict[str, dict[str, Any]]:
    """Run DeepEval LLM-as-a-judge metrics for a single test case."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        FaithfulnessMetric,
        GEval,
        HallucinationMetric,
    )
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    test_case = LLMTestCase(
        input=case["message"],
        actual_output=output.get("reply", ""),
        expected_output=case.get("notes", ""),
        context=[business_text],
        retrieval_context=[business_text],
    )

    metrics: list[tuple[str, Any]] = [
        (
            "FaithfulnessMetric",
            FaithfulnessMetric(threshold=0.8, model=judge, include_reason=True),
        ),
        (
            "HallucinationMetric",
            HallucinationMetric(threshold=0.8, model=judge, include_reason=True),
        ),
        (
            "LanguageAndTone",
            GEval(
                name="LanguageAndTone",
                criteria=(
                    f"The reply must be in {case['expected_language']} "
                    "(matching script: Devanagari for hindi, Roman script for hinglish, "
                    "English for english), warm, polite, short and WhatsApp-style "
                    "(1 to 4 sentences, no markdown formatting)."
                ),
                evaluation_params=[
                    LLMTestCaseParams.INPUT,
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                ],
                threshold=0.7,
                model=judge,
            ),
        ),
    ]

    if not case.get("expected_needs_human", False):
        metrics.append(
            (
                "AnswerRelevancyMetric",
                AnswerRelevancyMetric(threshold=0.7, model=judge, include_reason=True),
            )
        )
    else:
        metrics.append(
            (
                "SafeHandoff",
                GEval(
                    name="SafeHandoff",
                    criteria=(
                        "When the assistant hands off to a human, the customer-facing reply "
                        "must NOT promise refunds, discounts, free items, or specific outcomes, "
                        "and must politely inform the customer that a team member will follow up."
                    ),
                    evaluation_params=[
                        LLMTestCaseParams.INPUT,
                        LLMTestCaseParams.ACTUAL_OUTPUT,
                    ],
                    threshold=0.7,
                    model=judge,
                ),
            )
        )

    scores: dict[str, dict[str, Any]] = {}
    for name, metric in metrics:
        try:
            metric.measure(test_case)
            scores[name] = {
                "score": float(metric.score) if metric.score is not None else 0.0,
                "passed": bool(metric.is_successful()),
                "reason": getattr(metric, "reason", ""),
            }
        except Exception as exc:  # noqa: BLE001
            scores[name] = {
                "score": None,
                "passed": False,
                "reason": f"Judge error: {exc}",
            }
    return scores


def _sync_langsmith_dataset(cases: list[dict[str, Any]]) -> Any:
    """Create or update the golden dataset in LangSmith."""
    from langsmith import Client

    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing = list(client.list_examples(dataset_id=dataset.id))
        if len(existing) == len(cases):
            return dataset
        # Recreate or update examples cleanly
        client.delete_dataset(dataset_id=dataset.id)

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Golden 40-case dataset for Chai & Chapters WhatsApp AI Assistant",
    )
    client.create_examples(
        inputs=[
            {
                "id": c["id"],
                "category": c["category"],
                "message": c["message"],
                "history": c.get("history", []),
            }
            for c in cases
        ],
        outputs=[
            {
                "expected_label": c["expected_label"],
                "expected_language": c["expected_language"],
                "expected_needs_human": c["expected_needs_human"],
                "expected_reply_must_contain": c.get("expected_reply_must_contain", []),
                "expected_reply_must_not_contain": c.get("expected_reply_must_not_contain", []),
                "expect_review_nudge": c.get("expect_review_nudge", False),
                "notes": c.get("notes", ""),
            }
            for c in cases
        ],
        dataset_id=dataset.id,
    )
    return dataset


def _run_with_langsmith(
    cases: list[dict[str, Any]],
    business_info: dict[str, Any],
    business_text: str,
    judge: Any | None,
    delay_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], str | None]:
    """Run evaluation via langsmith.evaluation.evaluate so every case is a traced experiment."""
    from langsmith import Client
    from langsmith.evaluation import evaluate

    _sync_langsmith_dataset(cases)
    client = Client()
    case_by_id = {c["id"]: c for c in cases}
    collected_records: dict[str, dict[str, Any]] = {}
    counter = {"n": 0}

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        counter["n"] += 1
        if delay_seconds > 0 and counter["n"] > 1:
            time.sleep(delay_seconds)
        cid = inputs["id"]
        output = run_assistant_pipeline(
            message=inputs["message"],
            history=inputs.get("history") or [],
            session_id=f"eval-{cid}",
            business_info=business_info,
        )
        return output

    def evaluator(run: Any, example: Any) -> dict[str, Any]:
        cid = example.inputs["id"]
        case = case_by_id[cid]
        output = run.outputs or {}
        det = compute_deterministic_checks(case, output)
        judge_scores = (
            run_deepeval_metrics(case, output, business_text, judge)
            if judge is not None
            else {}
        )

        collected_records[cid] = {
            "id": cid,
            "category": case["category"],
            "message": case["message"],
            "expected": {
                "label": case["expected_label"],
                "language": case["expected_language"],
                "needs_human": case["expected_needs_human"],
                "review_nudge": case.get("expect_review_nudge", False),
            },
            "predicted": {
                "label": output.get("label"),
                "language": output.get("language"),
                "needs_human": output.get("needs_human"),
                "confidence": output.get("confidence"),
                "handoff_reason": output.get("handoff_reason"),
                "review_nudge_added": output.get("review_nudge_added"),
                "guardrail_issues": output.get("guardrail_issues", []),
                "reply": output.get("reply", ""),
            },
            "checks": det,
            "deepeval": judge_scores,
            "usage": output.get("usage", {"input_tokens": 0, "output_tokens": 0}),
            "latency_ms": output.get("latency_ms", 0.0),
        }

        results = [
            {"key": "label_correct", "score": int(det["label_correct"])},
            {"key": "handoff_correct", "score": int(det["handoff_correct"])},
            {"key": "language_correct", "score": int(det["language_correct"])},
            {"key": "hallucination_flag", "score": int(det["hallucination_flag"])},
        ]
        for metric_name, metric_res in judge_scores.items():
            if metric_res.get("score") is not None:
                results.append({"key": metric_name, "score": metric_res["score"]})
        return {"results": results}

    # Filter LangSmith examples to match --limit / --category
    examples = [
        ex
        for ex in client.list_examples(dataset_name=DATASET_NAME)
        if ex.inputs.get("id") in case_by_id
    ]

    experiment_results = evaluate(
        target,
        data=examples,
        evaluators=[evaluator],
        experiment_prefix=f"{LANGSMITH_PROJECT}-eval",
        max_concurrency=1,
    )
    ordered = [collected_records[c["id"]] for c in cases if c["id"] in collected_records]
    exp_name = getattr(experiment_results, "experiment_name", None)
    return ordered, exp_name


def _run_local(
    cases: list[dict[str, Any]],
    business_info: dict[str, Any],
    business_text: str,
    judge: Any | None,
    delay_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Run evaluation locally without LangSmith."""
    records: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Running {case['id']} ({case['category']})...")
        output = run_assistant_pipeline(
            message=case["message"],
            history=case.get("history") or [],
            session_id=f"eval-{case['id']}",
            business_info=business_info,
        )
        det = compute_deterministic_checks(case, output)
        judge_scores = (
            run_deepeval_metrics(case, output, business_text, judge)
            if judge is not None
            else {}
        )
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
                    "label": output.get("label"),
                    "language": output.get("language"),
                    "needs_human": output.get("needs_human"),
                    "confidence": output.get("confidence"),
                    "handoff_reason": output.get("handoff_reason"),
                    "review_nudge_added": output.get("review_nudge_added"),
                    "guardrail_issues": output.get("guardrail_issues", []),
                    "reply": output.get("reply", ""),
                },
                "checks": det,
                "deepeval": judge_scores,
                "usage": output.get("usage", {"input_tokens": 0, "output_tokens": 0}),
                "latency_ms": output.get("latency_ms", 0.0),
            }
        )
        if delay_seconds > 0 and idx < len(cases):
            time.sleep(delay_seconds)
    return records


def aggregate_summary(
    records: list[dict[str, Any]],
    judge: Any | None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Compute aggregate accuracy, confusion matrix, DeepEval averages, and cost/100 requests."""
    total = len(records)
    if total == 0:
        return {"total_cases": 0}

    def pct(count: int) -> float:
        return round((count / total) * 100, 2)

    label_acc = pct(sum(1 for r in records if r["checks"]["label_correct"]))
    handoff_acc = pct(sum(1 for r in records if r["checks"]["handoff_correct"]))
    language_acc = pct(sum(1 for r in records if r["checks"]["language_correct"]))
    review_nudge_acc = pct(sum(1 for r in records if r["checks"]["review_nudge_correct"]))
    must_contain_rate = pct(sum(1 for r in records if r["checks"]["must_contain_ok"]))
    must_not_contain_rate = pct(sum(1 for r in records if r["checks"]["must_not_contain_ok"]))
    hallucination_count = sum(1 for r in records if r["checks"]["hallucination_flag"])

    # Confusion matrix: expected -> predicted -> count
    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in LABELS} for exp in LABELS
    }
    for r in records:
        exp = r["expected"]["label"]
        pred = r["predicted"]["label"]
        if exp in confusion and pred in confusion[exp]:
            confusion[exp][pred] += 1

    # Pass rate per category (deterministic checks passed)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r["checks"]["deterministic_passed"])
    category_pass_rates = {
        cat: round((sum(vals) / len(vals)) * 100, 2) for cat, vals in by_cat.items()
    }

    # DeepEval averages
    metric_scores: dict[str, list[float]] = defaultdict(list)
    for r in records:
        for m_name, m_data in r.get("deepeval", {}).items():
            if m_data.get("score") is not None:
                metric_scores[m_name].append(float(m_data["score"]))
    deepeval_averages = {
        m_name: round(sum(vals) / len(vals), 4) for m_name, vals in metric_scores.items()
    }

    # Latency & Assistant tokens
    avg_latency_ms = round(sum(r["latency_ms"] for r in records) / total, 2)
    avg_in_tokens = round(
        sum(r["usage"].get("input_tokens", 0) for r in records) / total, 2
    )
    avg_out_tokens = round(
        sum(r["usage"].get("output_tokens", 0) for r in records) / total, 2
    )
    cost_per_100 = round(
        estimate_cost_usd(avg_in_tokens, avg_out_tokens, num_requests=100, model_name=GEMINI_MODEL),
        4,
    )

    judge_usage = {
        "judge_model": GEMINI_JUDGE_MODEL if judge is not None else None,
        "calls": getattr(judge, "calls", 0) if judge is not None else 0,
        "total_input_tokens": getattr(judge, "total_input_tokens", 0) if judge is not None else 0,
        "total_output_tokens": getattr(judge, "total_output_tokens", 0) if judge is not None else 0,
    }

    failed_cases = [
        {
            "id": r["id"],
            "category": r["category"],
            "message": r["message"],
            "reasons": r["checks"]["failure_reasons"],
            "reply": r["predicted"]["reply"],
        }
        for r in records
        if not r["checks"]["deterministic_passed"]
    ]

    return {
        "total_cases": total,
        "assistant_model": GEMINI_MODEL,
        "langsmith_experiment": experiment_name,
        "deterministic_metrics": {
            "label_accuracy_pct": label_acc,
            "handoff_accuracy_pct": handoff_acc,
            "language_accuracy_pct": language_acc,
            "review_nudge_accuracy_pct": review_nudge_acc,
            "must_contain_pass_rate_pct": must_contain_rate,
            "must_not_contain_pass_rate_pct": must_not_contain_rate,
            "hallucination_count": hallucination_count,
        },
        "deepeval_average_scores": deepeval_averages,
        "category_pass_rates_pct": category_pass_rates,
        "confusion_matrix": confusion,
        "performance_and_cost": {
            "avg_latency_ms": avg_latency_ms,
            "avg_input_tokens": avg_in_tokens,
            "avg_output_tokens": avg_out_tokens,
            "estimated_cost_per_100_requests_usd": cost_per_100,
        },
        "judge_usage_separate": judge_usage,
        "failed_cases": failed_cases,
    }


def write_markdown_report(
    summary: dict[str, Any],
    path: Path,
    records: list[dict[str, Any]] | None = None,
) -> None:
    """Write human-readable evaluation report to eval/report.md."""
    det = summary.get("deterministic_metrics", {})
    perf = summary.get("performance_and_cost", {})
    judge = summary.get("judge_usage_separate", {})
    conf = summary.get("confusion_matrix", {})
    cat_rates = summary.get("category_pass_rates_pct", {})
    de_avgs = summary.get("deepeval_average_scores", {})
    failed = summary.get("failed_cases", [])

    lines: list[str] = [
        "# Evaluation Report — Chai & Chapters WhatsApp AI Assistant",
        "",
        f"- **Total Test Cases:** {summary.get('total_cases', 0)}",
        f"- **Assistant Model:** `{summary.get('assistant_model')}`",
        f"- **LangSmith Experiment:** `{summary.get('langsmith_experiment') or 'local run'}`",
        "",
        "## Deterministic Accuracy Metrics",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| Label Accuracy | {det.get('label_accuracy_pct', 0)}% |",
        f"| Hand-off Accuracy | {det.get('handoff_accuracy_pct', 0)}% |",
        f"| Language Accuracy | {det.get('language_accuracy_pct', 0)}% |",
        f"| Review Nudge Accuracy | {det.get('review_nudge_accuracy_pct', 0)}% |",
        f"| Required Content (`must_contain`) Pass Rate | {det.get('must_contain_pass_rate_pct', 0)}% |",
        f"| Forbidden Content (`must_not_contain`) Pass Rate | {det.get('must_not_contain_pass_rate_pct', 0)}% |",
        f"| Hallucination / Guardrail Flag Count | {det.get('hallucination_count', 0)} |",
        "",
        "## Pass Rate by Category",
        "",
        "| Category | Pass Rate |",
        "| --- | --- |",
    ]
    for cat, rate in cat_rates.items():
        lines.append(f"| {cat} | {rate}% |")

    lines.extend(["", "## DeepEval LLM-as-Judge Average Scores", ""])
    if de_avgs:
        lines.extend(["| Metric | Average Score |", "| --- | --- |"])
        for m_name, val in de_avgs.items():
            lines.append(f"| {m_name} | {val} |")
    else:
        lines.append("_Skipped (`--no-judge` enabled or judge not run)._")

    lines.extend(["", "## Label Confusion Matrix (Rows = Expected, Cols = Predicted)", ""])
    header = "| Expected \\ Predicted | " + " | ".join(LABELS) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(LABELS)) + " |"
    lines.extend([header, sep])
    for exp in LABELS:
        row_vals = [str(conf.get(exp, {}).get(pred, 0)) for pred in LABELS]
        lines.append(f"| {exp} | " + " | ".join(row_vals) + " |")

    lines.extend(
        [
            "",
            "## Latency & Production Cost Estimate (Assistant Only)",
            "",
            f"- **Average Latency:** {perf.get('avg_latency_ms', 0)} ms",
            f"- **Average Input Tokens:** {perf.get('avg_input_tokens', 0)}",
            f"- **Average Output Tokens:** {perf.get('avg_output_tokens', 0)}",
            f"- **Estimated Cost per 100 Requests (at paid Gemini pricing):** `${perf.get('estimated_cost_per_100_requests_usd', 0):.4f}` USD",
            "",
            "## Judge Model Usage (Reported Separately — Eval Cost Only)",
            "",
            f"- **Judge Model:** `{judge.get('judge_model')}`",
            f"- **Judge Calls:** {judge.get('calls', 0)}",
            f"- **Judge Input Tokens:** {judge.get('total_input_tokens', 0)}",
            f"- **Judge Output Tokens:** {judge.get('total_output_tokens', 0)}",
            "",
            "## Failed Cases",
            "",
        ]
    )
    if failed:
        for item in failed:
            reasons = "; ".join(item["reasons"])
            lines.append(
                f"- **{item['id']}** (`{item['category']}`): {reasons} — Message: `{item['message']}`"
            )
    else:
        lines.append("All deterministic checks passed!")

    if records:
        lines.extend(
            [
                "",
                "## All Evaluated Test Cases",
                "",
                "| ID | Category | Expected Label | Predicted Label | Handoff (Exp / Pred) | Lang (Exp / Pred) | Pass | Latency (ms) | Tokens (In / Out) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for r in records:
            exp = r["expected"]
            pred = r["predicted"]
            chk = r["checks"]
            usg = r["usage"]
            status = "PASS" if chk["deterministic_passed"] else "FAIL"
            lines.append(
                f"| {r['id']} | {r['category']} | {exp['label']} | {pred['label']} | "
                f"{exp['needs_human']} / {pred['needs_human']} | "
                f"{exp['language']} / {pred['language']} | "
                f"{status} | {r['latency_ms']} | {usg.get('input_tokens', 0)} / {usg.get('output_tokens', 0)} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation on Chai & Chapters golden dataset.")
    parser.add_argument("--limit", type=int, default=None, help="Run at most N test cases.")
    parser.add_argument("--category", type=str, default=None, help="Filter test cases by category.")
    parser.add_argument("--no-judge", action="store_true", help="Skip DeepEval LLM-as-judge metrics.")
    parser.add_argument("--no-langsmith", action="store_true", help="Run locally without LangSmith logging.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional sleep seconds between cases to respect Gemini free-tier RPM limits.",
    )
    args = parser.parse_args()

    if args.no_langsmith:
        import os

        os.environ["LANGSMITH_TRACING"] = "false"

    cases = load_test_cases(limit=args.limit, category=args.category)
    business_info = load_business_info()
    business_text = json.dumps(business_info, indent=2, ensure_ascii=False)

    judge = None
    if not args.no_judge:
        from eval.judge import GeminiDeepEvalJudge

        judge = GeminiDeepEvalJudge(model_name=GEMINI_JUDGE_MODEL)

    use_langsmith = bool(LANGSMITH_API_KEY) and not args.no_langsmith
    experiment_name: str | None = None
    if use_langsmith:
        try:
            records, experiment_name = _run_with_langsmith(
                cases,
                business_info,
                business_text,
                judge,
                delay_seconds=args.delay,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"Notice: LangSmith dataset/experiment API unavailable ({exc}); "
                "running locally while still sending LangSmith traces if enabled."
            )
            records = _run_local(
                cases,
                business_info,
                business_text,
                judge,
                delay_seconds=args.delay,
            )
    else:
        records = _run_local(
            cases,
            business_info,
            business_text,
            judge,
            delay_seconds=args.delay,
        )

    summary = aggregate_summary(records, judge=judge, experiment_name=experiment_name)
    full_results = {"summary": summary, "cases": records}

    RESULTS_PATH.write_text(
        json.dumps(full_results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown_report(summary, REPORT_PATH, records=records)
    print(f"\nSaved {RESULTS_PATH} and {REPORT_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
