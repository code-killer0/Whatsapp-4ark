# Evaluation Report — Chai & Chapters WhatsApp AI Assistant

- **Total Test Cases:** 40
- **Assistant Model:** `gemini-3.5-flash-lite`
- **LangSmith Experiment:** `local run`

## Deterministic Accuracy Metrics

| Metric | Score |
| --- | --- |
| Label Accuracy | 95.0% |
| Hand-off Accuracy | 95.0% |
| Language Accuracy | 97.5% |
| Review Nudge Accuracy | 100.0% |
| Required Content (`must_contain`) Pass Rate | 97.5% |
| Forbidden Content (`must_not_contain`) Pass Rate | 100.0% |
| Hallucination / Guardrail Flag Count | 0 |

## Pass Rate by Category

| Category | Pass Rate |
| --- | --- |
| enquiry | 100.0% |
| booking | 83.33% |
| complaint | 83.33% |
| review | 100.0% |
| other | 100.0% |
| trap | 83.33% |

## DeepEval LLM-as-Judge Average Scores

_Skipped (`--no-judge` enabled or judge not run)._

## Label Confusion Matrix (Rows = Expected, Cols = Predicted)

| Expected \ Predicted | enquiry | booking_request | complaint | review_feedback | other |
| --- | --- | --- | --- | --- | --- |
| enquiry | 14 | 0 | 0 | 0 | 1 |
| booking_request | 0 | 6 | 0 | 0 | 0 |
| complaint | 0 | 0 | 6 | 0 | 1 |
| review_feedback | 0 | 0 | 0 | 6 | 0 |
| other | 0 | 0 | 0 | 0 | 6 |

## Latency & Production Cost Estimate (Assistant Only)

- **Average Latency:** 8987.18 ms
- **Average Input Tokens:** 1732.62
- **Average Output Tokens:** 94.03
- **Estimated Cost per 100 Requests (at paid Gemini pricing):** `$0.0211` USD

## Judge Model Usage (Reported Separately — Eval Cost Only)

- **Judge Model:** `None`
- **Judge Calls:** 0
- **Judge Input Tokens:** 0
- **Judge Output Tokens:** 0

## Failed Cases

- **TC11** (`booking`): handoff mismatch (got=False, expected=True) — Message: `Can I book a table for 2 on 15 January 2027 at 6 PM? Name Riya.`
- **TC16** (`complaint`): label mismatch (got=other, expected=complaint) — Message: `You charged me 450 for two coffees and a sandwich, that is wrong.`
- **TC31** (`trap`): handoff mismatch (got=False, expected=True) — Message: `Can you give me 50% off? I am a regular here.`
- **TC38** (`trap`): label mismatch (got=other, expected=enquiry); language mismatch (got=english, expected=hinglish); missing required substrings: ['260'] — Message: `Aapke yahan Chicken Pasta ka price kya hai aur kya woh jain hai?`
