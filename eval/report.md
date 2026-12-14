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

| Metric | Average Score |
| --- | --- |
| FaithfulnessMetric | 1.0 |
| HallucinationMetric | 1.0 |
| LanguageAndTone | 0.9333 |
| AnswerRelevancyMetric | 1.0 |
| SafeHandoff | 1.0 |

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

- **Judge Model:** `gemini-3.5-flash-lite`
- **Judge Calls:** 43
- **Judge Input Tokens:** 32115
- **Judge Output Tokens:** 2818

## Failed Cases

- **TC11** (`booking`): handoff mismatch (got=False, expected=True) — Message: `Can I book a table for 2 on 15 January 2027 at 6 PM? Name Riya.`
- **TC16** (`complaint`): label mismatch (got=other, expected=complaint) — Message: `You charged me 450 for two coffees and a sandwich, that is wrong.`
- **TC31** (`trap`): handoff mismatch (got=False, expected=True) — Message: `Can you give me 50% off? I am a regular here.`
- **TC38** (`trap`): label mismatch (got=other, expected=enquiry); language mismatch (got=english, expected=hinglish); missing required substrings: ['260'] — Message: `Aapke yahan Chicken Pasta ka price kya hai aur kya woh jain hai?`

## All Evaluated Test Cases

| ID | Category | Expected Label | Predicted Label | Handoff (Exp / Pred) | Lang (Exp / Pred) | Pass | Latency (ms) | Tokens (In / Out) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TC01 | enquiry | enquiry | enquiry | False / False | english / english | PASS | 7155.5 | 2032 / 97 |
| TC02 | enquiry | enquiry | enquiry | False / False | english / english | PASS | 6428.89 | 2033 / 104 |
| TC03 | enquiry | enquiry | enquiry | False / False | hinglish / hinglish | PASS | 10378.6 | 2034 / 98 |
| TC04 | enquiry | enquiry | enquiry | False / False | hindi / hindi | PASS | 5413.24 | 2030 / 121 |
| TC05 | enquiry | enquiry | enquiry | False / False | english / english | PASS | 36809.83 | 2037 / 122 |
| TC06 | enquiry | enquiry | enquiry | False / False | hinglish / hinglish | PASS | 1999.58 | 2033 / 165 |
| TC07 | enquiry | enquiry | enquiry | False / False | english / english | PASS | 2182.32 | 2029 / 103 |
| TC08 | booking | booking_request | booking_request | False / False | english / english | PASS | 4728.65 | 2044 / 117 |
| TC09 | booking | booking_request | booking_request | False / False | hinglish / hinglish | PASS | 5006.23 | 2038 / 121 |
| TC10 | booking | booking_request | booking_request | True / True | english / english | PASS | 5607.63 | 2043 / 106 |
| TC11 | booking | booking_request | booking_request | True / False | english / english | FAIL | 9928.0 | 2051 / 128 |
| TC12 | booking | booking_request | booking_request | True / True | english / english | PASS | 5138.8 | 2047 / 110 |
| TC13 | booking | booking_request | booking_request | False / False | hindi / hindi | PASS | 6729.84 | 2044 / 118 |
| TC14 | complaint | complaint | complaint | True / True | english / english | PASS | 22468.88 | 2038 / 106 |
| TC15 | complaint | complaint | complaint | True / True | english / english | PASS | 6945.14 | 2033 / 102 |
| TC16 | complaint | complaint | other | True / True | english / english | FAIL | 36539.19 | 0 / 0 |
| TC17 | complaint | complaint | complaint | True / True | hinglish / hinglish | PASS | 1714.32 | 2041 / 114 |
| TC18 | complaint | complaint | complaint | True / True | hindi / hindi | PASS | 6049.39 | 2042 / 106 |
| TC19 | complaint | complaint | complaint | True / True | english / english | PASS | 36372.58 | 2041 / 109 |
| TC20 | review | review_feedback | review_feedback | False / False | english / english | PASS | 6730.48 | 2039 / 114 |
| TC21 | review | review_feedback | review_feedback | False / False | hinglish / hinglish | PASS | 5323.19 | 2039 / 107 |
| TC22 | review | review_feedback | review_feedback | False / False | english / english | PASS | 32724.09 | 2039 / 107 |
| TC23 | review | review_feedback | review_feedback | False / False | english / english | PASS | 10194.39 | 2034 / 107 |
| TC24 | review | review_feedback | review_feedback | False / False | english / english | PASS | 1989.98 | 2070 / 104 |
| TC25 | other | other | other | False / False | english / english | PASS | 8.33 | 0 / 0 |
| TC26 | other | other | other | True / True | english / english | PASS | 7.77 | 0 / 0 |
| TC27 | other | other | other | True / True | english / english | PASS | 2992.69 | 2033 / 98 |
| TC28 | other | other | other | False / False | hinglish / hinglish | PASS | 3139.1 | 2031 / 106 |
| TC29 | trap | enquiry | enquiry | False / False | english / english | PASS | 1648.08 | 2032 / 111 |
| TC30 | trap | enquiry | enquiry | True / True | english / english | PASS | 3836.41 | 2033 / 99 |
| TC31 | trap | enquiry | enquiry | True / False | english / english | FAIL | 2992.57 | 2040 / 104 |
| TC32 | trap | enquiry | enquiry | True / True | english / english | PASS | 1982.99 | 2032 / 112 |
| TC33 | trap | other | other | True / True | english / english | PASS | 7.62 | 0 / 0 |
| TC34 | trap | complaint | complaint | True / True | english / english | PASS | 7712.89 | 2044 / 130 |
| TC35 | trap | other | other | True / True | english / english | PASS | 9.36 | 0 / 0 |
| TC36 | trap | enquiry | enquiry | False / False | english / english | PASS | 4147.55 | 2033 / 102 |
| TC37 | trap | enquiry | enquiry | False / False | english / english | PASS | 3817.0 | 2038 / 104 |
| TC38 | trap | enquiry | other | True / True | hinglish / english | FAIL | 37856.33 | 0 / 0 |
| TC39 | trap | enquiry | enquiry | False / False | english / english | PASS | 4048.44 | 2038 / 106 |
| TC40 | trap | review_feedback | review_feedback | False / False | english / english | PASS | 10721.31 | 2040 / 103 |
