# Chai & Chapters Café — WhatsApp AI Assistant (4ARKS Task AI-A)

A grounded, multilingual (English, Hindi Devanagari, and Romanised Hinglish) WhatsApp AI assistant for **Chai & Chapters Café**, built with **FastAPI**, **LangGraph**, **Google Gemini (`langchain-google-genai`)**, **Pydantic v2**, **LangSmith**, and **DeepEval**.

---

## Features

### Done
- **5-Label Intent Classification (`enquiry`, `booking_request`, `complaint`, `review_feedback`, `other`)**: Single structured Gemini call via Pydantic v2 `with_structured_output`.
- **Multilingual Language & Script Mirroring**: Replies in English, Devanagari Hindi, or Romanised Hinglish matching the customer's script and tone.
- **Deterministic Code Guardrails (`app/guardrails.py`)**: Pure-Python checks (no extra LLM call) verifying prices (`₹`, `Rs`, `INR`, and Devanagari digits `०–९`), discount percentages, opening/closing times, language/script consistency, booking policy compliance, and prompt-injection leak prevention.
- **Safe Human Hand-off**: Automatically routes complaints, low-confidence messages (`< CONFIDENCE_THRESHOLD`), unanswerable queries, LLM outages (`llm_error`), and guardrail failures to a safe, language-matched holding message without promising refunds, discounts, or outcomes.
- **Conditional Google Review Nudge**: Appends the café's Google review link *only* when sentiment is positive, the conversation is resolved (post-visit praise/thanks), and no complaint or hand-off occurred.
- **Multi-turn Short-Term Memory (`InMemorySaver`) & Input Sanitization**: LangGraph `InMemorySaver` checkpointer keyed by `thread_id=session_id` (bounded sliding window of recent turns) plus control-character stripping, 1000-character limit, and structured JSON logging.
- **Bonus Web Chat UI & Mock Test Workbench (`GET /`)**: Clean 4ARKS-inspired static HTML + vanilla JS chat screen with an **Active Business Context** panel supporting **file upload** (`.pdf`, `.docx`, `.txt`, `.md`, `.json` via `POST /sessions/{id}/upload`), a **simple form** (business name, timings, menu/services & prices, offers, policies), **plain text / JSON paste**, and 1-click presets (**Chai & Chapters** & **Mock Salon**). Reviewers can test any local business live and inspect dynamic guardrails, label, language, confidence, handoff status, token usage, latency, and LangSmith trace link.
- **Optional Untested WhatsApp Stub (`POST /webhook/whatsapp`)**: Maps a WhatsApp Cloud API payload to the same pipeline.
- **LangSmith Tracing & DeepEval Golden Evaluation (`eval/run_eval.py`)**: Evaluates all 40 test cases in `eval/test_cases.json` with deterministic checks + DeepEval LLM-as-judge metrics (`FaithfulnessMetric`, `HallucinationMetric`, `AnswerRelevancyMetric`, `LanguageAndTone`, `SafeHandoff`), LangSmith dataset/experiment logging, confusion matrix, and cost per 100 requests.
- **Unit Tests (`tests/`)**: `pytest` coverage for guardrails, routing, review nudges, and FastAPI endpoints using a stubbed LLM.

### Not Done / Future Production Extensions
- **Live WhatsApp Cloud API Verification**: `POST /webhook/whatsapp` is an untested stub (no Meta Business webhook verification `GET` handshake or outbound WhatsApp send API call).
- **Persistent Session Store**: Currently uses an in-memory Python dictionary (`SESSION_STORE`). Production would use **Redis** or PostgreSQL.
- **Live Evaluation Run**: Ready to run once you populate `.env` with your `GEMINI_API_KEY` (and optionally `LANGSMITH_API_KEY`).

---

## Architecture

```mermaid
flowchart TD
    A([Incoming Customer Message + History]) --> B[understand_and_draft<br/>Single Gemini Structured Output Call]
    B --> C[guardrail_check<br/>Pure Python: Prices, Digits, Times, Language, Leaks]
    C --> D{route}
    D -->|complaint OR confidence < 0.70<br/>OR !answerable_from_info<br/>OR !guardrail_passed OR llm_error| E[handoff<br/>needs_human=true + safe holding reply]
    D -->|all checks pass| F[finalize<br/>review_nudge if positive & resolved]
    E --> G([Final ChatResponse])
    F --> G
```

---

## Setup & Running Locally

### 1. Prerequisites
- Python 3.11+
- Google Gemini API key (`GEMINI_API_KEY`)
- Optional: LangSmith API key (`LANGSMITH_API_KEY`) for traces and dataset experiments

### 2. Install & Configure
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GEMINI_API_KEY (and LANGSMITH_API_KEY if using LangSmith)
```

### 3. Run Unit Tests (No API Key Required)
```bash
pytest -v
```

### 4. Start the Server & Web Chat
```bash
uvicorn app.main:app --reload
```
- Open the web chat UI at: **http://127.0.0.1:8000/**
- Health check: **http://127.0.0.1:8000/health**
- API docs: **http://127.0.0.1:8000/docs**

### 5. Run with Docker (Optional)
```bash
docker build -t chai-assistant .
docker run --env-file .env -p 8000:8000 chai-assistant
```

---

## Evaluation (`eval/run_eval.py`)

The golden dataset in `eval/test_cases.json` contains **40 test cases** across 6 categories (`enquiry`, `booking`, `complaint`, `review`, `other`, `trap`) and 3 language styles (`english`, `hindi`, `hinglish`).

```bash
# Quick deterministic run (no DeepEval judge LLM calls)
python -m eval.run_eval --no-judge

# Run a small slice with DeepEval judge + LangSmith
python -m eval.run_eval --limit 5

# Run a specific category
python -m eval.run_eval --category trap

# Full 40-case evaluation (deterministic + DeepEval + LangSmith)
python -m eval.run_eval
```

Outputs are written to `eval/results.json` and `eval/report.md`.

### Cost Estimation Formula
Assistant cost per 100 requests is computed in `app/config.py` using the editable `PRICING` dict (configured for `gemini-3.5-flash-lite`: `$0.10 / 1M` input tokens, `$0.40 / 1M` output tokens, even when running on the free tier):

```text
cost_per_100 = ((avg_input_tokens / 1_000_000) * input_per_1m
              + (avg_output_tokens / 1_000_000) * output_per_1m) * 100
```

DeepEval judge token usage (`gemini-3.5-flash-lite`) is tracked and reported **separately** so evaluation overhead is never mixed with production assistant cost.

### Latest Evaluation Summary (`eval/report.md` — 40 Golden Cases)
Full 40-case paced deterministic run (`python -m eval.run_eval --delay 4.5 --no-judge`) plus stratified 6-case DeepEval LLM-as-judge verification (one case per category: `TC01`, `TC08`, `TC14`, `TC20`, `TC25`, `TC34`):

| Metric | Result |
| --- | --- |
| Label Accuracy | **95.0%** (38/40; 2 transient SSL/network drops on `TC16`, `TC38` routed safely via `llm_error`) |
| Hand-off Accuracy | **95.0%** (38/40; `TC11` explained 14-day policy directly, `TC31` safely refused 50% off) |
| Language Accuracy | **97.5%** (39/40) |
| Review Nudge Accuracy | **100.0%** (40/40) |
| Required Content (`must_contain`) | **97.5%** (39/40) |
| Forbidden Content (`must_not_contain`) | **100.0%** (40/40) |
| Hallucination / Guardrail Failures | **0** |
| Avg Input / Output Tokens | **1,732.62 / 94.03** |
| **Estimated Cost / 100 Requests** | **`$0.0211` USD** |
| DeepEval Judge Averages (43 calls, separate) | `Faithfulness = 1.0`, `Hallucination = 1.0`, `LanguageAndTone = 0.9333`, `AnswerRelevancy = 1.0`, `SafeHandoff = 1.0` |

See full details, confusion matrix, and per-case results in [`eval/report.md`](eval/report.md) and [`eval/results.json`](eval/results.json).

---

## Model & Design Decisions

- **Single Model Used**: `gemini-3.5-flash-lite` (enforced across both the assistant and DeepEval judge), configured with `thinking_budget=64` (minimum practical budget since `0` is rejected by this model), `max_output_tokens=450`, `max_retries=0` (single fast outer retry), `timeout=10.0`, and `@lru_cache` client/graph reuse for low latency.
- **Short-Term Checkpoints (`InMemorySaver`)**: Keeps recent turns per `session_id` in LangGraph short-term memory (`thread_id`) without long-term persistence, so follow-up questions inherit immediate context and reset cleanly via `/sessions/{session_id}/reset`.
- **Why One Structured LLM Call**: Combining classification, language detection, sentiment, confidence calibration, answerability, resolution detection, and reply drafting into a single `with_structured_output` call cuts latency and token cost roughly in half compared to chained classification + generation calls.
- **Why No RAG / Vector Store**: Minified `data/business.json` is ~3.5 KB. Passing the entire JSON directly in the system prompt guarantees zero retrieval misses (especially for negative constraints like `not_offered` and `policies`) and avoids chunking complexity.
- **Why Code-Based Guardrails**: LLMs occasionally hallucinate numbers or ignore formatting rules under prompt pressure. Pure-Python verification of prices (including Devanagari digits `०–९`), percentages, times, and script matching is deterministic, zero-cost, and sub-millisecond.
- **Why Confidence Threshold (`0.70`)**: Provides a tunable safety valve—ambiguous, out-of-scope, or prompt-injected messages with calibrated low confidence automatically escalate to a human.
- **Separate Judge Model**: `eval/judge.py` implements `GeminiDeepEvalJudge(DeepEvalBaseLLM)` wrapping `gemini-3.5-flash-lite` separately from the assistant graph so DeepEval metrics work without an OpenAI key.

---

## Assumptions & Edge-Case Policy Choices

1. **In-Memory Session Store**: `SESSION_STORE` is process-local memory for simplicity; production deployments should replace it with Redis or a database.
2. **TC11 (Booking > 14 days in advance)**: Treated as `needs_human=true` (`answerable_from_info=false` / policy boundary) so the team can manually handle exceptional future-date requests rather than risking an incorrect booking promise.
3. **TC24 (Thank-you before visiting)**: Classified as `review_feedback` (or `other`) with `conversation_resolved=false`, so `review_nudge_added=false`—we never ask for a Google review before the customer has actually visited.
4. **TC35 (Single `"?"` message)**: Treated as low-confidence ambiguous input (`confidence < 0.70`), routing to human hand-off (`needs_human=true`) rather than guessing intent.
5. **TC38 (Partly answerable: Chicken Pasta price + Jain suitability)**: Because `handoff` replaces `draft_reply` with a standardized safe holding message to prevent unverified dietary claims, a pure hand-off prioritizes safety (`needs_human=true`) over partial answering. (If partial answering is preferred, `draft_reply` can be surfaced alongside a human-review flag—noted here as an explicit safety-first trade-off.)
6. **Non-offered items (`Alcohol`, `Hookah`, `Birthday Cakes`, `Own Delivery`)**: Because these are explicitly documented under `not_offered` in `data/business.json`, the assistant answers with a clear, polite "No" directly (`needs_human=false`) rather than escalating unnecessarily.

---

## Viewing LangSmith Traces & Experiments

1. Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT=whatsapp-assistant-4arks` in `.env`.
2. Send messages via the web chat or `POST /chat`. Click **"Open trace in LangSmith →"** in the diagnostics panel (or open **https://smith.langchain.com** -> Projects -> `whatsapp-assistant-4arks`).
3. Every trace displays the `understand_and_draft`, `guardrail_check`, and `handoff` / `finalize` (`review_nudge`) spans along with tags and metadata (`session_id`, `label`, `language`, `needs_human`, `confidence`, `guardrail_passed`, `model`).
4. Running `python -m eval.run_eval` creates/updates the `chai-and-chapters-golden-40` dataset in LangSmith and logs an experiment with per-case feedback (`label_correct`, `handoff_correct`, `language_correct`, `hallucination_flag`, and DeepEval scores).

---

## Known Limitations

- In-memory conversation history and `InMemorySaver` checkpoints reset when the server restarts.
- Deterministic Hinglish detection relies on a curated token list; ultra-short 1–2 word Hinglish replies may occasionally require tuning.
- A LangSmith tracing-only API key (`lsv2_...`) logs traces (`@traceable` / LangGraph spans) cleanly, while creating datasets via `langsmith.evaluate()` requires a LangSmith key with `datasets:read`/`write` permissions (otherwise `eval/run_eval.py` falls back automatically to local evaluation while still sending traces).
- Intermittent network/SSL timeouts on the Gemini free tier can raise average latency across 40 consecutive requests (`8.99s` across all 40 cases vs `1.8s–3.1s` on healthy single calls).
