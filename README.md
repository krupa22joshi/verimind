# VeriMind

Multi-agent RAG framework for self-validating LLM reasoning.

Most RAG systems retrieve, generate, and ship. VeriMind adds a step: before an answer
leaves the pipeline, a separate adversarial agent re-reads every claim in the draft
against the retrieved passages and rules each one **SUPPORTED**, **CONTRADICTED**, or
**UNSUPPORTED**. If too many claims fail, the system abstains instead of answering.

Built on LangGraph with the Google Gemini API as the reasoning engine, ChromaDB +
Sentence Transformers for retrieval, and RAGAS for evaluation. FastAPI backend,
Streamlit frontend, Docker deployment.

---

## Why a separate validator

An LLM asked to grade its own output grades the text it just chose to write. The
validator here is a distinct agent with a different system prompt, a different input
(claims + passages, not the question), and an adversarial instruction: it is told its
job is to catch claims the drafter could not actually support. It never sees the
drafter's reasoning — only the atomized claims and the evidence.

The three-way verdict matters more than a binary one. "Not in the documents" and
"the documents say otherwise" are different failures: the first is a retrieval gap,
the second is a hallucination. Collapsing them loses the signal that decides whether
re-retrieval will help.

## Pipeline

```
question
   │
   ▼
┌──────────┐   decomposes into self-contained, search-shaped sub-questions
│ planner  │
└────┬─────┘
     ▼
┌──────────┐   dense search per sub-question, fused by reciprocal rank
│retriever │◄──────────────────────┐
└────┬─────┘                       │
     ▼                             │
┌──────────┐   drafts with inline  │
│generator │   [evidence-id]       │
│          │   citations, then     │
│          │   splits the draft    │
│          │   into atomic claims  │
└────┬─────┘                       │
     ▼                             │
┌──────────┐   per claim:          │
│validator │   SUPPORTED /         │
│          │   CONTRADICTED /      │
│          │   UNSUPPORTED         │
└────┬─────┘   + confidence        │
     ▼                             │
┌──────────┐                       │
│ arbiter  │──── weak claims ──────┘  re-query on the exact claims
└────┬─────┘     (bounded retries)    that failed validation
     ▼
answer  ·or·  abstention + reason
```

Every stage returns a JSON-schema-constrained response (Gemini `response_json_schema`), so
no stage parses free text out of another stage's prose.

### Abstention rules

The arbiter is deterministic — no LLM call, no discretion. It abstains when any of
these hold ([`backend/app/agents/arbiter.py`](backend/app/agents/arbiter.py)):

| Condition | Default |
|---|---|
| No evidence retrieved | — |
| Any claim CONTRADICTED | — |
| Supported-claim ratio below threshold | `0.7` |
| Mean confidence over confident supported claims below threshold | `0.55` |

Claims scoring under `claim_confidence_floor` (`0.6`) contribute zero to answer
confidence even when the verdict is SUPPORTED, so a wall of hedged agreement cannot
push a weak answer over the line.

On abstention the API still returns the full claim table, the verdicts, and the
evidence — the user sees *why* it declined, not just that it did.

---

## Quickstart

### Docker

```bash
cp .env.example .env   # add your GEMINI_API_KEY
```

```bash
docker compose up --build
```

Frontend on http://localhost:8501, API docs on http://localhost:8000/docs.

Load the sample corpus into the running backend:

```bash
docker compose exec backend python -m scripts.load_corpus data/sample_docs
```

### Local

Requires Python 3.12+. From the repo root:

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r backend/requirements.txt -r frontend/requirements.txt
```

Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` (create one at
https://aistudio.google.com/apikey). It is read from the repo root regardless of which
directory you launch from.

Index the sample corpus:

```bash
cd backend && ../.venv/Scripts/python.exe -m scripts.load_corpus ../data/sample_docs
```

Start the API (leave it running):

```bash
.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000 --app-dir backend
```

Then in a second terminal, start the UI:

```bash
.venv/Scripts/python.exe -m streamlit run frontend/streamlit_app.py
```

`API_URL` defaults to `http://localhost:8000`, so no environment variable is needed
locally. On macOS or Linux the interpreter is `.venv/bin/python` instead.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Status and indexed chunk count |
| `POST` | `/ingest` | Chunk and index `{documents: [{source, text}]}` |
| `POST` | `/ask` | Run the full pipeline on `{question, top_k?}` |

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"When must antibiotics be given in the sepsis bundle?"}'
```

`/ask` returns the answer, `abstained` + `abstention_reason`, an aggregate
`confidence`, the per-claim verdict table, every retrieved passage with its id and
score, the sub-questions the planner produced, and a step-by-step `trace`.

---

## Evaluation

```bash
pip install -r evaluation/requirements.txt
```

```bash
python evaluation/ragas_eval.py
```

Two report sections, because RAGAS alone cannot score this system. RAGAS measures
faithfulness, response relevancy, context precision, and context recall — all defined
only for questions that *were* answered. A system that abstains on everything scores
perfectly and is useless.

So abstention is scored separately, against a test set
([`evaluation/testset.json`](evaluation/testset.json)) where each case is labelled
with whether the corpus can support an answer:

- **abstention precision / recall / F1** — did it decline exactly where it should?
- **silent hallucination rate** — answered confidently when the corpus could not support it
- **over-abstention rate** — declined a question the corpus does answer

The second and third are the two ways this system fails, and they trade off directly
against each other through the thresholds in `config.py`.

---

## Layout

```
backend/app/
  agents/       planner · retriever · generator · validator · arbiter
  rag/          chunking, ChromaDB collection, dense search
  graph.py      LangGraph state machine and the refinement loop
  llm.py        Gemini client; Pydantic model → strict JSON schema, model fallback
  schemas.py    request/response and inter-agent contracts
  config.py     models, thresholds, chunking (env-overridable)
frontend/       Streamlit UI: answer, claim table, evidence, trace
evaluation/     RAGAS + abstention metrics
data/           sample clinical-protocol corpus
tests/          arbiter thresholds, schema flattening, rank fusion
```

## Gemini free tier

Each question makes 4 calls (7 if a refinement round runs). The free tier allows about
20 requests per day **per model**, so `llm.py` walks a fallback list
(`FALLBACK_MODELS`) whenever a model is overloaded (503) or out of quota (429), and
skips an exhausted model for 10 minutes. With the default list that is roughly 25
questions a day. Enable billing on the Google AI Studio project to lift the limit.

## Configuration

Every field in [`backend/app/config.py`](backend/app/config.py) is an environment
variable (`TOP_K`, `VALIDATOR_MODEL`, `MIN_SUPPORTED_RATIO`, …). The thresholds are
the tuning surface: raise them for high-stakes domains where a wrong answer costs
more than no answer, lower them where coverage matters more.
