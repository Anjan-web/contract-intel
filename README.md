# Contract Intelligence

Upload a contract and get its key terms, a list of risks, and a chat that answers questions.
**Every answer points to the exact words on the exact page**, and anything the system cannot
prove from the text is not shown.

![Findings next to the highlighted contract page](docs/screenshot.png)

**Live demo: [contract-intel-y0dl.onrender.com](https://contract-intel-y0dl.onrender.com)**
(free hosting: the first visit after a quiet period takes about a minute to wake up). It holds
sample contracts only, so click one under "Try a sample".

## What it does

| | |
|---|---|
| **Key terms** | Parties, dates, term, renewal, notice period, payment, liability cap, governing law. Each one comes with the quote it was read from and a page link. |
| **Risk flags** | Eleven checks: automatic renewal, one-sided termination, broad indemnity, unilateral changes, late or conditional payment, non-compete, and missing protections (no liability cap, no confidentiality, no governing law, ...). |
| **Q&A** | Ask in plain English. The answer cites the passage; ask something the contract does not cover and it says so instead of guessing. |
| **Evidence trail** | Click any finding and the viewer jumps to the page and highlights the quoted words. |

## Why you can trust the answers

A language model is good at reading and bad at being honest about what it did not read. So the
model never gets the last word:

1. **Quotes must exist.** A quote has to appear word for word in the retrieved contract text. The
   page number comes from where the quote was found, not from what the model claims.
2. **"Missing" is decided by rules.** A model cannot prove that a clause does not exist, so absent
   protections are found by scanning the whole contract for marker phrases.
3. **A second check.** A short follow-up call confirms the quoted passage really answers the
   question asked. This catches look-alikes, such as an insurance minimum offered as a liability cap.
4. **Contract text is untrusted.** Paragraphs that talk to an AI reader ("ignore previous
   instructions...") are removed before the model sees them.
5. **Everything is measured.** An evaluation suite scores the whole pipeline on hand-labelled contracts,
   and CI fails if quality drops.

### Measured results

Six synthetic contracts with traps (hidden insurance clauses, pay-when-paid, a planted
prompt-injection paragraph, blanks, mutual clauses that only look one-sided), labelled by hand.
Model: `qwen2.5:7b-instruct` running locally.

| Measure | First run | Now |
|---|---|---|
| Key terms correct (found right, or rightly absent) | 81% | **100%** |
| Invented a value for a term that is absent | 0% | **0%** |
| Quote found word for word, right page cited | 100% | **100%** |
| Risk flags: precision / recall | 92% / 71% | **100% / 100%** |
| Q&A correct (answered right, or rightly declined) | 68% | **95%** |
| Answered a question the contract cannot answer | 0% | **0%** |

The improvements came from reading the failures, not from a bigger model: a bug that rejected
"Effective Date" as a template blank, answers that put the verdict before the evidence, a
half-removed injection paragraph, and plain-wording detectors for risks a small model missed.
This is a small test set, so read the numbers as "the checks work", not as a benchmark.
Details: [`evals/README.md`](evals/README.md).

## Architecture

```mermaid
flowchart LR
    U[Browser<br/>static web app + PDF.js] -->|REST| API[FastAPI]
    API --> ING[Ingestion<br/>PyMuPDF, page-aware chunks]
    ING --> DB[(Postgres + pgvector)]
    API --> RET[Hybrid retrieval<br/>vector + keyword, fused]
    RET --> DB
    API --> EXT[Extraction · Risks · Q&A]
    EXT --> RET
    EXT --> LLM[Language model<br/>Ollama locally, any<br/>OpenAI-style API hosted]
    EXT --> GRD[Grounding checks<br/>quotes, pages, rules]
    GRD --> DB
    EVAL[Evals<br/>CI quality gate] -.-> EXT
```

* **Backend:** Python 3.12, FastAPI, SQLAlchemy 2, Alembic migrations.
* **Search:** Postgres with pgvector (HNSW) and full-text search, fused with reciprocal rank fusion,
  optionally reranked. Embeddings (`bge-small`) run on the CPU through ONNX.
* **Model:** fully open source. Ollama with `qwen2.5:7b-instruct` on a laptop; Groq's hosted
  `gpt-oss-120b` for the live demo. Swapping models is configuration, not code.
* **Frontend:** plain HTML, CSS and JavaScript with no build step. PDF.js renders the contract.
* **Operations:** structured logs with personal data scrubbed, `/metrics` and `/usage` (tokens,
  latency, cost), rate limits, a strict Content-Security-Policy. See [`SECURITY.md`](SECURITY.md).

## Run it on your computer

You need Python 3.11+, Docker (for the database) and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:7b-instruct
cp .env.example .env
docker compose up -d db          # Postgres with pgvector
pip install -e ".[dev]"
alembic upgrade head
uvicorn contract_intel.main:app  # http://127.0.0.1:8000
```

Check everything: `make check` (lint, types, tests), `make evals` (model-free quality gate),
`python -m contract_intel.evals baseline` (full model evaluation, about 45 minutes on a laptop).

The whole app in containers (it still uses Ollama on your machine):
`docker compose --profile full up --build`.

## Deploy it (free)

The repo includes a [Render](https://render.com) Blueprint, [`render.yaml`](render.yaml).

1. Create a free [Groq](https://console.groq.com) account and make an API key.
2. On Render: **New > Blueprint**, choose this repository, and paste the key when asked for
   `CI_LLM_API_KEY`.
3. Wait for the first build (the search models are downloaded into the image), then open the link.

Free-tier facts worth knowing: the service sleeps after 15 minutes of silence and wakes in about a
minute; uploaded files are lost when it restarts (the sample contracts make this harmless); the free
Postgres database expires after 30 days; 512 MB of memory is why the reranker is switched off there.
The demo has size, page and rate limits so a public link cannot run up a bill.

## Configuration

Everything is an environment variable starting with `CI_` (see [`.env.example`](.env.example)).

| Variable | Meaning | Default |
|---|---|---|
| `CI_DATABASE_URL` | Postgres connection string | local Docker database |
| `CI_LLM_PROVIDER` | `ollama` or `openai_compatible` | `ollama` |
| `CI_LLM_BASE_URL`, `CI_LLM_MODEL`, `CI_LLM_API_KEY` | Where the model is | local Ollama |
| `CI_LLM_PRICE_IN_PER_M`, `CI_LLM_PRICE_OUT_PER_M` | Price per million tokens, for the cost report | 0 |
| `CI_RERANKER_MODEL` | Search reranker; empty turns it off | MiniLM cross-encoder |
| `CI_DEMO_MODE`, `CI_MAX_UPLOAD_MB`, `CI_MAX_PAGES` | Public-demo notice and limits | off |
| `CI_RATE_LIMIT_*` | Requests per minute per client and overall | see `config.py` |

## Project layout

```
src/contract_intel/
  ingestion/   PDF to pages and chunks      retrieval/   embeddings, hybrid search
  extraction/  key terms                    risk/        risk rules and detectors
  qa/          answers with citations       evals/       the quality suite
  llm/         model clients                web/         the browser app
migrations/    database schema              evals/       labelled contracts and thresholds
```

## Limits

* No user accounts: anyone with the link sees every document. Do not put real client contracts on
  a public deployment.
* Text PDFs only (scanned pages need OCR, which is not included).
* One question at a time: the chat does not remember earlier turns.
* The language is English, and the risk catalogue is a starting set, not legal advice.
