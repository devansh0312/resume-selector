# AI-Powered Hiring Intelligence Platform

Production-style local platform for screening and ranking candidates from natural-language job descriptions using a multi-agent RAG architecture.

## What It Includes

- PySpark preprocessing for HTML resumes, deduplication, null handling, schema validation, regex cleaning, tokenization, stopword removal, skill normalization, metadata generation, and quality flags.
- BeautifulSoup with `html5lib` for malformed HTML parsing while preserving semantic resume sections.
- Semantic chunking by resume section using `RecursiveCharacterTextSplitter`.
- HuggingFace embeddings with `BAAI/bge-base-en-v1.5`.
- PGlite/Postgres-compatible `pgvector` schema for candidates, chunks, embeddings, job queries, and feedback.
- Hybrid retrieval with vector search, BM25 keyword scoring, and metadata filters.
- Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- LangGraph agents for resume parsing, skill matching, experience evaluation, technical evaluation, culture fit, and final scoring.
- Resume emotion/tone understanding for confidence, collaboration, ownership, clarity, and impact orientation.
- LangSmith tracing and DeepEval hooks for observability and quality checks.
- FastAPI backend and Streamlit recruiter dashboard.
- Recruiter feedback loop that lightly adjusts ranking scores from ratings and interview-selection signals.
- Hiring analytics dashboard for skill supply, selected-candidate skill demand, role mix, and experience distribution.
- Interview scheduling handoff stub and A2A message flow between recruiter, scheduling, and hiring-manager agents.

## Local Setup

Use Python 3.11 for local development. The PySpark, NumPy, sentence-transformers, and DeepEval stack is much smoother on 3.11 than on 3.13.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
Copy-Item .env.example .env
```

If `py -3.11` is not found, install Python 3.11 from python.org, then reopen PowerShell.

Fill `OPENAI_API_KEY` and `LANGSMITH_API_KEY` if tracing is enabled.

The default local setup uses SQLite so you do not need Postgres:

```powershell
python scripts/init_db.py
```

For a production-style Postgres/PGlite + pgvector setup, change `.env`:

```env
DB_BACKEND=postgres
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/hiring_intelligence
```

Then run `sql/schema.sql` against a pgvector-enabled database.

## Ingest Kaggle Dataset

```powershell
python scripts/ingest_dataset.py --limit 500
```

Without `--dataset-path`, the script downloads:
If you extracted the Kaggle archive into `./archive`, the script uses that local folder automatically:

```powershell
python scripts/ingest_dataset.py --limit 500
```

You can also pass the CSV directly:

```powershell
python scripts/ingest_dataset.py --dataset-path archive/Resume/Resume.csv --limit 500
```

If `./archive` is missing and `--dataset-path` is omitted, the script downloads:

```python
kagglehub.dataset_download("snehaanbhawal/resume-dataset")
```

## Run Services

```powershell
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

## API

- `POST /upload_resume`: parse, clean, validate, chunk, embed, and index one HTML resume.
- `POST /analyze_job_description`: detect vague recruiter prompts and return clarifying questions.
- `POST /search_candidates`: hybrid retrieve candidates for a job description.
- `POST /rank_candidates`: retrieve, rerank, run LangGraph agents, and return explainable rankings.
- `POST /feedback`: store recruiter feedback.
- `GET /analytics`: candidate pool, skill demand, feedback, and trend summaries.
- `POST /handoff_interview`: hand off a candidate to the scheduling agent.
- `POST /a2a/messages`: send recruiter/hiring-manager agent messages.
- `GET /a2a/messages`: list A2A collaboration messages.

`/rank_candidates` supports two local-development controls:

- `fast_mode=true`: returns retrieval-only rankings without cross-encoder or LLM agents.
- `require_specific=true`: rejects vague job descriptions with clarifying questions before expensive ranking starts.

## Evaluation And Guardrails

- DeepEval: [backend/evaluation/deepeval_runner.py](backend/evaluation/deepeval_runner.py) checks answer relevancy, faithfulness, and hallucination risk.
- Custom metrics: [backend/evaluation/custom_metrics.py](backend/evaluation/custom_metrics.py) includes skill coverage, experience fit, culture-match proxy, ranking stability, and diversity-at-k.
- Bias guardrails: [backend/evaluation/bias_guardrails.py](backend/evaluation/bias_guardrails.py) flags protected-attribute and exclusionary-language risks before ranking.
- LLM-as-judge: the LangGraph `culture_fit_agent` evaluates soft-skill and communication signals with `gpt-4o-mini`.

## Performance Benchmarking

Measure local candidates processed per second:

```powershell
python scripts/benchmark_screening.py --limit 10
```

Full benchmark including reranker and LLM agents:

```powershell
python scripts/benchmark_screening.py --limit 5 --full
```

## Optimization Notes

- Use `fast_mode=true` for high-volume screening and only run full agents on the top 3-5 candidates.
- Keep ingested embeddings in SQLite/Postgres and avoid re-ingesting unchanged resumes.
- Use `JOB_RESUME_EMBEDDING_MODEL` for a fine-tuned job-resume embedding model when available.
- Use `FINE_TUNED_RERANKER_MODEL` for a fine-tuned cross-encoder reranker when available.
- Keep prompts compact: pass top evidence chunks only, request compact JSON, and avoid sending full resumes to LLM agents.

## Feedback Loop And Collaboration

Recruiter feedback is stored in `recruiter_feedback`. In SQLite mode, hybrid retrieval applies a small confidence-weighted boost for candidates with positive ratings and interview-selection history. This is intentionally conservative: it demonstrates a feedback loop without letting noisy early feedback dominate semantic relevance.

The Streamlit app includes:

- Analytics tab: skill supply, selected-candidate skill demand, role distribution, and experience buckets.
- Interview handoff: creates an `interview_handoffs` record and an A2A scheduling message.
- Collaboration tab: shows A2A messages between recruiter, scheduling, and hiring-manager agents.

## Architecture

See [docs/architecture.mmd](docs/architecture.mmd).

```mermaid
flowchart LR
    K[Kaggle HTML Resume Dataset] --> S[PySpark Cleaning Pipeline]
    S --> P[(PGlite/Postgres + pgvector)]
    JD[Recruiter Job Description] --> R[Hybrid Retrieval]
    P --> R --> X[Cross-Encoder Reranker] --> G[LangGraph Agents] --> API[FastAPI] --> UI[Streamlit]
```

## Storage Notes

SQLite mode stores metadata, chunks, feedback, and embeddings locally in `data/local/hiring_intelligence.sqlite3`, with cosine similarity computed in Python. It is ideal for demos and local development. Postgres/PGlite with pgvector remains the scalable production-style option.
# resume-selector
