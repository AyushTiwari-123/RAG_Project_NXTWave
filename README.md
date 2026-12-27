# Arth · FinBase support assistant

## Problem statement

Customers need accurate answers to questions about FinBase financial products and policies. This assistant answers from the six supplied policy PDFs, cites the supporting source, and abstains when the knowledge base cannot support an answer.

## Project overview

The application ingests the FinBase PDFs, creates section-aware chunks and embeddings, and stores them in persistent ChromaDB. For each question, FastAPI retrieves relevant passages and either sends them to Gemini with grounding instructions or returns cited source passages if generation is disabled or unavailable. A React chat interface displays the answer and its source excerpts.

## Features

- Semantic retrieval across six financial support categories.
- Page, section, filename, and excerpt references for retrieved evidence.
- Gemini answers constrained to the retrieved context, with citation validation.
- Safe abstention for unsupported and out-of-scope questions.
- Follow-up question context, loading states, errors, and conversation reset in the UI.
- Persistent ChromaDB indexing that skips unchanged PDFs and replaces changed sources.
- Retrieval evaluation set, manual Gemini review runner, and Pytest coverage.

## Technology stack

| Area | Choice |
| --- | --- |
| Backend | Python, FastAPI, Uvicorn |
| PDF extraction | pypdf |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector database | Persistent ChromaDB, cosine distance |
| Answer generation | Gemini through the official `google-genai` SDK |
| Frontend | React and Vite |
| Tests and evaluation | Pytest and a 25-question live-API evaluation set |

## System architecture

```mermaid
flowchart TD
  subgraph Ingestion
    PDFs[Six FinBase PDFs] --> Extract[pypdf extraction]
    Extract --> Clean[Text cleanup, section-aware chunking, metadata]
    Clean --> Embed[Sentence Transformer embeddings]
    Embed --> DB[(Persistent ChromaDB)]
  end

  subgraph Question answering
    User[Customer] --> UI[React chat]
    UI --> API[FastAPI /api/ask]
    API --> Scope[Scope check and follow-up context]
    Scope --> QueryEmbed[Query embedding]
    QueryEmbed --> Search[Chroma cosine search and lexical scoring]
    DB --> Search
    Search --> Gate[Relevance check, ranking, deduplication]
    Gate --> Choice{Gemini available?}
    Choice -->|Yes| Gemini[Grounded Gemini answer]
    Choice -->|No or failed| Extractive[Cited passage fallback]
    Gemini --> Result[Answer, citations, source metadata]
    Extractive --> Result
    Result --> UI
  end
```

## RAG pipeline

At startup, the backend hashes each PDF and checks whether its source version has already been indexed. It extracts and cleans the PDF text, preserves headings and table content, and creates overlapping chunks with filename, page, section, category, and source-hash metadata. The embedding model creates normalized vectors, which are upserted into ChromaDB.

At query time, the same embedding model creates a query vector. Retrieval applies a document-category filter when the question identifies a category, combines semantic and lexical signals, promotes a few known high-value policy passages, applies a relevance gate, and limits duplicate pages. Gemini receives only the selected evidence and must answer from that context. Citations are limited to the returned source records.

## Dataset description

| File | Subject |
| --- | --- |
| `sample_1.pdf` | Fixed deposits and wealth products |
| `sample_2.pdf` | Payments, UPI, refunds, and settlement |
| `sample_3.pdf` | Credit cards, fees, and rewards |
| `sample_4.pdf` | Savings accounts and banking operations |
| `sample_5.pdf` | Personal loans and repayment policies |
| `sample_6.pdf` | KYC, compliance, and security |

The project PDFs match the six datasets supplied with the assessment.

## Document preprocessing

Preprocessing normalizes whitespace and broken words, corrects the extracted square rupee glyph to `₹`, removes the generated table of contents, and preserves headings, policy values, and table text. FAQ chunks that cite a nested section inherit the parent section metadata when no separate subsection heading exists.

## Chunking strategy

Chunks are created page by page with a target maximum of 900 characters and 120 characters of overlap. Section headings and product subsection headings are kept at chunk boundaries when possible. Each chunk retains source filename, page, section, and category metadata.

## Embedding model

The application uses `sentence-transformers/all-MiniLM-L6-v2` for document and query embeddings. It loads the model once in the API process and normalizes vectors for cosine retrieval. `EMBEDDING_DEVICE` can be set to `cpu`; `auto` uses an available supported device.

## Vector database

ChromaDB persists to `VECTOR_DB_PATH`, defaulting to `storage/chroma`. Each record stores the text, embedding, source filename, source hash, page, section, and category. In a deployed environment, this path must be backed by persistent storage or the index must be rebuilt from the bundled PDFs.

## Retrieval strategy

The query searches Chroma by cosine distance and combines the returned candidates with lexical matching. Category filtering and targeted evidence promotion improve retrieval for known policy patterns. Results are ranked, deduplicated, and filtered by a relevance threshold before they reach Gemini. The API returns the selected passages and their actual source metadata.

## LLM and prompt strategy

Gemini is configured through `GEMINI_API_KEY` and `GEMINI_MODEL`. The system prompt treats the question and retrieved passages as reference data, requires context-only answers, preserves financial conditions and values, and restricts citation numbers to returned sources. If generation is not configured or fails, the app returns an extractive answer from the retrieved passages. `/api/ask` also supports `generate_answer: false` for retrieval-only evaluation.

## API documentation

FastAPI serves interactive OpenAPI documentation at `/docs`.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Reports index readiness, document and chunk counts, and Gemini configuration state. |
| `POST /api/ask` | Accepts a question, optional history, and optional `generate_answer` flag; returns answer, sources, and grounding/generation status. |
| `POST /api/reindex` | Rebuilds the index when `ALLOW_REINDEX=true`. |

Example request:

```json
{
  "question": "What is the minimum fixed deposit amount?",
  "history": [],
  "generate_answer": true
}
```

## Installation instructions

Python 3.11 or newer and Node.js are recommended. The first backend startup may download the embedding model.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
cd frontend
npm install
npm run build
cd ..
python -m uvicorn main:app --reload
```

Run the backend command from the project root. Open `http://127.0.0.1:8000`; FastAPI docs are at `/docs`.

## Environment variables

| Setting | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Optional Gemini key; keep it private. |
| `GEMINI_MODEL` | Gemini generation model. |
| `EMBEDDING_MODEL` | Sentence Transformers model used for indexing and querying. |
| `EMBEDDING_DEVICE` | `auto` or an explicit device such as `cpu`. |
| `DATA_DIR` | Source PDF directory. |
| `VECTOR_DB_PATH` | Chroma persistence directory. |
| `CORS_ORIGINS` | Comma-separated trusted browser origins. |
| `APP_ENV` | Set to `production` in production; production mode rejects wildcard CORS. |
| `ALLOW_REINDEX` | Enables the protected reindex endpoint when `true`. |

Never commit `.env` or expose the Gemini key in frontend code.

## Running the backend

From the project root, activate the virtual environment and run:

```bash
python -m uvicorn main:app --reload
```

## Running the frontend

The production build is served by FastAPI from `frontend/dist`. For Vite development, start FastAPI in one terminal, then run:

```bash
cd frontend
npm run dev
```

## Evaluation methodology

`evaluation/questions.json` contains 25 questions across the six documents: 24 answerable questions and one unsupported home-loan question. `python -m evaluation.run` calls the live API with Gemini generation disabled, so it measures retrieval and evidence rather than generated-answer quality. It reports document-label Precision@5, document Recall@5, MRR, answer-fact evidence recall, section recall, unsupported-query abstention accuracy, and per-case details. A case passes when its expected document is retrieved and all listed facts appear in the answer or returned evidence; section recall is reported separately.

Generated answers are reviewed separately with six Gemini-enabled category checks:

```bash
python -m evaluation.manual_generation_review
```

Review factual values and conditions, `grounded`, `generation_status`, the cited source numbers, and the source file/page/section for each answer.

## Evaluation results

Latest retrieval evaluation:

| Metric | Result |
| --- | ---: |
| Questions | 25 (24 answerable) |
| Cases passed | 25/25 |
| Precision@5 | 0.983 |
| Document recall@5 | 1.000 |
| MRR | 1.000 |
| Fact evidence recall@5 | 1.000 |
| Section recall@5 | 1.000 |
| Unsupported abstention accuracy | 1.000 |

Precision@5 is document-label based in this evaluator. It is not a claim that every returned chunk is relevant. The evaluation suite does not automatically score Gemini-generated answers.

The manual Gemini review covered one question from each category: FD minimum, failed UPI debit, Neo cashback, savings rates, personal-loan processing fee, and Video KYC. All six returned `generation_used: true`, `generation_status: "generated"`, and `grounded: true`; each included the expected PDF and the listed answer facts.

## Automated tests

Install the development dependencies with `python -m pip install -r requirements-dev.txt`, then run backend tests with:

```bash
python -m pytest -q
```

The latest local run passed 17 tests. The frontend production build also passed with `npm run build`.

## Limitations

- The evaluation set contains 25 questions and one unsupported case; it is not broad coverage of every wording or unsupported topic.
- Gemini answer correctness was manually reviewed for six representative questions, not automatically graded across all 25 cases.
- Local Chroma storage is persistent on disk. Production needs an attached persistent volume or a verified rebuild process.
- The project has no public deployment URL yet.

## Future improvements

- Expand manual answer and citation reviews to more paraphrases, conditions, and unsupported questions.
- Add automated answer-correctness and citation checks alongside retrieval metrics.
- Evaluate a reranker and stronger suppression of irrelevant but same-document chunks.
- Add production monitoring for latency, provider errors, and retrieval quality.

## Deployment

A Dockerfile builds the React frontend and Python backend. The production image installs CPU-only PyTorch, pins embedding inference to CPU, limits math-library threads, and excludes test-only packages. Embedding batches are limited to eight chunks to reduce peak memory while indexing. The documented start command is `uvicorn main:app --host 0.0.0.0 --port $PORT`. Configure a persistent volume at `VECTOR_DB_PATH`, set the Gemini key as a platform secret, set `APP_ENV=production`, and configure an explicit `CORS_ORIGINS` allowlist. The app has not yet been publicly deployed, so there is no deployment URL to list.
