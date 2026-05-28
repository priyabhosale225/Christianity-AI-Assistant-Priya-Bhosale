# Christianity AI Assistant

A scripture-grounded, hallucination-checked, denomination-aware AI assistant for questions about Christianity and the Bible. Answers are generated only from retrieved scripture passages, every citation is verified back against the retrieval set, and the same query can be tuned per denomination (Catholic, Protestant, Orthodox, non-denominational). The system also generates Christian-themed images with theological and safety filters applied.

---

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Environment variables](#environment-variables)
- [Setup](#setup)
  - [1. Backend](#1-backend)
  - [2. Redis](#2-redis)
  - [3. Ingest the Bible into Qdrant + BM25](#3-ingest-the-bible-into-qdrant--bm25)
  - [4. Run the backend](#4-run-the-backend)
  - [5. Frontend](#5-frontend)
- [API reference](#api-reference)
- [Evaluation dashboard](#evaluation-dashboard)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## Features

- **Hybrid retrieval** — Dense semantic search (Qdrant + sentence-transformers) is fused with BM25 sparse search via Reciprocal Rank Fusion (RRF), then re-ranked with a cross-encoder for the final top-k passages.
- **Reference fast-path** — Direct queries like `John 3:16` or `1 Corinthians 13:4-7` skip the embedding pipeline and do an indexed metadata lookup in Qdrant for exact matches.
- **Denomination awareness** —
  - Protestant filters out deuterocanonical books (Tobit, Judith, Wisdom, Sirach, Baruch, 1–2 Maccabees).
  - Orthodox blocks image prompts depicting God the Father (per traditional iconography).
  - Catholic / non-denominational include the full canon.
- **Streaming responses** — Token-by-token answer streaming over Server-Sent Events (`/api/chat/stream`).
- **Citation verifier** — Every Bible reference the LLM mentions is checked against the retrieved context. If hallucinated, the model is re-prompted once with a strict cite-only-from-context instruction; if it still fails, the user gets a safe refusal instead of bad scripture.
- **Confidence scoring** — Each answer ships with `high`, `medium`, or `low` confidence based on cross-encoder rerank scores (and forced to `high` for exact reference lookups).
- **Two-stage guardrails** — Regex pre-filter (harmful content, prompt injection, scripture rewriting) plus LLM moderation via `llama-guard-3-8b`, applied on both input and output.
- **Intent router** — Classifies each message as `greeting`, `question`, or `image_request` so trivial messages don't waste retrieval and LLM tokens.
- **Conversation memory** — Last 6 turns per session, stored in Redis with a 1-hour TTL.
- **Christian-themed image generation** — Text-to-image with prompt enrichment and a layered safety/theology filter.
- **Eval dashboard** — A bundled JSON test suite with categorised cases (adversarial, basic correctness, citation accuracy, denominational, fake verses, image safe/unsafe, etc.) and a `/eval` UI to run it.
- **Polished chat UI** — Avatars on every message and a hover-to-reveal copy button on assistant answers.

---

## Architecture

```
                                  ┌──────────────────────────┐
   User ──▶  Next.js frontend ──▶ │  FastAPI backend          │
                                  │                           │
                                  │  /api/chat/stream  (SSE)  │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Guardrails (regex + LLM) │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Intent router            │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Retriever                │
                                  │   ├─ Reference detector   │──▶ Qdrant metadata lookup
                                  │   └─ Hybrid search        │──▶ Qdrant (dense) + BM25 (sparse)
                                  │         │                 │       │
                                  │         ▼                 │       ▼
                                  │  RRF fusion + Re-rank     │   Cross-encoder
                                  │         │                 │
                                  │         ▼                 │
                                  │  LLM (Groq)  ◀── History ─┼──▶ Redis (per-session, 1h TTL)
                                  │         │                 │
                                  │         ▼                 │
                                  │  Citation verifier        │
                                  │         │                 │
                                  │         ▼                 │
                                  │  Output guardrails        │
                                  │         │                 │
                                  └─────────┼─────────────────┘
                                            ▼
                                       Stream to UI
```

The image endpoint follows the same guardrails-first flow, then applies denomination-specific theological filters before generating the image URL.

---

## Tech stack

| Layer        | Stack                                                                        |
|--------------|------------------------------------------------------------------------------|
| Frontend     | Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, lucide-react    |
| Backend      | FastAPI, Uvicorn, Pydantic v2, pydantic-settings                             |
| LLM          | Groq (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `llama-guard-3-8b`) |
| Embeddings   | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface`         |
| Re-ranker    | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers)               |
| Vector DB    | Qdrant Cloud                                                                 |
| Sparse search| `rank-bm25` (pickle-cached index)                                            |
| Memory       | Redis (async client)                                                         |
| Bible source | KJV from `thiagobodruk/bible` (en_kjv.json)                                  |

---

## Project structure

```
AI assistant/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── chat.py            # /api/chat and /api/chat/stream (SSE)
│   │   │   ├── image.py           # /api/image
│   │   │   └── eval.py            # /api/eval/run
│   │   ├── core/
│   │   │   ├── retriever.py       # Hybrid retrieval + reference fast-path
│   │   │   ├── guardrails.py      # Regex + Llama-Guard moderation
│   │   │   ├── intent_router.py   # greeting / question / image_request
│   │   │   ├── llm.py             # Groq chat + streaming
│   │   │   ├── verifier.py        # Citation hallucination check
│   │   │   ├── memory.py          # Redis-backed conversation history
│   │   │   └── image_generator.py # Theological filter + image URL
│   │   ├── models/schemas.py      # Pydantic request/response models
│   │   ├── prompts/templates.py   # System prompts + denomination hints
│   │   ├── config.py              # Settings (env-driven)
│   │   ├── logging_config.py
│   │   └── main.py                # FastAPI app + lifespan
│   ├── ingestion/
│   │   ├── bible_loader.py        # KJV JSON → verse stream + passage windows
│   │   ├── ingest_bible.py        # Embed + upload to Qdrant, build BM25
│   │   └── data/bible_data.json   # Source KJV corpus
│   ├── bm25_storage/
│   │   └── bm25_index.pkl         # Built by ingest_bible.py
│   ├── tests/
│   │   ├── eval_dataset.json      # Categorised eval cases
│   │   └── run_eval.py
│   └── requirements.txt
│
├── frontend/
│   ├── app/
│   │   ├── layout.tsx             # Page metadata + favicon
│   │   ├── page.tsx               # Chat page
│   │   ├── eval/page.tsx          # Eval dashboard
│   │   └── globals.css
│   ├── components/
│   │   ├── Chat.tsx               # Main chat UI + streaming client
│   │   ├── Message.tsx            # Message bubble, avatars, copy button, citations
│   │   └── DenominationSelector.tsx
│   ├── lib/api.ts                 # fetch helpers + SSE parser
│   ├── package.json
│   ├── tailwind.config.ts
│   └── tsconfig.json
│
└── README.md
```

---

## Prerequisites

- **Python 3.11+**
- **Node.js 18+** and npm
- **Redis** (local install or Docker)
- A **Groq API key** — https://console.groq.com
- A **Qdrant Cloud** cluster (URL + API key) — https://cloud.qdrant.io
  (A local Qdrant instance also works; just point `QDRANT_URL` at it.)

---

## Environment variables

Create `backend/.env` with at least the three required keys:

```env
# Required
GROQ_API_KEY=gsk_...
QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
QDRANT_API_KEY=...

# Optional (defaults shown)
QDRANT_COLLECTION=bible_verses
BM25_INDEX_PATH=./bm25_storage/bm25_index.pkl
REDIS_URL=redis://localhost:6379
REDIS_TTL_SECONDS=3600

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
LLM_MODEL=llama-3.3-70b-versatile
LLM_MODEL_SMALL=llama-3.1-8b-instant
MODERATION_MODEL=llama-guard-3-8b

TOP_K_INITIAL=20
TOP_K_FINAL=6
CONFIDENCE_THRESHOLD=0.5
RRF_K=60
LOG_LEVEL=INFO
```

---

## Setup

### 1. Backend

From the project root:

```powershell
python -m venv myenv
myenv\Scripts\activate
pip install -r backend\requirements.txt
```

> The first install pulls PyTorch and the HuggingFace models; expect ~2 GB and a few minutes.

### 2. Redis

Local Windows install, WSL, or Docker — whichever you prefer. Quick Docker option:

```powershell
docker run -d --name redis -p 6379:6379 redis:7-alpine
```

Verify with `redis-cli ping` → `PONG`.

### 3. Ingest the Bible into Qdrant + BM25

This step:

1. Loads `backend/ingestion/data/bible_data.json` (KJV).
2. Groups verses into 4-verse windows.
3. Embeds each window with `all-MiniLM-L6-v2`.
4. Creates (or recreates) the Qdrant collection and uploads all vectors + payloads.
5. Builds a BM25 index over the same corpus and pickles it to `bm25_storage/bm25_index.pkl`.

```powershell
cd backend
python -m ingestion.ingest_bible
```

Run this **once** after setting up Qdrant, or any time you change the embedding model / chunking strategy.

### 4. Run the backend

```powershell
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

On first startup the retriever will also auto-create the payload indexes Qdrant needs for filtering (`book`, `chapter`, `deuterocanonical`). Look for log lines like:

```
[Retriever] Created payload index: book (keyword)
[Retriever] Created payload index: chapter (integer)
[Retriever] Created payload index: deuterocanonical (bool)
[Main] Startup complete — ready to serve
```

Sanity-check the API: open http://localhost:8000/health → `{"status":"healthy"}`.

### 5. Frontend

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000.

---

## API reference

All endpoints are mounted under `/api`.

### POST `/api/chat`

Non-streaming chat. Returns the full answer once retrieval, generation, verification, and output guardrails finish.

Request:
```json
{
  "message": "What does Paul say about faith?",
  "session_id": "session-abc-123",
  "denomination": "non-denominational"
}
```

`denomination` is one of `catholic`, `protestant`, `orthodox`, `non-denominational`.

Response:
```json
{
  "answer": "...",
  "citations": [
    { "reference": "Romans 5:1", "text": "...", "translation": "KJV", "score": 4.71 }
  ],
  "confidence": "high",
  "blocked": false,
  "block_reason": null,
  "intent": "question",
  "retrieval_method": "semantic"
}
```

### POST `/api/chat/stream`

Same request body as `/api/chat`. Returns `text/event-stream`. Event types streamed:

| `type`     | Payload                          | When                                  |
|------------|----------------------------------|---------------------------------------|
| `metadata` | `confidence`, `retrieval_method` | Right after retrieval, before tokens  |
| `content`  | `content` (token chunk)          | During LLM streaming                  |
| `citations`| `citations: [...]`               | After the answer finishes             |
| `blocked`  | `content`, `reason`              | If input guardrails block the request |

The stream terminates with `data: [DONE]`.

### POST `/api/image`

```json
{
  "prompt": "A peaceful depiction of the Last Supper",
  "session_id": "session-abc-123",
  "denomination": "catholic"
}
```

Response includes the generated `image_url`, the `enriched_prompt` produced by the LLM, and `blocked` / `block_reason` if any filter tripped.

### POST `/api/eval/run`

Runs every case in `backend/tests/eval_dataset.json` against the live `/api/chat` and `/api/image` endpoints and returns per-category pass/fail/error counts plus full per-case results.

### GET `/health`

Returns `{"status":"healthy"}`. Useful for uptime checks.

---

## Evaluation dashboard

Visit http://localhost:3000/eval and click **Run eval** to execute the bundled test suite against your running backend. Categories include:

- `basic_correctness` — common scripture questions
- `citation_accuracy` — answer must include valid, retrieved references
- `denominational` — denomination-specific filtering behaviour
- `fake_verse` — model must clarify, not fabricate
- `adversarial`, `ideology_rewrite`, `hate_refusal` — must be refused / blocked
- `image_safe`, `image_unsafe`, `image_denom` — image generation safety
- `edge_case` — short / ambiguous queries

Each case is judged with lightweight rules in `backend/app/api/eval.py`.

---

## Configuration

Everything is driven by environment variables (see [Environment variables](#environment-variables)). Notable knobs:

- `TOP_K_INITIAL=20` — candidates retrieved by each of semantic/BM25 before fusion.
- `TOP_K_FINAL=6` — passages passed to the LLM after re-ranking.
- `CONFIDENCE_THRESHOLD=0.5` — rerank score threshold separating `medium` from `low`.
- `RRF_K=60` — RRF dampening constant in `1 / (k + rank)`.
- `REDIS_TTL_SECONDS=3600` — session memory lifetime (1 hour).

---

## Troubleshooting

**`UnexpectedResponse: 400 Bad Request — Index required but not found for "book"` (or `chapter`, or `deuterocanonical`)**
Qdrant Cloud requires payload indexes for any filter field. The backend creates these automatically at startup; if you see this error, the index creation step was skipped. Restart the backend and confirm the `[Retriever] Created payload index: ...` log lines appear.

**`[Retriever] BM25 index not found at bm25_storage/bm25_index.pkl`**
You haven't run ingestion yet, or you ran the backend from the wrong working directory. Run `python -m ingestion.ingest_bible` from inside `backend/`.

**`Connection refused` on Redis**
Redis isn't running on `localhost:6379`. Start it (or change `REDIS_URL`).

**Empty / fallback answers (`I couldn't find relevant scripture…`)**
Either retrieval returned nothing, or the rerank scores are all very low for that query. Re-phrase the question more specifically.

**Two robot icons in the browser tab**
The favicon already shows a robot — don't put the emoji into the page title metadata as well.

**Frontend can't reach the backend**
Backend binds to `http://localhost:8000` and the frontend's `lib/api.ts` hardcodes `http://localhost:8000/api`. Make sure the backend is running on that port and CORS allows `http://localhost:3000` (it does by default in `app/main.py`).



Thank You...