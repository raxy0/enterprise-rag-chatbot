# Enterprise RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions over
company documents, with sources cited for every answer. Built with
**React + FastAPI + FAISS**.

> Note: this is a clean rebuild of my earlier enterprise RAG project,
> rewritten as a small, readable, runnable version of the same architecture
> (document chunking → embeddings → FAISS retrieval → grounded generation).

## How it works

1. **Ingest** — documents (`.txt`/`.md`) are split into overlapping chunks
   (800 chars, 120 overlap, sentence-aware boundaries) in `backend/app/rag.py`.
2. **Embed** — chunks are embedded with
   `sentence-transformers/all-MiniLM-L6-v2` when installed. If it isn't
   (offline/CI), a deterministic hashing embedder is used so the demo still
   runs with no downloads and no API key — weaker semantically, by design
   only a fallback.
3. **Index** — vectors are L2-normalised and stored in a FAISS
   `IndexFlatIP` (inner product = cosine similarity). If `faiss-cpu` is
   missing, a NumPy brute-force search with identical semantics is used.
4. **Retrieve + answer** — the top-k chunks for a question are retrieved.
   With `OPENAI_API_KEY` set, an OpenAI-compatible LLM answers **only from
   the retrieved context** and cites sources. Without a key, the answer is
   extractive — built from the retrieved sentences themselves, so it cannot
   hallucinate beyond the documents.
5. **Frontend** — a minimal React (Vite) chat UI with document upload and
   source display, talking to the FastAPI backend over REST.

## Tech stack

- Frontend: React 18 + Vite
- Backend: FastAPI (Python 3.11+)
- Vector store: FAISS (`faiss-cpu`)
- Embeddings: sentence-transformers `all-MiniLM-L6-v2` (hashing fallback)
- LLM (optional): any OpenAI-compatible API via `OPENAI_API_KEY`

## Run locally

Backend (indexes `sample_docs/` on startup, so it answers immediately):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev   # http://localhost:5173
```

Try: *"How many days of annual leave do I get?"* or
*"When do production releases happen?"* — then upload your own `.txt`/`.md`.

Optional LLM answers: copy `.env.example` to `.env`, set `OPENAI_API_KEY`
(and optionally `OPENAI_BASE_URL` / `LLM_MODEL`), and export it before
starting the backend. No key is needed for the extractive demo mode.

## API

| Endpoint | Body | Returns |
| --- | --- | --- |
| `GET /health` | — | status + indexed chunk count |
| `POST /ingest` | `{filename, text}` | chunks added |
| `POST /chat` | `{question, top_k?}` | grounded `answer` + `sources` (text, file, score) |

## Tests

```bash
cd backend
EMBEDDER=hashing python -m pytest tests/ -q
```

Covers chunking, retrieval relevance, grounded extractive answers, and
honest behaviour on an empty index.

## Design decisions & trade-offs

- **Exact search (`IndexFlatIP`) over ANN indexes** — at enterprise-doc
  demo scale (thousands of chunks) exact cosine is fast and has no recall
  loss; IVF/HNSW would be the next step past ~100k chunks.
- **Grounded by construction** — the LLM prompt forbids answering outside
  the retrieved context, and the no-key mode only quotes documents.
- **Graceful degradation** — missing FAISS, missing embedding model, or
  missing LLM key each fall back instead of crashing, which keeps the
  project demoable anywhere.

## What I'd improve next

- Hybrid search (BM25 + vectors) and a reranker for retrieval quality
- An evaluation set (question → expected source) to measure recall@k
- Streaming responses and conversation memory with query rewriting
- PDF/DOCX ingestion and per-document access control
