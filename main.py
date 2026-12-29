"""FastAPI backend for the Enterprise RAG Chatbot.

Endpoints:
  GET  /health          -> status + indexed chunk count
  POST /ingest          -> {filename, text} adds a document to the index
  POST /chat            -> {question, top_k?} returns grounded answer + sources

On startup, any .md/.txt files in ../sample_docs are indexed so the demo
answers questions immediately.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .rag import RagIndex, generate_answer

app = FastAPI(title="Enterprise RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

index = RagIndex()


@app.on_event("startup")
def load_sample_docs() -> None:
    sample_dir = Path(__file__).resolve().parents[2] / "sample_docs"
    if sample_dir.is_dir():
        for path in sorted(sample_dir.glob("*.*")):
            if path.suffix.lower() in {".md", ".txt"}:
                index.add_document(path.read_text(encoding="utf-8"), path.name)


class IngestRequest(BaseModel):
    filename: str
    text: str


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(index.chunks)}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    added = index.add_document(req.text, req.filename)
    return {"filename": req.filename, "chunks_added": added,
            "indexed_chunks": len(index.chunks)}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    hits = index.search(req.question, top_k=req.top_k)
    return {"answer": generate_answer(req.question, hits), "sources": hits}
