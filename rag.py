"""Core RAG pipeline: chunk -> embed -> FAISS index -> retrieve -> grounded answer.

Design choices (kept deliberately small and readable):
- Embeddings: sentence-transformers (all-MiniLM-L6-v2) when installed;
  otherwise a deterministic hashing embedder so the demo runs offline
  with no downloads and no API key. The hashing fallback is weaker
  semantically -- it exists for demo/CI, not as a quality claim.
- Vector search: FAISS IndexFlatIP over L2-normalised vectors (= cosine).
  If faiss-cpu is not installed, falls back to a NumPy brute-force search
  with identical semantics, so tests run anywhere.
- Generation: if OPENAI_API_KEY is set, calls an OpenAI-compatible chat
  API with the retrieved chunks as context and a "answer only from context"
  instruction. Without a key, returns an extractive answer built from the
  top retrieved sentences -- grounded by construction, never invented.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

EMBED_DIM = 384


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping character chunks on sentence-ish bounds."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking at the last sentence end inside the window.
            cut = text.rfind(". ", start, end)
            if cut > start + chunk_size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (offline fallback)."""

    dim = EMBED_DIM

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vecs[i, h % self.dim] += 1.0
        return _normalise(vecs)


class SentenceTransformerEmbedder:
    """Real semantic embeddings via sentence-transformers, if installed."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True).astype(np.float32)
        return _normalise(vecs)


def _normalise(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def make_embedder():
    if os.getenv("EMBEDDER", "").lower() == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return HashingEmbedder()


@dataclass
class Chunk:
    text: str
    source: str


@dataclass
class RagIndex:
    embedder: object = field(default_factory=make_embedder)
    chunks: list[Chunk] = field(default_factory=list)
    _vectors: np.ndarray | None = None
    _faiss_index: object | None = None

    def add_document(self, text: str, source: str) -> int:
        pieces = chunk_text(text)
        if not pieces:
            return 0
        new_vectors = self.embedder.encode(pieces)
        self.chunks.extend(Chunk(text=p, source=source) for p in pieces)
        self._vectors = (
            new_vectors if self._vectors is None
            else np.vstack([self._vectors, new_vectors])
        )
        self._rebuild_faiss()
        return len(pieces)

    def _rebuild_faiss(self) -> None:
        if faiss is None or self._vectors is None:
            self._faiss_index = None
            return
        index = faiss.IndexFlatIP(self._vectors.shape[1])
        index.add(self._vectors)
        self._faiss_index = index

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.chunks or self._vectors is None:
            return []
        q = self.embedder.encode([query])
        k = min(top_k, len(self.chunks))
        if self._faiss_index is not None:
            scores, idx = self._faiss_index.search(q, k)
            pairs = zip(idx[0].tolist(), scores[0].tolist())
        else:  # NumPy fallback, same cosine semantics
            sims = (self._vectors @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [
            {"text": self.chunks[i].text, "source": self.chunks[i].source,
             "score": round(float(s), 4)}
            for i, s in pairs if i >= 0
        ]


def generate_answer(question: str, hits: list[dict]) -> str:
    """Grounded answer: LLM if a key is configured, else extractive."""
    if not hits:
        return "I don't have any indexed documents that cover that yet."
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return _llm_answer(question, hits, api_key)
    # Extractive fallback: quote the most relevant retrieved sentences.
    sentences = []
    for hit in hits[:2]:
        sentences.extend(re.split(r"(?<=[.!?])\s+", hit["text"]))
    q_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    ranked = sorted(
        sentences,
        key=lambda s: len(q_terms & set(re.findall(r"[a-z0-9]+", s.lower()))),
        reverse=True,
    )
    best = [s.strip() for s in ranked[:3] if s.strip()]
    return " ".join(best) if best else hits[0]["text"]


def _llm_answer(question: str, hits: list[dict], api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    context = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content":
             "Answer only from the provided context. If the context does not "
             "contain the answer, say so. Cite sources like [filename]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.1,
    )
    return resp.choices[0].message.content or ""
