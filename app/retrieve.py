"""Hybrid retrieval: BM25 keyword search + dense embeddings, fused with RRF.

Why hybrid
----------
- BM25 is good at exact policy words ("per diem", "medical certificate").
- Embeddings are good when the employee words it differently from the
  policy ("time off" vs "annual leave", "lost my laptop" vs "loss or theft").
- Reciprocal Rank Fusion (RRF) combines the two rankings without having to
  put BM25 scores and cosine similarities on the same scale:
      fused_score(chunk) = sum over retrievers of 1 / (RRF_K + rank)

Why no vector database
----------------------
There are about 50 chunks. Cosine similarity over them with numpy takes well
under a millisecond, so an in-memory numpy array is enough. A vector DB would
only add setup. Above roughly 100k chunks, or with concurrent writes, I would
switch to one (FAISS or Chroma) behind the same functions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from app.ingest import Chunk

# Words that carry no meaning for search. Without this, a question like
# "What is the capital of France?" would "match" every policy on "is" / "the".
STOPWORDS = {
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "but", "by", "can", "company", "could", "did", "do",
    "does", "for", "from", "get", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "me", "much", "my", "need", "next", "of", "on",
    "or", "our", "should", "so", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "under", "up", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your", "policy", "policies", "employee", "employees",
}

TOKEN = re.compile(r"[a-z0-9]+")


# Endings to cut off so different forms of a word match:
# "approve", "approved", "approval" -> "approv"; "trips" -> "trip".
# Checked longest first. This is a deliberately tiny stemmer, not perfect.
SUFFIXES = ("ations", "ation", "ings", "ing", "als", "al", "ed", "es", "s", "e")


def stem(word: str) -> str:
    """Cut one common ending off a word, keeping at least 4 letters."""
    if word.isdigit():
        return word
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter or digit, drop stopwords, stem.

    Numbers like "25,000" become "25" and "000"; that is fine for BM25.
    """
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors (one row per text)."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HuggingFaceEmbedder:
    """Local sentence-transformers model, e.g. BAAI/bge-small-en-v1.5.

    The model is downloaded from Hugging Face the first time (about 130 MB)
    and then runs offline on CPU.
    """

    # bge models were trained with this prefix on queries (not on documents).
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str) -> None:
        # Imported here so tests that use a fake embedder don't load torch.
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self.QUERY_PREFIX if "bge" in self.name.lower() else ""
        return self._model.encode([prefix + text], normalize_embeddings=True)[0]


@dataclass
class RetrievalResult:
    """What retrieval found for one question."""

    chunks: list[Chunk]  # fused top-k, best first; these go to Claude
    bm25_ranking: list[str] = field(default_factory=list)  # chunk ids, best first
    dense_ranking: list[str] = field(default_factory=list)  # chunk ids, best first
    hybrid_ranking: list[str] = field(default_factory=list)  # chunk ids, best first
    top_dense_score: float = 0.0  # best cosine similarity (used by the gate)
    matched_terms: int = 0  # question words that appear anywhere in the policies
    gate_refused: bool = False  # True = refuse without calling Claude


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        cache_dir: Path | None = None,
        candidates_per_retriever: int = 10,
        top_k: int = 8,
        rrf_k: int = 60,
        dense_gate_threshold: float = 0.55,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.candidates = candidates_per_retriever
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.dense_gate_threshold = dense_gate_threshold

        texts = [c.search_text for c in chunks]

        # Keyword side.
        tokenized = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)
        self.vocabulary = {tok for doc in tokenized for tok in doc}

        # Dense side: one unit vector per chunk, cached on disk.
        self.matrix = self._load_or_embed(texts, cache_dir)

    def _load_or_embed(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        """Embed all chunks, reusing a cached copy if the texts and model are unchanged."""
        if cache_dir is None:
            return np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)

        key_source = json.dumps({"model": self.embedder.name, "texts": texts})
        key = hashlib.sha256(key_source.encode("utf-8")).hexdigest()[:16]
        path = Path(cache_dir) / f"embeddings_{key}.npy"
        if path.exists():
            return np.load(path)
        matrix = np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        return matrix

    def bm25_rank(self, question: str) -> list[int]:
        """Chunk indexes ranked by BM25, best first, only chunks with score > 0."""
        scores = self.bm25.get_scores(tokenize(question))
        order = np.argsort(-scores)
        return [int(i) for i in order if scores[i] > 0][: self.candidates]

    def dense_rank(self, question: str) -> tuple[list[int], float]:
        """Chunk indexes ranked by cosine similarity, and the best similarity."""
        query = np.asarray(self.embedder.embed_query(question), dtype=np.float32)
        # Vectors are unit length, so the dot product is the cosine similarity.
        sims = self.matrix @ query
        order = np.argsort(-sims)
        return [int(i) for i in order[: self.candidates]], float(sims[order[0]])

    def rrf(self, *rankings: list[int]) -> list[int]:
        """Reciprocal Rank Fusion of several rankings (lists of chunk indexes)."""
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused, key=lambda i: fused[i], reverse=True)

    def retrieve(self, question: str) -> RetrievalResult:
        bm25 = self.bm25_rank(question)
        dense, top_dense = self.dense_rank(question)
        hybrid = self.rrf(bm25, dense)[: self.top_k]

        matched = len(set(tokenize(question)) & self.vocabulary)

        # The refusal gate uses the raw dense similarity and the word overlap,
        # NOT the fused RRF score. RRF only looks at ranks, so even a question
        # about the weather gets a "top" chunk with a normal-looking RRF score.
        # We only refuse early when BOTH signals say "unrelated". Everything
        # else goes to Claude, which makes the finer call.
        gate_refused = matched == 0 and top_dense < self.dense_gate_threshold

        ids = [c.chunk_id for c in self.chunks]
        return RetrievalResult(
            chunks=[self.chunks[i] for i in hybrid],
            bm25_ranking=[ids[i] for i in bm25],
            dense_ranking=[ids[i] for i in dense],
            hybrid_ranking=[ids[i] for i in hybrid],
            top_dense_score=top_dense,
            matched_terms=matched,
            gate_refused=gate_refused,
        )
