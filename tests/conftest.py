"""Shared test helpers: a fake embedder and a fake Claude, so tests run offline and free."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from app import config
from app.ingest import load_chunks
from app.llm import LLMAnswer
from app.retrieve import HybridRetriever, tokenize


class FakeEmbedder:
    """Bag-of-words vectors: similar wording -> similar vector. Good enough for tests."""

    name = "fake-bag-of-words"
    dims = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dims, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeModel:
    """Stands in for Claude. Returns whatever answer the test sets."""

    def __init__(self, reply: LLMAnswer | None = None, error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def answer(self, question: str, context: str) -> LLMAnswer:
        self.calls.append((question, context))
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture(scope="session")
def chunks():
    return load_chunks(config.POLICY_DIR)


@pytest.fixture(scope="session")
def retriever(chunks):
    return HybridRetriever(chunks, FakeEmbedder(), cache_dir=None)
