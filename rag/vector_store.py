"""FAISS vector store plus a BM25 keyword index used as a failure fallback."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from rag.chunking import Chunk
from rag.text_utils import content_tokens


class VectorStoreUnavailable(RuntimeError):
    """Raised when the vector database cannot be reached."""


class FaissVectorStore:
    def __init__(self, dim: int):
        import faiss

        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalised vectors = cosine
        self.chunks: list[Chunk] = []
        self.available = True

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks):
            self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
            self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.available:
            raise VectorStoreUnavailable("Vector database is unavailable")
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        scores, ids = self.index.search(np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32"), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self.chunks)


class KeywordIndex:
    """Okapi BM25 over chunk text. Independent of FAISS, so it survives a vector-DB outage."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self.tfs: list[Counter] = []
        self.df: Counter = Counter()

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            tf = Counter(content_tokens(c.text))
            self.chunks.append(c)
            self.tfs.append(tf)
            self.df.update(tf.keys())

    def idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log(1 + (n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5))

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        q = content_tokens(query)
        if not q or not self.chunks:
            return []
        avg = sum(sum(t.values()) for t in self.tfs) / len(self.tfs)
        scored = []
        for c, tf in zip(self.chunks, self.tfs):
            dl = sum(tf.values())
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if f:
                    s += self.idf(term) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avg))
            if s > 0:
                scored.append((c, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]
