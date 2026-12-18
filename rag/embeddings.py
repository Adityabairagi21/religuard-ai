"""Sentence-Transformers embeddings with an in-memory cache."""
from __future__ import annotations

import threading

import numpy as np

import config

_lock = threading.Lock()
_models: dict[str, object] = {}


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._cache: dict[str, np.ndarray] = {}

    @property
    def model(self):
        with _lock:
            if self.model_name not in _models:
                from sentence_transformers import SentenceTransformer

                _models[self.model_name] = SentenceTransformer(self.model_name, device="cpu")
            return _models[self.model_name]

    @property
    def dim(self) -> int:
        m = self.model
        fn = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
        return int(fn())

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 vectors (cosine similarity = dot product)."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, batch_size=32, normalize_embeddings=True,
                                     show_progress_bar=False)
            for t, v in zip(missing, vecs):
                self._cache[t] = np.asarray(v, dtype="float32")
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.stack([self._cache[t] for t in texts])

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.encode([a, b])
        return float(np.dot(va, vb))


_default: Embedder | None = None


def get_embedder() -> Embedder:
    global _default
    if _default is None:
        _default = Embedder()
    return _default
