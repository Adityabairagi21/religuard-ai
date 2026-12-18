"""Builds the index from documents and retrieves top-k chunks."""
from __future__ import annotations

import math
from dataclasses import dataclass

import config
from rag.chunking import Chunk, chunk_documents
from rag.document_loader import Document, load_directory
from rag.embeddings import Embedder, get_embedder
from rag.text_utils import content_tokens
from rag.vector_store import FaissVectorStore, KeywordIndex


class RetrievalError(RuntimeError):
    pass


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
    method: str = "vector"

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk.chunk_id, "source": self.chunk.source, "text": self.chunk.text,
                "score": round(self.score, 4), "rank": self.rank, "method": self.method,
                "trusted": self.chunk.trusted}


class Retriever:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        self.store = FaissVectorStore(self.embedder.dim)
        self.keyword = KeywordIndex()
        self.documents: list[Document] = []

    # -- indexing -------------------------------------------------------------
    def add_documents(self, docs: list[Document]) -> int:
        chunks = chunk_documents(docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if chunks:
            vecs = self.embedder.encode([c.text for c in chunks])
            self.store.add(chunks, vecs)
            self.keyword.add(chunks)
        self.documents.extend(docs)
        return len(chunks)

    @classmethod
    def from_directory(cls, directory=config.DOCS_DIR, embedder: Embedder | None = None) -> "Retriever":
        r = cls(embedder)
        r.add_documents(load_directory(directory))
        return r

    @property
    def chunks(self) -> list[Chunk]:
        return self.store.chunks

    # -- querying -------------------------------------------------------------
    def retrieve(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        qv = self.embedder.encode([query])[0]
        hits = self.store.search(qv, k)
        return [RetrievedChunk(c, s, i + 1, "vector") for i, (c, s) in enumerate(hits)]

    def retrieve_keyword(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        """Fallback path: BM25 scores squashed to 0..1 so confidence logic still works."""
        hits = self.keyword.search(query, k)
        return [RetrievedChunk(c, 1 - math.exp(-s / 6), i + 1, "keyword") for i, (c, s) in enumerate(hits)]

    def term_idf(self, term: str) -> float:
        """IDF of a term over chunks; unseen terms get the maximum weight."""
        return self.keyword.idf(term)

    def vocabulary(self) -> set[str]:
        return set(self.keyword.df)

    def query_terms(self, query: str) -> list[str]:
        return list(dict.fromkeys(content_tokens(query)))
