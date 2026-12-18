"""Paragraph-aware character chunking with overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.document_loader import Document
from rag.text_utils import split_sentences


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    index: int
    trusted: bool = True


def chunk_document(doc: Document, size: int = 450, overlap: int = 80) -> list[Chunk]:
    """Split on paragraphs, then pack sentences up to `size` chars.

    Overlap is applied by carrying the last sentence(s) (up to `overlap` chars)
    into the next chunk, so a fact is never cut in half mid-sentence.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    sentences: list[str] = []
    for p in paragraphs:
        if not re.search(r"[.!?:]$", p):
            p += "."  # headings become their own sentence instead of gluing onto the next one
        sentences.extend(split_sentences(p) or [p])
        sentences.append("")  # paragraph boundary marker

    chunks: list[str] = []
    current: list[str] = []
    for s in sentences:
        if s == "":
            # close the chunk at a paragraph end once it is reasonably full
            if current and sum(len(x) for x in current) >= size * 0.5:
                chunks.append(" ".join(current))
                current = []
            continue
        if current and sum(len(x) + 1 for x in current) + len(s) > size:
            chunks.append(" ".join(current))
            carry: list[str] = []
            for prev in reversed(current):
                if sum(len(x) for x in carry) + len(prev) > overlap:
                    break
                carry.insert(0, prev)
            current = carry
        current.append(s)
    if current:
        chunks.append(" ".join(current))

    return [
        Chunk(chunk_id=f"{doc.source}#{i}", source=doc.source, text=t, index=i, trusted=doc.trusted)
        for i, t in enumerate(chunks)
    ]


def chunk_documents(docs: list[Document], size: int = 450, overlap: int = 80) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, size, overlap))
    return out
