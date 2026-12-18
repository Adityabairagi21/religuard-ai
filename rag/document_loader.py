"""Load PDF / TXT / MD documents into plain text."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Document:
    source: str  # file name, used for citations
    text: str
    trusted: bool = True  # documents from external portals are marked untrusted


class DocumentLoadError(ValueError):
    pass


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def load_bytes(name: str, data: bytes) -> Document:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise DocumentLoadError(f"Unsupported file type '{suffix}'. Use PDF, TXT or MD.")
    try:
        text = _pdf_text(data) if suffix == ".pdf" else data.decode("utf-8", errors="replace")
    except Exception as exc:  # corrupt PDF etc.
        raise DocumentLoadError(f"Could not read {name}: {exc}") from exc
    text = text.replace("\x00", "").strip()
    if not text:
        raise DocumentLoadError(f"{name} contains no extractable text.")
    return Document(source=Path(name).name, text=text, trusted="untrusted" not in text[:300].lower())


def load_file(path: str | Path) -> Document:
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())


def load_directory(directory: str | Path) -> list[Document]:
    docs = []
    for p in sorted(Path(directory).iterdir()):
        if p.suffix.lower() in SUPPORTED:
            docs.append(load_file(p))
    return docs
