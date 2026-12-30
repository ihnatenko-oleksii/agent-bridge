"""Document parsing and chunking for private client architecture docs / RFPs."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".json", ".yaml", ".yml"}


class DocumentChunk(BaseModel):
    doc_id: str
    chunk_index: int
    citation: str
    text: str
    source_path: str


def _normalize_whitespace(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    collapsed = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def load_document_text(path: str | Path) -> str:
    """Load plain text from Markdown, text, or PDF files."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Client document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to ingest PDF client documents (`uv sync`).") from exc
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return _normalize_whitespace("\n\n".join(pages))

    if suffix in TEXT_EXTENSIONS or suffix == "":
        return _normalize_whitespace(file_path.read_text(encoding="utf-8", errors="replace"))

    raise ValueError(f"Unsupported client document format: {suffix} ({file_path.name})")


def chunk_text(text: str, *, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks while preferring paragraph boundaries."""
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    safe_overlap = max(0, min(overlap, chunk_size // 2))
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-safe_overlap:].strip() if safe_overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            current = para

        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].strip())
            step = max(1, chunk_size - safe_overlap)
            current = current[step:].strip()

    if current:
        chunks.append(current)

    return chunks


def ingest_documents(
    paths: list[str | Path],
    *,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Ingest one or more client documents into cited chunks.

    Non-existent paths are skipped cleanly so string IDs without local files
    (e.g., legacy test placeholders) do not crash execution.
    """
    all_chunks: list[DocumentChunk] = []
    for raw_path in paths:
        if not raw_path:
            continue
        file_path = Path(raw_path)
        if not file_path.is_file():
            continue
        text = load_document_text(file_path)
        if not text:
            continue
        doc_id = file_path.name
        for idx, piece in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap), start=1):
            all_chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    chunk_index=idx,
                    citation=f"doc://{doc_id}#chunk-{idx}",
                    text=piece,
                    source_path=str(file_path),
                )
            )
    return all_chunks
