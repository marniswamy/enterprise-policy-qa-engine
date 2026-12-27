from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from pypdf import PdfReader

from .models import Document

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
METADATA_FIELDS = ("title", "author", "creation_date")


def _chunks(text: str, max_words: int, overlap_words: int) -> Iterable[str]:
    words = list(re.finditer(r"\S+", text))
    if not words:
        return
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        yield text[words[start].start() : words[end - 1].end()]
        if end == len(words):
            break
        start = end - overlap_words


def _extract_pdf(path: Path, relative_source: str, max_words: int, overlap_words: int) -> list[Document]:
    reader = PdfReader(str(path))
    pdf_metadata = reader.metadata
    metadata: dict[str, Any] = {
        "title": str(pdf_metadata.title).strip() if pdf_metadata and pdf_metadata.title else None,
        "author": str(pdf_metadata.author).strip() if pdf_metadata and pdf_metadata.author else None,
        "creation_date": str(pdf_metadata.creation_date) if pdf_metadata and pdf_metadata.creation_date else None,
    }
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text(extraction_mode="layout") or ""
        except TypeError:
            page_text = page.extract_text() or ""
        for chunk_number, text in enumerate(_chunks(page_text, max_words, overlap_words), start=1):
            documents.append(
                Document(
                    id=f"{relative_source}#p{page_number}#c{chunk_number}",
                    source=relative_source,
                    page=page_number,
                    chunk=chunk_number,
                    text=text,
                    metadata=metadata,
                )
            )
    return documents


def _extract_text(path: Path, relative_source: str, max_words: int, overlap_words: int) -> list[Document]:
    text = path.read_text(encoding="utf-8")
    documents = []
    for chunk_number, chunk in enumerate(_chunks(text, max_words, overlap_words), start=1):
        documents.append(
            Document(
                id=f"{relative_source}#c{chunk_number}",
                source=relative_source,
                chunk=chunk_number,
                text=chunk,
            )
        )
    return documents


def ingest_path(
    input_path: str | Path, *, max_words: int = 220, overlap_words: int = 35
) -> list[Document]:
    """Extract supported files into overlapping chunks with source/page metadata."""
    root = Path(input_path)
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    if max_words < 1 or overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Require max_words > 0 and 0 <= overlap_words < max_words")

    files = [root] if root.is_file() else sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[Document] = []
    for path in files:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        source = path.name if root.is_file() else path.relative_to(root).as_posix()
        if path.suffix.lower() == ".pdf":
            documents.extend(_extract_pdf(path, source, max_words, overlap_words))
        else:
            documents.extend(_extract_text(path, source, max_words, overlap_words))
    return documents


def write_jsonl(documents: Iterable[Document], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(input_path: str | Path) -> list[Document]:
    documents = []
    with Path(input_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    documents.append(Document.from_dict(json.loads(line)))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    raise ValueError(f"Invalid document JSON on line {line_number}: {error}") from error
    return documents


def eda_report(documents: list[Document]) -> dict[str, Any]:
    lengths = [len(document.text) for document in documents]
    word_counts = [len(document.text.split()) for document in documents]
    missing = Counter()
    source_metadata = {
        document.source: document.metadata
        for document in documents
    }
    for metadata in source_metadata.values():
        for field in METADATA_FIELDS:
            value = metadata.get(field)
            if value is None or not str(value).strip():
                missing[field] += 1
    return {
        "document_chunks": len(documents),
        "sources": len({document.source for document in documents}),
        "characters": _distribution(lengths),
        "words": _distribution(word_counts),
        "missing_metadata": {field: missing[field] for field in METADATA_FIELDS},
    }


def _distribution(values: list[int]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    if not ordered:
        return {"min": None, "median": None, "mean": None, "max": None}
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "min": ordered[0],
        "median": median,
        "mean": round(sum(ordered) / len(ordered), 2),
        "max": ordered[-1],
    }
