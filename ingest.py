"""Load legal files, extract page-aware text, chunk it, and build a FAISS index."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pypdf import PdfReader

from config import (
    CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_PATH, DATA_DIR, FAISS_PATH,
    INDEX_DIR, EMBEDDING_MODEL_NAME,
)


def clean_text(text: str) -> str:
    """Normalize whitespace while retaining paragraph boundaries where possible."""
    text = text.replace("\x00", " ")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def _remove_repeated_page_lines(pages: list[str]) -> list[str]:
    """Remove lines repeated on many pages (a simple header/footer heuristic)."""
    if len(pages) < 2:
        return pages
    line_counts: dict[str, int] = {}
    for page in pages:
        for line in set(page.splitlines()):
            normalized = re.sub(r"\d+", "#", line.lower()).strip()
            if len(normalized) >= 4:
                line_counts[normalized] = line_counts.get(normalized, 0) + 1
    cutoff = max(2, int(len(pages) * 0.6 + 0.999))
    repeated = {line for line, count in line_counts.items() if count >= cutoff}
    cleaned_pages = []
    for page in pages:
        kept = []
        for line in page.splitlines():
            normalized = re.sub(r"\d+", "#", line.lower()).strip()
            if normalized not in repeated:
                kept.append(line)
        cleaned_pages.append("\n".join(kept).strip())
    return cleaned_pages


def extract_document(path: str | Path) -> list[dict[str, Any]]:
    """Extract non-empty text by page from a PDF or TXT file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            raw_pages = [(page.extract_text() or "") for page in reader.pages]
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{path.name}': {exc}") from exc
        if not raw_pages or not any(p.strip() for p in raw_pages):
            raise ValueError(f"'{path.name}' contains no extractable text (it may be scanned).")
        cleaned = _remove_repeated_page_lines([clean_text(p) for p in raw_pages])
        return [
            {"doc_name": path.name, "page_no": i + 1, "text": page}
            for i, page in enumerate(cleaned) if page
        ]
    if suffix == ".txt":
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                raw = path.read_text(encoding="latin-1")
            except Exception as exc:
                raise ValueError(f"Could not decode '{path.name}': {exc}") from exc
        except OSError as exc:
            raise ValueError(f"Could not read '{path.name}': {exc}") from exc
        cleaned = clean_text(raw)
        if not cleaned:
            raise ValueError(f"'{path.name}' is empty.")
        return [{"doc_name": path.name, "page_no": 1, "text": cleaned}]
    raise ValueError(f"Unsupported file type: '{path.name}'. Upload PDF or TXT only.")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_index(document_paths: list[str | Path], model: Any) -> tuple[int, list[dict]]:
    """Extract and chunk documents, embed them, and save FAISS + JSON metadata."""
    all_chunks: list[dict] = []
    for path in document_paths:
        pages = extract_document(path)
        for page in pages:
            for part_no, piece in enumerate(chunk_text(page["text"]), start=1):
                all_chunks.append({
                    "chunk_id": f'{page["doc_name"]}::p{page["page_no"]}::c{part_no}',
                    "doc_name": page["doc_name"],
                    "page_no": page["page_no"],
                    "text": piece,
                })
    if not all_chunks:
        raise ValueError("No readable text was found in the selected documents.")

    texts = [item["text"] for item in all_chunks]
    vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(all_chunks):
        raise ValueError("The embedding model returned an unexpected result.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_PATH))
    CHUNKS_PATH.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(all_chunks), all_chunks


def load_saved_index() -> tuple[Any | None, list[dict]]:
    """Load the persisted FAISS index and metadata, or return an empty state."""
    if not FAISS_PATH.exists() or not CHUNKS_PATH.exists():
        return None, []
    try:
        index = faiss.read_index(str(FAISS_PATH))
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise ValueError("Index and metadata counts do not match.")
        return index, chunks
    except Exception as exc:
        raise RuntimeError(f"Saved index could not be loaded: {exc}") from exc
